"""Train, backtest and serve daily NBA matchup forecasts."""
from __future__ import annotations

import argparse
from datetime import date, datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import pandas as pd
from nba_api.stats.static import teams
from requests.exceptions import RequestException

from nba_data_source import (
    GAME_FIELDS, NBA_TZ, SEASON_TYPES, add_advanced, atomic_write, collect_games,
    get_schedule, read_games, season_for, season_range,
)
from nba_model import (
    ADVANCED_MODELS, CANDIDATES, EXTENSIONS, MODEL_VERSION, UNCALIBRATED,
    build_matchups, evaluation_rows, fit_model,
    predict, read_context, run_backtest,
)

TEAMS = {team["full_name"]: team["id"] for team in teams.get_teams()}
TEAM_NAMES = {team_id: name for name, team_id in TEAMS.items()}
DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "nba_api", "joblib")


def parse_date(value: str) -> date:
    for layout in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(value, layout).date()
        except ValueError:
            continue
    raise argparse.ArgumentTypeError("Use YYYY-MM-DD or MM/DD/YYYY for --game-date.")


def season_arg(value: str) -> str:
    if len(value) != 7 or value[4] != "-" or not (value[:4] + value[5:]).isdigit():
        raise argparse.ArgumentTypeError("Use YYYY-YY for the season, such as 2023-24.")
    if int(value[5:]) != (int(value[:4]) + 1) % 100:
        raise argparse.ArgumentTypeError("Season years must be consecutive.")
    return value


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use an integer greater than zero.")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=season_arg, help="Last season to load. Defaults to the forecast date's season.")
    parser.add_argument("--seasons", type=positive_int, default=4, help="Number of seasons to load.")
    parser.add_argument("--season-type", choices=(*SEASON_TYPES, "all"), default="all")
    parser.add_argument("--game-date", type=parse_date, help="Forecast date in Eastern time. Defaults to today.")
    parser.add_argument("--games-per-team", type=positive_int, help="Keep the union of each team's last N fitting games.")
    parser.add_argument("--team1", choices=TEAMS, help="Home team for a mock matchup.")
    parser.add_argument("--team2", choices=TEAMS, help="Away team for a mock matchup.")
    parser.add_argument("--teams", help="Show only scoreboard games involving these comma-separated teams.")
    parser.add_argument("--mock-only", action="store_true", help="Skip the scoreboard and forecast the mock matchup.")
    parser.add_argument("--backtest", action="store_true", help="Write expanding-season validation and final holdout results.")
    parser.add_argument("--holdout-season", type=season_arg, help="Override the latest complete holdout season.")
    parser.add_argument("--train-only", action="store_true", help="Fit and save a model without querying the scoreboard.")
    parser.add_argument("--model", choices=("auto", *CANDIDATES, UNCALIBRATED, *EXTENSIONS), default="auto")
    parser.add_argument("--calibrate", action="store_true", help="Fit sigmoid calibration on earlier, separate dates.")
    parser.add_argument("--advanced", action="store_true", help="Fetch/cache V3 box scores for exploratory modeling.")
    parser.add_argument("--context-file", type=Path, help="CSV of timestamped pregame travel and availability snapshots.")
    parser.add_argument("--games-file", type=Path, help="Read a normalized historical game CSV instead of NBA team logs.")
    parser.add_argument("--offline", action="store_true", help="Use only local histories and cached advanced team stats.")
    parser.add_argument("--cache-dir", type=Path, default=Path("nba_data"))
    parser.add_argument("--output-dir", type=Path, help="Override the generated outputs directory.")
    parser.add_argument("--save-model", type=Path, help="Save a fitted model bundle to this file.")
    parser.add_argument("--load-model", type=Path, help="Use an existing trusted local model bundle.")
    args = parser.parse_args(argv)
    if args.team1 or args.team2 or args.mock_only:
        args.team1 = args.team1 or "Boston Celtics"
        args.team2 = args.team2 or "Los Angeles Lakers"
    if args.team1 is not None and args.team1 == args.team2:
        parser.error("Choose two different teams for a mock matchup.")
    if args.load_model and (args.backtest or args.train_only or args.save_model):
        parser.error("--load-model is for inference only.")
    if args.holdout_season and not args.backtest:
        parser.error("--holdout-season requires --backtest.")
    return args


def mock_schedule(day: date, home: str, away: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "game_id": f"mock-{TEAMS[home]}-{TEAMS[away]}", "date": pd.Timestamp(day),
        "season": season_for(day), "season_type": "Regular Season",
        "home_id": TEAMS[home], "away_id": TEAMS[away], "neutral": False,
    }])


def forecast_schedule(
    args: argparse.Namespace, games: pd.DataFrame, day: date, today: date,
    season_types: tuple[str, ...],
) -> pd.DataFrame:
    fixtures = games.loc[games["date"].eq(pd.Timestamp(day)) & games["season_type"].isin(season_types)]
    if args.mock_only:
        return mock_schedule(day, args.team1, args.team2)
    if day < today or args.offline:
        fields = [*GAME_FIELDS, *[name for name in ("neutral", "tip_at") if name in fixtures]]
        slate = fixtures[fields]
    else:
        slate = get_schedule(day, season_types)
    if args.teams:
        names = {name.strip() for name in args.teams.split(",") if name.strip()}
        if not names or names.difference(TEAMS):
            raise ValueError(f"Invalid --teams filter: {args.teams}")
        ids = {TEAMS[name] for name in names}
        slate = slate.loc[slate["home_id"].isin(ids) | slate["away_id"].isin(ids)]
    if args.team1 is not None:
        slate = pd.concat([slate, mock_schedule(day, args.team1, args.team2)], ignore_index=True)
    return slate


def fingerprint(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def train_bundle(
    rows: pd.DataFrame, kind: str, args: argparse.Namespace, day: date, snapshot_id: str,
) -> dict:
    before = rows.loc[rows["date"] < pd.Timestamp(day)]
    training = evaluation_rows(before, args.games_per_team)
    fallback = None
    if kind in EXTENSIONS:
        fallback = fit_model(training, "logistic", args.calibrate)
    try:
        model = fit_model(training, kind, args.calibrate)
    except ValueError:
        if fallback is None:
            raise
        print(f"Insufficient {kind} training coverage. Using the basic logistic model.")
        model, fallback = fallback, None
    training_end = training["date"].max().date()
    return {
        "version": MODEL_VERSION, "model": model, "fallback": fallback,
        "cutoff": day.isoformat(), "training_start": training["date"].min().date().isoformat(),
        "training_end": training_end.isoformat(), "training_games": len(training),
        "data_sha256": snapshot_id,
        "dependencies": {name: version(name) for name in DEPENDENCIES},
    }


def load_bundle(path: Path, day: date) -> dict:
    bundle = joblib.load(path)
    if bundle.get("version") != MODEL_VERSION:
        raise ValueError(f"Model file uses an incompatible feature version: {path}")
    if day <= date.fromisoformat(bundle["training_end"]):
        raise ValueError(f"The saved model trained through {bundle['training_end']}. "
                         "Use a later forecast date or train a model before this date.")
    return bundle


def main(argv=None) -> int:
    args = parse_args(argv)
    today = datetime.now(NBA_TZ).date()
    day = args.game_date or today
    season_types = SEASON_TYPES if args.season_type == "all" else (args.season_type,)
    history_types = (
        SEASON_TYPES if args.season_type in {"all", "Playoffs"} else
        tuple(kind for kind in SEASON_TYPES if kind in {"Regular Season", args.season_type})
    )
    cache_dir = args.cache_dir
    output_dir = args.output_dir or cache_dir / "runs"
    last_season = args.season or season_for(day)
    if args.backtest and not args.save_model and not args.season:
        active_start = int(season_for(min(day, today))[:4])
        last_season = args.holdout_season or season_for(date(active_start, 6, 30))
    seasons = season_range(last_season, args.seasons)
    try:
        saved = load_bundle(args.load_model, day) if args.load_model else None
        kind = saved["model"]["kind"] if saved else ("logistic" if args.model == "auto" else args.model)
        if args.games_file:
            games = read_games(args.games_file)
            if args.season:
                games = games.loc[games["season"].isin(seasons)]
        else:
            games = collect_games(cache_dir, seasons, history_types, args.offline)
        games = games.loc[games["date"].le(pd.Timestamp(day))].reset_index(drop=True)
        if games.empty:
            raise ValueError("No completed NBA game history is available for this run.")
        expected = games["date"].lt(pd.Timestamp(day))
        if args.advanced or kind in ADVANCED_MODELS:
            earlier = add_advanced(games.loc[expected], cache_dir, args.offline)
            games = pd.concat([earlier, games.loc[~expected]], ignore_index=True)
        context = read_context(args.context_file) if args.context_file is not None else None
        games_before = games.loc[games["date"].lt(pd.Timestamp(day))]
        context_id = fingerprint(context) if context is not None else ""
        snapshot_id = hashlib.sha256((fingerprint(games_before) + context_id).encode()).hexdigest()
        slate = None
        if not (args.train_only or args.backtest):
            slate = forecast_schedule(args, games, day, today, season_types)
            if slate.empty:
                print(f"No matching NBA games for {day}.")
                return 0
        features = build_matchups(games, slate, context)
        training_features = features.loc[features["season_type"].isin(season_types)]
        if args.backtest:
            complete = training_features.loc[training_features["season"].lt(season_for(min(day, today)))]
            selected = run_backtest(complete, output_dir, args.holdout_season, args.calibrate, args.games_per_team)
            metadata = {
                "model_version": MODEL_VERSION, "data_sha256": snapshot_id, "as_of": day.isoformat(),
                "season_types": season_types, "games_per_team": args.games_per_team,
                "calibration_requested": args.calibrate, "selected_on_validation": selected,
                "dependencies": {name: version(name) for name in DEPENDENCIES},
            }
            atomic_write(output_dir / "backtest.json", lambda path: path.write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
            ))
            if args.model == "auto":
                kind = selected
            if not args.save_model:
                return 0
        bundle = saved if saved is not None else train_bundle(training_features, kind, args, day, snapshot_id)
        if args.save_model or args.train_only:
            artifact = args.save_model or output_dir / "model.joblib"
            atomic_write(artifact, lambda path: joblib.dump(bundle, path))
            print(f"Saved {bundle['model']['kind']} model to {artifact}. Trained through {bundle['training_end']}.")
        if slate is not None:
            rows = features.loc[features["game_id"].isin(slate["game_id"])]
            predictions = predict(bundle["model"], rows, bundle["fallback"])
            predictions["model_version"] = MODEL_VERSION
            predictions["forecast_date"] = day.isoformat()
            predictions["training_end"] = bundle["training_end"]
            predictions["feature_data_sha256"] = snapshot_id
            predictions["training_data_sha256"] = bundle["data_sha256"]
            for game in predictions.itertuples(index=False):
                home = TEAM_NAMES.get(game.home_id, str(game.home_id))
                away = TEAM_NAMES.get(game.away_id, str(game.away_id))
                print(f"{away} at {home} | {home} {game.home_probability:.1%} | "
                      f"{away} {game.away_probability:.1%} | {game.model}")
            path = output_dir / f"forecasts-{day}.csv"
            atomic_write(path, lambda location: predictions.to_csv(location, index=False))
        return 0
    except (ValueError, KeyError, OSError, RequestException) as error:
        print(f"NBA predictor: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
