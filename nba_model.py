"""Point-in-time matchup features, estimators and season backtests."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nba_data_source import ADVANCED, NBA_TZ, atomic_write
from nba_rotation import ROTATION

MODEL_VERSION = "matchup-v2"
HOME_ELO = 65
RATING_PRIOR = 1500
FORM_WINDOWS = (5, 15)
FORM_STATS = (
    "offense", "defense", "net", "pace", "efg", "turnover", "oreb", "fta_rate",
    "opp_efg", "opp_turnover", "opp_oreb", "opp_fta_rate", "opponent_elo", "adjusted_net",
)
CONTEXT = ("travel_miles_diff", "unavailable_minutes_diff")
TEAM_CONTEXT = ("home_travel_miles", "away_travel_miles", "home_missing_minutes", "away_missing_minutes")
MATCHUP_COLUMNS = (
    "elo_diff", "elo_probability", "home_court", "playoffs",
    "home_games", "away_games", "rest_diff", "home_back_to_back", "away_back_to_back",
    *[f"{stat}_{window}_diff" for window in (*FORM_WINDOWS, "season") for stat in FORM_STATS],
)
ADVANCED_COLUMNS = tuple(f"nba_{name}_5_diff" for name in ADVANCED.values())
ADVANCED_LONG_COLUMNS = tuple(f"nba_{name}_15_diff" for name in ADVANCED.values())
ADVANCED_V4_COLUMNS = (
    *ADVANCED_COLUMNS, *ADVANCED_LONG_COLUMNS, "nba_expected_pace_15", "nba_rating_gap_15",
)
ADVANCED_MODELS = ("advanced", "advanced-v4")
CANDIDATES = ("home_rate", "elo", "logistic", "logistic_short", "logistic_long", "forest")
UNCALIBRATED = "logistic_uncalibrated"
EXTENSIONS = {
    "advanced": ADVANCED_COLUMNS, "advanced-v4": ADVANCED_V4_COLUMNS, "travel": CONTEXT[:1],
    "availability": CONTEXT[1:], "context": CONTEXT,
    "rotation-logistic": (*CONTEXT[1:], *ROTATION), "rotation-forest": (*CONTEXT[1:], *ROTATION),
}
STRENGTH_COLUMNS = ("elo_diff", "home_court", "playoffs", "home_games", "away_games")
FORM_COLUMNS = tuple(column for column in MATCHUP_COLUMNS if column.startswith((
    "offense_", "defense_", "net_", "pace_", "opponent_elo_", "adjusted_net_",
)))
SCHEDULE_COLUMNS = ("rest_diff", "home_back_to_back", "away_back_to_back")
ABLATIONS = {
    "logistic_elo": STRENGTH_COLUMNS,
    "logistic_form": (*STRENGTH_COLUMNS, *FORM_COLUMNS),
    "logistic_factors": tuple(column for column in MATCHUP_COLUMNS if column not in SCHEDULE_COLUMNS),
}
MODEL_COLUMNS = {
    **ABLATIONS,
    "logistic_short": tuple(column for column in MATCHUP_COLUMNS if not column.endswith("_15_diff")),
    "logistic_long": tuple(column for column in MATCHUP_COLUMNS if not column.endswith("_5_diff")),
}


def context_cutoff(day: pd.Timestamp, tip_at=None) -> pd.Timestamp:
    tip = pd.to_datetime(tip_at, utc=True, errors="coerce")
    if pd.notna(tip):
        return tip - pd.Timedelta(hours=1)
    return pd.Timestamp(datetime.combine(day.date(), time(6), NBA_TZ)).tz_convert("UTC")


def is_neutral(value) -> bool:
    return value is True or str(value).lower() in {"true", "1"}


def elo_probability(difference: float) -> float:
    return 1 / (1 + 10 ** (-difference / 400))


@dataclass
class TeamHistory:
    day: pd.Timestamp | None = None
    form: list[np.ndarray] = field(default_factory=list)
    advanced: list[np.ndarray | None] = field(default_factory=list)
    form_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(FORM_STATS)))

    def rest(self, day: pd.Timestamp) -> float:
        return min(10, (day - self.day).days) if self.day is not None else np.nan

    def average(self, window: int | str) -> np.ndarray:
        if not self.form:
            return np.full(len(FORM_STATS), np.nan)
        if window == "season":
            return self.form_sum / len(self.form)
        return np.mean(self.form[-window:], axis=0)

    def advanced_average(self, window: int, minimum: int) -> np.ndarray:
        available = [row for row in self.advanced[-window:] if row is not None]
        if len(available) < minimum:
            return np.full(len(ADVANCED), np.nan)
        return np.mean(available, axis=0)


def team_form(game, side: str, opponent: str, opponent_rating: float) -> np.ndarray:
    def counts(role: str) -> tuple:
        return tuple(getattr(game, f"{role}_{stat}") for stat in (
            "pts", "fgm", "fga", "fg3m", "fta", "oreb", "dreb", "tov",
        ))

    pts, fgm, fga, fg3m, fta, oreb, dreb, tov = counts(side)
    opp_pts, opp_fgm, opp_fga, opp_fg3m, opp_fta, opp_oreb, opp_dreb, opp_tov = counts(opponent)
    # The two possession estimates are averaged to put both teams on the same scale.
    possessions = max(1, (fga + 0.44 * fta - oreb + tov +
                          opp_fga + 0.44 * opp_fta - opp_oreb + opp_tov) / 2)
    net = 100 * (pts - opp_pts) / possessions
    venue_adjustment = 0 if is_neutral(getattr(game, "neutral", False)) else HOME_ELO / 28
    if side == "away":
        venue_adjustment = -venue_adjustment
    adjusted_net = net + (opponent_rating - RATING_PRIOR) / 28 - venue_adjustment
    return np.array([
        100 * pts / possessions, 100 * opp_pts / possessions,
        net, possessions,
        (fgm + 0.5 * fg3m) / max(1, fga), tov / possessions,
        oreb / max(1, oreb + opp_dreb), fta / max(1, fga),
        (opp_fgm + 0.5 * opp_fg3m) / max(1, opp_fga), opp_tov / possessions,
        opp_oreb / max(1, opp_oreb + dreb), opp_fta / max(1, opp_fga), opponent_rating, adjusted_net,
    ])


def read_context(path: Path) -> pd.DataFrame:
    context = pd.read_csv(path, dtype={"game_id": "string", "available_at": "string"})
    required = {"game_id", "available_at", *CONTEXT}
    if missing := required.difference(context.columns):
        raise ValueError(f"Context CSV is missing columns: {', '.join(sorted(missing))}")
    if not context["available_at"].str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
        raise ValueError("Context timestamps require a UTC offset or Z.")
    context["available_at"] = pd.to_datetime(context["available_at"], utc=True, format="mixed")
    numeric = [field for field in (*CONTEXT, *TEAM_CONTEXT, *ROTATION) if field in context]
    context[numeric] = context[numeric].apply(pd.to_numeric, errors="raise")
    if context.duplicated(["game_id", "available_at"]).any():
        raise ValueError("Context snapshots must be unique per game and available_at timestamp.")
    return context.sort_values("available_at")


def build_matchups(
    games: pd.DataFrame, schedule: pd.DataFrame | None = None, context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Use only completed earlier dates for both historical and upcoming game features."""
    completed = games.groupby("date", sort=False)
    if schedule is None:
        schedule = games.iloc[:0]
    scheduled = schedule.groupby("date", sort=False)
    days = sorted(set(completed.groups) | set(scheduled.groups))
    history = defaultdict(TeamHistory)
    ratings = defaultdict(lambda: float(RATING_PRIOR))
    snapshots = {} if context is None else dict(tuple(context.groupby("game_id")))
    current_season = None
    output = []
    for day in days:
        results = completed.get_group(day) if day in completed.groups else games.iloc[:0]
        forecasts = scheduled.get_group(day) if day in scheduled.groups else schedule.iloc[:0]
        targets = results
        if not forecasts.empty:
            if forecasts["game_id"].duplicated().any():
                raise ValueError(f"Schedule has duplicate game IDs on {day.date()}.")
            known = results.set_index("game_id")["home_win"]
            forecasts = forecasts.assign(home_win=forecasts["game_id"].map(known))
            completed_only = results.loc[~results["game_id"].isin(forecasts["game_id"])]
            targets = pd.concat([completed_only, forecasts], ignore_index=True)
        if targets["season"].nunique() != 1:
            raise ValueError(f"Games on {day.date()} have inconsistent seasons.")
        season = targets["season"].iat[0]
        if season != current_season:
            for team, rating in ratings.items():
                ratings[team] = RATING_PRIOR + 0.75 * (rating - RATING_PRIOR)
            history.clear()
            current_season = season

        for target in targets.itertuples(index=False):
            home = history[target.home_id]
            away = history[target.away_id]
            home_rest, away_rest = home.rest(day), away.rest(day)
            home_court = int(not is_neutral(getattr(target, "neutral", False)))
            elo_diff = ratings[target.home_id] - ratings[target.away_id]
            row = {
                "game_id": target.game_id, "date": day, "season": season,
                "season_type": target.season_type, "home_id": target.home_id,
                "away_id": target.away_id, "home_win": getattr(target, "home_win", np.nan),
                "elo_diff": elo_diff, "elo_probability": elo_probability(elo_diff + HOME_ELO * home_court),
                "home_court": home_court, "playoffs": int(target.season_type == "Playoffs"),
                "home_games": len(home.form), "away_games": len(away.form),
                "rest_diff": home_rest - away_rest, "home_back_to_back": int(home_rest == 1),
                "away_back_to_back": int(away_rest == 1),
            }
            for window in (*FORM_WINDOWS, "season"):
                row.update(zip(
                    (f"{stat}_{window}_diff" for stat in FORM_STATS),
                    home.average(window) - away.average(window),
                ))
            home_advanced = home.advanced_average(5, minimum=3)
            away_advanced = away.advanced_average(5, minimum=3)
            home_long = home.advanced_average(15, minimum=8)
            away_long = away.advanced_average(15, minimum=8)
            row.update(zip(ADVANCED_COLUMNS, home_advanced - away_advanced))
            row.update(zip(ADVANCED_LONG_COLUMNS, home_long - away_long))
            home_offense, home_defense, home_pace, *_ = home_long
            away_offense, away_defense, away_pace, *_ = away_long
            row["nba_expected_pace_15"] = (home_pace + away_pace) / 2
            row["nba_rating_gap_15"] = abs(home_offense - home_defense - away_offense + away_defense)
            for side, average, long_average in (
                ("home", home_advanced, home_long), ("away", away_advanced, away_long),
            ):
                row[f"{side}_advanced_pregame"] = bool(np.isfinite(average).all())
                row[f"{side}_advanced_v4_pregame"] = bool(
                    np.isfinite(average).all() and np.isfinite(long_average).all()
                )
                row[f"{side}_advanced_boxscore"] = all(
                    pd.notna(getattr(target, f"{side}_nba_{name}", np.nan)) for name in ADVANCED.values()
                )
            row.update(dict.fromkeys((*CONTEXT, *TEAM_CONTEXT, *ROTATION), np.nan))
            if target.game_id in snapshots:
                cutoff = context_cutoff(day, getattr(target, "tip_at", None))
                available = snapshots[target.game_id].loc[lambda frame: frame["available_at"] <= cutoff]
                if not available.empty:
                    snapshot = available.iloc[-1]
                    row.update({key: snapshot[key] for key in (*CONTEXT, *TEAM_CONTEXT, *ROTATION) if key in snapshot})
            output.append(row)

        updates = defaultdict(float)
        for game in results.itertuples(index=False):
            home_rating, away_rating = ratings[game.home_id], ratings[game.away_id]
            bonus = 0 if is_neutral(getattr(game, "neutral", False)) else HOME_ELO
            change = 20 * (game.home_win - elo_probability(home_rating - away_rating + bonus))
            updates[game.home_id] += change
            updates[game.away_id] -= change
            for side, opponent, opponent_rating in (("home", "away", away_rating), ("away", "home", home_rating)):
                team = history[getattr(game, f"{side}_id")]
                form = team_form(game, side, opponent, opponent_rating)
                team.form.append(form)
                team.form_sum += form
                team.day = day
                values = np.array([getattr(game, f"{side}_nba_{name}", np.nan) for name in ADVANCED.values()])
                team.advanced.append(values if np.isfinite(values).all() else None)
        for team, change in updates.items():
            ratings[team] += change
    return pd.DataFrame(output)


def evaluation_rows(rows: pd.DataFrame, games_per_team: int | None = None) -> pd.DataFrame:
    completed = rows.loc[rows["home_win"].notna()].copy()
    if games_per_team is None:
        return completed
    # Trim fitting rows only. All prior games still contribute to pregame history.
    teams = pd.concat([completed["home_id"], completed["away_id"]]).unique()
    keep = set()
    for team in teams:
        appears = completed["home_id"].eq(team) | completed["away_id"].eq(team)
        keep.update(completed.loc[appears].sort_values("date").tail(games_per_team).index)
    return completed.loc[completed.index.isin(keep)]


def make_estimator(kind: str):
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if kind not in {"forest", "rotation-forest"}:
        return make_pipeline(imputer, StandardScaler(), LogisticRegression(C=0.2, max_iter=2000))
    return make_pipeline(imputer, RandomForestClassifier(
        n_estimators=200, min_samples_leaf=15, max_features=0.6, random_state=42, n_jobs=2,
    ))


def logit(probabilities) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_model(rows: pd.DataFrame, kind: str, calibrate: bool = False) -> dict:
    if rows.empty:
        raise ValueError("No completed games are available before the forecast cutoff.")
    columns = list(MODEL_COLUMNS.get(kind, MATCHUP_COLUMNS))
    if kind in EXTENSIONS:
        columns.extend(EXTENSIONS[kind])
        rows = rows.dropna(subset=list(EXTENSIONS[kind]))
    result = {"kind": kind, "columns": columns, "home_rate": float(rows["home_win"].mean()),
              "estimator": None, "calibrator": None}
    if kind in {"home_rate", "elo"}:
        return result
    if rows["home_win"].nunique() < 2:
        raise ValueError(f"{kind} requires completed home wins and losses before the cutoff.")

    training = rows
    calibration = rows.iloc[:0]
    if calibrate and kind != UNCALIBRATED:
        counts = rows.groupby("date")["game_id"].size().cumsum()
        boundary = counts.index[counts.ge(0.8 * len(rows)).argmax()]
        before = rows[rows["date"] < boundary]
        after = rows[rows["date"] >= boundary]
        if len(before) >= 200 and len(after) >= 100 and (
            before["home_win"].nunique() == after["home_win"].nunique() == 2
        ):
            training, calibration = before, after
    estimator = make_estimator(kind)
    estimator.fit(training[columns], training["home_win"])
    result["estimator"] = estimator
    if not calibration.empty:
        raw = estimator.predict_proba(calibration[columns])[:, 1]
        result["calibrator"] = LogisticRegression().fit(logit(raw), calibration["home_win"])
    return result


def probabilities(model: dict, rows: pd.DataFrame) -> np.ndarray:
    if model["kind"] == "elo":
        return rows["elo_probability"].to_numpy()
    if model["kind"] == "home_rate":
        return np.full(len(rows), model["home_rate"])
    raw = model["estimator"].predict_proba(rows[model["columns"]])[:, 1]
    calibrator = model["calibrator"]
    return raw if calibrator is None else calibrator.predict_proba(logit(raw))[:, 1]


def predict(model: dict, rows: pd.DataFrame, fallback: dict | None = None) -> pd.DataFrame:
    available = pd.Series(True, index=rows.index)
    if extra := EXTENSIONS.get(model["kind"]):
        available = rows[list(extra)].notna().all(axis=1)
    result = rows[["game_id", "date", "season", "season_type", "home_id", "away_id", "home_win"]].copy()
    result["model"] = model["kind"]
    result["home_probability"] = np.nan
    if available.any():
        result.loc[available, "home_probability"] = probabilities(model, rows.loc[available])
    if (~available).any() and fallback is not None:
        result.loc[~available, "home_probability"] = probabilities(fallback, rows.loc[~available])
        result.loc[~available, "model"] = fallback["kind"]
    result["away_probability"] = 1 - result["home_probability"]
    return result


def score(rows: pd.DataFrame) -> dict:
    y, p = rows["home_win"], rows["home_probability"]
    return {
        "games": len(rows), "accuracy": accuracy_score(y, p.ge(0.5)),
        "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p, pos_label=1),
    }


def block_interval(predictions: pd.DataFrame, seed: int = 42) -> tuple[float, float]:
    p = predictions[["home_probability", "elo_probability"]].clip(1e-10, 1 - 1e-10)
    y = predictions["home_win"].to_numpy()[:, None]
    losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    blocks = predictions["date"].dt.to_period("W")
    totals = (losses.iloc[:, 0] - losses.iloc[:, 1]).groupby(blocks).agg(["sum", "count"])
    if len(totals) < 2:
        return np.nan, np.nan
    samples = np.random.default_rng(seed).integers(len(totals), size=(1000, len(totals)))
    estimates = totals["sum"].to_numpy()[samples].sum(axis=1) / totals["count"].to_numpy()[samples].sum(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def team_coverage(rows: pd.DataFrame) -> pd.DataFrame:
    teams = []
    for side in ("home", "away"):
        travel = f"{side}_travel_miles"
        availability = f"{side}_missing_minutes"
        teams.append(pd.DataFrame({
            "season": rows["season"], "season_type": rows["season_type"], "team_id": rows[f"{side}_id"],
            "advanced_boxscore": rows[f"{side}_advanced_boxscore"],
            "advanced_pregame": rows[f"{side}_advanced_pregame"],
            "advanced_v4_pregame": rows[f"{side}_advanced_v4_pregame"],
            "travel": rows[travel].notna(), "availability": rows[availability].notna(),
        }))
    observations = pd.concat(teams, ignore_index=True)
    fields = ["advanced_boxscore", "advanced_pregame", "advanced_v4_pregame", "travel", "availability"]
    groups = observations.groupby(["season", "season_type", "team_id"])
    coverage = groups[fields].sum().join(groups.size().rename("games"))
    for name in fields:
        coverage[f"{name}_coverage"] = coverage[name] / coverage["games"]
    return coverage.reset_index()


def run_backtest(
    rows: pd.DataFrame, output_dir: Path, holdout: str | None = None,
    calibrate: bool = False, games_per_team: int | None = None,
) -> str:
    rows = rows.loc[rows["home_win"].notna()].sort_values(["date", "game_id"])
    seasons = rows["season"].drop_duplicates().tolist()
    if holdout is None:
        holdout = seasons[-1] if seasons else None
    if len(seasons) < 3 or holdout not in seasons or seasons.index(holdout) < 2:
        raise ValueError("Backtesting needs at least two earlier seasons and a held-out season.")
    predictions = []
    fold_records = []
    candidate_coverage = []
    core_candidates = (*CANDIDATES, UNCALIBRATED) if calibrate else CANDIDATES
    winner = None
    for season in seasons[1:seasons.index(holdout) + 1]:
        test = rows.loc[rows["season"].eq(season)]
        train = evaluation_rows(rows.loc[rows["date"] < test["date"].min()], games_per_team)
        split = "holdout" if season == holdout else "validation"
        if split == "holdout":
            validation = pd.concat(predictions, ignore_index=True)
            core = validation[validation["candidate"].isin(core_candidates)]
            winner = min(core_candidates, key=lambda kind: score(core[core["candidate"].eq(kind)])["log_loss"])
        fold_records.append({
            "season": season, "split": split, "train_start": train["date"].min(),
            "train_end": train["date"].max(), "test_start": test["date"].min(),
            "test_end": test["date"].max(), "train_games": len(train), "test_games": len(test),
        })
        models = {}
        for kind in (*core_candidates, *ABLATIONS, *EXTENSIONS):
            try:
                models[kind] = fit_model(train, kind, calibrate)
            except ValueError as error:
                if kind not in EXTENSIONS:
                    raise
                candidate_coverage.append({"split": split, "season": season, "candidate": kind,
                                           "games": len(test), "scored": 0, "reason": str(error)})
        for kind, extra in EXTENSIONS.items():
            if kind in models:
                matched_training = train.dropna(subset=list(extra))
                models[f"logistic_matched_{kind}"] = fit_model(matched_training, "logistic", calibrate)
        if calibrate and models["logistic"]["calibrator"] is not None:
            models["logistic_before_calibration"] = {**models["logistic"], "calibrator": None}
        for kind, model in models.items():
            if kind.startswith("logistic_matched_"):
                extension = kind.removeprefix("logistic_matched_")
                available = test[list(EXTENSIONS[extension])].notna().all(axis=1)
                evaluated = predict(model, test.loc[available])
                evaluated = evaluated.reindex(test.index)
                for field in ("game_id", "date", "season", "season_type", "home_id", "away_id", "home_win"):
                    evaluated[field] = test[field]
            else:
                evaluated = predict(model, test)
            evaluated["candidate"] = kind
            evaluated["split"] = split
            evaluated["selected_on_validation"] = bool(kind == winner)
            evaluated["elo_probability"] = test["elo_probability"]
            evaluated["season_phase"] = pd.cut(
                test[["home_games", "away_games"]].min(axis=1), [-1, 9, 49, np.inf],
                labels=["early", "middle", "late"],
            )
            evaluated["calibrated"] = model["calibrator"] is not None
            predictions.append(evaluated)
            candidate_coverage.append({"split": split, "season": season, "candidate": kind,
                                       "games": len(test), "scored": evaluated["home_probability"].count(),
                                       "reason": ""})
    results = pd.concat(predictions, ignore_index=True)
    metrics, phase_metrics, reliability = [], [], []
    for (split, season), fold in results.groupby(["split", "season"], sort=False):
        for kind, candidate in fold.groupby("candidate", sort=False):
            for season_type, slice_rows in [("all", candidate), *candidate.groupby("season_type")]:
                covered = slice_rows.dropna(subset=["home_probability"])
                if covered.empty:
                    continue
                lo, hi = block_interval(covered)
                info = {"split": split, "season": season, "season_type": season_type,
                        "candidate": kind, "coverage": len(covered) / len(slice_rows)}
                metrics.append({
                    **info, **score(covered), "elo_log_loss_delta_low": lo, "elo_log_loss_delta_high": hi,
                })
                if season_type == "all":
                    binned = covered.assign(bin=pd.cut(
                        covered["home_probability"], bins=np.linspace(0, 1, 11), include_lowest=True,
                    ))
                    for bucket, bin_rows in binned.groupby("bin", observed=True):
                        reliability.append({
                            **info, "bin": str(bucket), "games": len(bin_rows),
                            "forecast": bin_rows["home_probability"].mean(), "observed": bin_rows["home_win"].mean(),
                        })
            if kind in EXTENSIONS:
                comparable = candidate.dropna(subset=["home_probability"])
                if comparable.empty:
                    continue
                matched = fold.loc[fold["candidate"].eq("logistic") & fold["game_id"].isin(comparable["game_id"])]
                metrics.append({
                    "split": split, "season": season, "season_type": "all",
                    "candidate": f"logistic_on_{kind}_games", "coverage": len(matched) / len(candidate), **score(matched),
                })
            for phase, slice_rows in candidate.groupby("season_phase", observed=True):
                covered = slice_rows.dropna(subset=["home_probability"])
                if not covered.empty:
                    phase_metrics.append({
                        "split": split, "season": season, "season_phase": phase, "candidate": kind,
                        "coverage": len(covered) / len(slice_rows), **score(covered),
                    })
    for name, data in (
        ("predictions", results), ("metrics", pd.DataFrame(metrics)),
        ("calibration", pd.DataFrame(reliability)), ("folds", pd.DataFrame(fold_records)),
        ("season_phase_metrics", pd.DataFrame(phase_metrics)), ("team_coverage", team_coverage(rows)),
        ("model_coverage", pd.DataFrame(candidate_coverage)),
    ):
        atomic_write(output_dir / f"{name}.csv", lambda path: data.to_csv(path, index=False))
    summary = pd.DataFrame(metrics).loc[lambda frame: frame["season_type"].eq("all")]
    print(summary[["split", "season", "candidate", "games", "accuracy", "log_loss", "brier", "coverage"]]
          .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected on validation log loss: {winner}. Holdout: {holdout}.")
    return winner
