"""Validate rotation models before scoring a fixed, later NBA holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_data_source import atomic_write, read_games
from nba_model import (
    ADVANCED_V4_COLUMNS, block_interval, build_matchups, fit_model, predict, read_context, score,
)

MODELS = ("elo", "logistic", "forest", "availability", "context", "rotation-logistic", "rotation-forest")
ROTATION_MODELS = ("rotation-logistic", "rotation-forest")


def forecast(train: pd.DataFrame, test: pd.DataFrame, models: tuple[str, ...]) -> pd.DataFrame:
    common = ["game_id", "date", "season", "home_win"]
    predictions = test[common].set_index("game_id")
    basic = fit_model(train, "logistic")
    for kind in models:
        model = basic if kind == "logistic" else fit_model(train, kind)
        fallback = basic if kind in {"availability", "context", "advanced-v4", *ROTATION_MODELS} else None
        result = predict(model, test, fallback).set_index("game_id")
        predictions[kind] = result["home_probability"]
        if kind == "rotation-logistic":
            predictions["rotation_available"] = result["model"].eq(kind)
    return predictions


def market_consensus(games: pd.DataFrame, market_path: Path, max_age: int) -> pd.DataFrame:
    quotes = pd.read_csv(market_path, dtype={"game_id": "string", "observed_at": "string"})
    required = {"game_id", "book", "observed_at", "home_decimal", "away_decimal"}
    if missing := required.difference(quotes.columns):
        raise ValueError(f"Market CSV is missing columns: {', '.join(sorted(missing))}")
    if "tip_at" not in games:
        raise ValueError("Scheduled tip timestamps are required for the market benchmark.")
    if not quotes["observed_at"].str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
        raise ValueError("Market snapshot timestamps require a UTC offset or Z.")
    quotes["observed_at"] = pd.to_datetime(quotes["observed_at"], utc=True, format="mixed")
    quotes["book"] = quotes["book"].astype("string").str.strip().str.casefold()
    if quotes["book"].isna().any() or quotes["book"].eq("").any():
        raise ValueError("Every quote requires a sportsbook name.")
    if quotes.duplicated(["game_id", "book", "observed_at"]).any():
        raise ValueError("Duplicate market quotes for a game, sportsbook and snapshot time.")
    decimal = quotes[["home_decimal", "away_decimal"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(decimal.to_numpy()).all() or not decimal.gt(1).all().all():
        raise ValueError("Market inputs require two finite decimal odds greater than 1.")
    quotes[decimal.columns] = decimal
    schedule = games[["game_id", "tip_at"]].copy()
    schedule["cutoff"] = pd.to_datetime(schedule["tip_at"], utc=True, format="mixed") - pd.Timedelta(hours=1)
    quotes = quotes.merge(schedule[["game_id", "cutoff"]], on="game_id", validate="many_to_one")
    age = quotes["cutoff"] - quotes["observed_at"]
    quotes = quotes.loc[age.between(pd.Timedelta(0), pd.Timedelta(minutes=max_age))]
    latest = quotes.sort_values("observed_at").drop_duplicates(["game_id", "book"], keep="last").copy()
    home_implied = 1 / latest["home_decimal"]
    away_implied = 1 / latest["away_decimal"]
    latest["market"] = home_implied / (home_implied + away_implied)
    consensus = latest.groupby("game_id")["market"].agg(market="median", market_books="count")
    return consensus.loc[consensus["market_books"].ge(2)]


def compare(rows: pd.DataFrame, candidates: tuple[str, ...], subset: str) -> list[dict]:
    result = []
    for name in candidates:
        probabilities = rows.assign(home_probability=rows[name], elo_probability=rows["elo"])
        lo, hi = block_interval(probabilities)
        result.append({
            "subset": subset, "model": name, **score(probabilities),
            "log_loss_delta_low_vs_elo": lo, "log_loss_delta_high_vs_elo": hi,
        })
    return result


def run(games_path: Path, context_path: Path, protocol_path: Path, output: Path,
        market_path: Path | None = None) -> dict:
    protocol = json.loads(protocol_path.read_text())
    first, last, development_end = (
        pd.Timestamp(protocol[field]) for field in ("holdout_start", "holdout_end", "development_end")
    )
    if not development_end < first <= last:
        raise ValueError("The holdout must start after development ends.")
    games = read_games(games_path).loc[lambda frame: frame["date"].le(last)]
    features = build_matchups(games, context=read_context(context_path))
    development = features.loc[features["date"].le(development_end)]
    holdout = features.loc[features["date"].between(first, last)]
    if holdout.empty or development["season"].nunique() < 3:
        raise ValueError("Three development seasons and a non-empty holdout are required.")
    seasons = development["season"].unique()
    first_season = development.loc[development["season"].eq(seasons[0])]
    advanced = first_season.dropna(subset=list(ADVANCED_V4_COLUMNS))
    models = (*MODELS, "advanced-v4") if advanced["home_win"].nunique() == 2 else MODELS
    folds = []
    for season in seasons[1:]:
        test = development.loc[development["season"].eq(season)]
        train = development.loc[development["date"].lt(test["date"].min())]
        folds.append(forecast(train, test, models))
    validation = pd.concat(folds)
    weights = tuple(float(w) for w in protocol["blend_weights_forest"])
    if not weights or not all(0 <= weight <= 1 for weight in weights):
        raise ValueError("Blend weights must be between 0 and 1.")
    blend_names = []
    for weight in weights:
        name = f"blend_{weight:g}"
        validation[name] = (1 - weight) * validation["rotation-logistic"] + weight * validation["rotation-forest"]
        blend_names.append(name)
    validation_metrics = compare(validation, (*models, *blend_names), "development_validation")
    best_blend = min((r for r in validation_metrics if r["model"] in blend_names), key=lambda r: r["log_loss"])
    forest_weight = float(best_blend["model"].removeprefix("blend_"))
    validation_selected = min(validation_metrics, key=lambda r: r["log_loss"])["model"]

    predictions = forecast(development, holdout, models)
    predictions["rotation_blend"] = (
        (1 - forest_weight) * predictions["rotation-logistic"] + forest_weight * predictions["rotation-forest"]
    )
    candidates = (*models, "rotation_blend")
    metrics = compare(predictions, candidates, "holdout_all")
    covered = predictions.loc[predictions["rotation_available"]]
    if not covered.empty:
        metrics.extend(compare(covered, candidates, "holdout_rotation_covered"))
    market_games = 0
    if market_path is not None:
        benchmark = market_consensus(games, market_path, int(protocol["market_max_snapshot_age_minutes"]))
        predictions = predictions.join(benchmark)
        matched = predictions.dropna(subset=["market"])
        market_games = len(matched)
        if market_games:
            metrics.extend(compare(matched, (*candidates, "market"), "holdout_market_matched"))
    summary = {
        "holdout_games": len(predictions), "rotation_covered": len(covered), "market_games": market_games,
        "market_input_supplied": market_path is not None, "forest_blend_weight": forest_weight,
        "heldout_start": first.date().isoformat(), "heldout_end": last.date().isoformat(),
        "validation_selected": validation_selected,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("predictions", predictions.reset_index()), ("metrics", pd.DataFrame(metrics)),
        ("validation_metrics", pd.DataFrame(validation_metrics)),
    ):
        atomic_write(output / f"{name}.csv", lambda path: table.to_csv(path, index=False))
    atomic_write(output / "summary.json", lambda path: path.write_text(json.dumps(summary, indent=2) + "\n"))
    print(pd.DataFrame(metrics).round(5).to_string(index=False))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-file", required=True, type=Path)
    parser.add_argument("--context-file", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--market-file", type=Path)
    args = parser.parse_args()
    run(args.games_file, args.context_file, args.protocol, args.output_dir, args.market_file)


if __name__ == "__main__":
    main()
