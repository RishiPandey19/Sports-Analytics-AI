"""Compare two pregame replacement-minute forecasts on the same team-games."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from nba_archive import archived_schedule, player_minutes, pregame_reports
from nba_data_source import atomic_write
from nba_rotation import RotationHistory


def head_coaches(source: Path, seasons: list[int]) -> dict:
    coaches = pd.concat([pd.read_parquet(
        source / f"coaches_{season}.parquet", columns=["season", "team_id", "coach_id", "coach_type"],
    ) for season in seasons]).dropna(subset=["coach_id"])
    head = coaches.loc[coaches["coach_type"].eq("Head Coach")].drop_duplicates(["season", "team_id", "coach_id"])
    # Season archives do not date changes in head coach. Leave ambiguous team-seasons out.
    head = head.loc[~head.duplicated(["season", "team_id"], keep=False)]
    return head.set_index(["season", "team_id"])["coach_id"].to_dict()


def normalize_minutes(performances: list) -> dict:
    actual = {player: float(minutes) for player, minutes, _ in performances}
    total = sum(actual.values())
    return {player: 240 * minutes / total for player, minutes in actual.items()} if total else {}


def minutes_prediction(project, preferences=None) -> dict:
    extra, _ = project.replacements(preferences)
    return dict(zip(project.players, project.roles * (1 - project.risk) + extra))


def learned_preferences(project, previous: deque) -> np.ndarray | None:
    if len(previous) < 2:
        return None
    by_player = np.array([[case.get(player, 0.0) for player in project.players] for case in previous])
    learned = by_player.sum(axis=0) * (1 - project.risk)
    if learned.sum() <= 0:
        return None
    # Shrink toward the standard allocator until the coach has several comparable games.
    base = project.roles / project.roles.sum()
    strength = len(previous) / (len(previous) + 4)
    return (1 - strength) * base + strength * learned / learned.sum()


def run(source: Path, start: pd.Timestamp, end: pd.Timestamp, output: Path) -> dict:
    final_year = end.year if end.month < 7 else end.year + 1
    seasons = list(range(final_year - 1, final_year + 1))
    schedule = archived_schedule(source, seasons)
    schedule = schedule.loc[schedule["date"].le(end)]
    coaches = head_coaches(source, seasons)
    archive = pregame_reports(source, seasons, schedule)
    reports = dict(tuple(archive.groupby(["game_id", "team_id"], sort=False)))
    played = player_minutes(source, seasons, schedule)
    history = RotationHistory()
    absences = defaultdict(lambda: deque(maxlen=12))
    outcomes = []
    qualifying = 0

    for day, slate in schedule.groupby("date", sort=True):
        rotations = []
        completed_absences = []
        for game in slate.itertuples(index=False):
            for team in (game.home_id, game.away_id):
                roster = played.get((game.game_id, team), [])
                report = reports.get((game.game_id, team))
                rotations.append((report, game.season, team, roster))
                coach = coaches.get((game.season, team))
                if coach is None or not roster or report is None:
                    continue
                project = history.project(report, game.season, team)
                if project is None:
                    continue
                out = set(report.loc[report["current_status"].eq("Out"), "person_id"])
                established = [player for player, role in zip(project.players, project.roles)
                               if player in out and role >= 20]
                if len(established) != 1 or pd.isna(game.season_type):
                    continue
                absent = established[0]
                key = (game.season, team, coach, absent)
                previous = absences[key]
                actual = normalize_minutes(roster)
                roles = dict(zip(project.players, project.roles))
                gains = {player: max(0, actual.get(player, 0) - role)
                         for player, role in roles.items() if player not in out}
                total = sum(gains.values())
                if absent not in actual and total > 0:
                    completed_absences.append((key, {player: gain / total for player, gain in gains.items()}))
                if day < start:
                    continue
                qualifying += 1
                preferences = learned_preferences(project, previous)
                baseline = minutes_prediction(project)
                adapted = baseline if preferences is None else minutes_prediction(project, preferences)
                # Include players the pregame projections missed altogether, and exclude declared absences.
                eligible = (set(actual) | set(roles)) - out
                for player in sorted(eligible):
                    outcomes.append({
                        "date": day, "game_id": game.game_id, "team_id": team, "coach_id": coach,
                        "absent_player_id": absent, "player_id": player, "similar_games": len(previous),
                        "uses_coach_history": preferences is not None, "healthy_minutes": roles.get(player, 0),
                        "actual_minutes": actual.get(player, 0), "baseline_minutes": baseline.get(player, 0),
                        "coach_minutes": adapted.get(player, 0),
                    })
        # Today's results become available only after every pregame forecast for the date.
        for key, shares in completed_absences:
            absences[key].append(shares)
        for rotation in rotations:
            history.observe(*rotation)

    if not outcomes:
        raise ValueError("No forecastable absence games were found in the evaluation window.")
    predictions = pd.DataFrame(outcomes)
    metrics = []
    for name, cohort in (
        ("all_qualifying", predictions), ("coach_history_available", predictions[predictions["uses_coach_history"]]),
    ):
        if cohort.empty:
            continue
        n_games = cohort.groupby(["game_id", "team_id"]).ngroups
        for model in ("baseline", "coach"):
            error = cohort[f"{model}_minutes"] - cohort["actual_minutes"]
            metrics.append({
                "cohort": name, "model": model, "team_games": n_games, "players": len(cohort),
                "mae_minutes": float(error.abs().mean()), "rmse_minutes": float(np.sqrt((error ** 2).mean())),
            })
    scorecard = pd.DataFrame(metrics)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("minutes_predictions", predictions), ("minutes_metrics", scorecard)]:
        atomic_write(output / f"{name}.csv", lambda path: table.to_csv(path, index=False))
    summary = {
        "start": start.date().isoformat(), "end": end.date().isoformat(), "qualifying_team_games": qualifying,
        "coach_covered_team_games": predictions.loc[predictions["uses_coach_history"], ["game_id", "team_id"]]
        .drop_duplicates().shape[0],
    }
    atomic_write(output / "minutes_summary.json", lambda path: path.write_text(json.dumps(summary, indent=2) + "\n"))
    print(scorecard.to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=pd.Timestamp, required=True)
    parser.add_argument("--end", type=pd.Timestamp, required=True)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end.")
    run(args.source, args.start, args.end, args.output)
