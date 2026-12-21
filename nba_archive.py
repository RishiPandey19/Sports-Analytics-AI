"""Normalize SportsDataverse NBA season archives and construct historical pregame inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from nba_data_source import NBA_TZ, atomic_write, validate_games
from nba_model import CONTEXT, TEAM_CONTEXT, context_cutoff
from nba_rotation import ROTATION, RotationHistory

SEASON_TYPES = {"2": "Regular Season", "4": "Playoffs", "5": "PlayIn"}
BOX_FIELDS = {
    "points": "pts", "field_goals_made": "fgm", "field_goals_attempted": "fga",
    "three_pointers_made": "fg3m", "free_throws_attempted": "fta",
    "rebounds_offensive": "oreb", "rebounds_defensive": "dreb", "turnovers": "tov",
}
# City centers approximate arena locations. Distances represent straight-line travel.
CITY_COORDS = {
    "Atlanta": (33.75, -84.39), "Austin": (30.27, -97.74), "Berlin": (52.52, 13.41),
    "Boston": (42.36, -71.06), "Brooklyn": (40.68, -73.98), "Charlotte": (35.23, -80.84),
    "Chicago": (41.88, -87.63), "Cleveland": (41.50, -81.69), "Dallas": (32.78, -96.80),
    "Denver": (39.74, -104.99), "Detroit": (42.33, -83.05), "Houston": (29.76, -95.37),
    "Indianapolis": (39.77, -86.16), "Inglewood": (33.96, -118.35), "Las Vegas": (36.17, -115.14),
    "London": (51.51, -0.13), "Los Angeles": (34.05, -118.24), "Memphis": (35.15, -90.05),
    "Mexico City": (19.43, -99.13), "Mexico City, Mexico": (19.43, -99.13),
    "Miami": (25.76, -80.19), "Milwaukee": (43.04, -87.91), "Minneapolis": (44.98, -93.27),
    "New Orleans": (29.95, -90.07), "New York": (40.75, -73.99),
    "Oklahoma City": (35.47, -97.52), "Orlando": (28.54, -81.38), "Paris": (48.86, 2.35),
    "Philadelphia": (39.95, -75.16), "Phoenix": (33.45, -112.07), "Portland": (45.52, -122.68),
    "Sacramento": (38.58, -121.49), "Salt Lake City": (40.76, -111.89),
    "San Antonio": (29.42, -98.49), "San Francisco": (37.77, -122.42),
    "Toronto": (43.65, -79.38), "Washington": (38.91, -77.04),
}
UNAVAILABLE_WEIGHT = {"Available": 0.0, "Probable": 0.15, "Questionable": 0.5, "Doubtful": 0.85, "Out": 1.0}


def archived_schedule(directory: Path, seasons: list[int]) -> pd.DataFrame:
    columns = [
        "game_id", "season", "game_date_est", "game_date_time_utc", "arena_city", "is_neutral",
        "game_status", "home_team_id", "away_team_id", "season_type_id", "home_team_score", "away_team_score",
    ]
    games = pd.read_parquet(directory / "nba_stats_schedule_master.parquet", columns=columns)
    games = games.loc[
        games["season"].isin(seasons) & games["game_status"].eq(3)
        & games["season_type_id"].isin([*SEASON_TYPES, "6"])
    ].rename(columns={
        "home_team_id": "home_id", "away_team_id": "away_id", "is_neutral": "neutral",
        "game_date_time_utc": "tip_at",
    }).copy()
    games["date"] = pd.to_datetime(games["game_date_est"].str[:10], errors="raise")
    games["tip_at"] = pd.to_datetime(games["tip_at"], utc=True, errors="coerce")
    games["season_type"] = games["season_type_id"].map(SEASON_TYPES)
    return games.sort_values(["date", "tip_at", "game_id"])


def archived_boxscores(
    directory: Path, seasons: list[int], schedule: pd.DataFrame, through: pd.Timestamp | None = None,
) -> pd.DataFrame:
    stats = pd.concat([pd.read_parquet(
        directory / f"team_boxscores_{season}.parquet",
        columns=["game_id", "team_id", "side", *BOX_FIELDS],
    ) for season in seasons], ignore_index=True)
    eligible = schedule.loc[schedule["season_type"].notna()].copy()
    counts = eligible.loc[eligible["season_type"].eq("Regular Season")].groupby("season").size()
    for season in seasons:
        complete = through is None or through >= pd.Timestamp(season, 7, 1)
        if complete and season >= 2022 and counts.get(season, 0) != 1230:
            raise ValueError(f"The schedule for {season - 1}-{season % 100:02d} lacks 1,230 regular-season games.")
    for side in ("home", "away"):
        team_stats = stats.loc[stats["side"].eq(side)].drop(columns="side").rename(
            columns={"team_id": f"{side}_id", **{old: f"{side}_{new}" for old, new in BOX_FIELDS.items()}},
        )
        eligible = eligible.merge(team_stats, on=["game_id", f"{side}_id"], how="left", validate="one_to_one")
    if eligible["home_team_score"].eq(eligible["away_team_score"]).any():
        raise ValueError("Final schedule includes a tied score.")
    if not (
        eligible["home_team_score"].eq(eligible["home_pts"]).all()
        and eligible["away_team_score"].eq(eligible["away_pts"]).all()
    ):
        raise ValueError("A scheduled final lacks a complete box score or its score disagrees.")
    eligible["home_win"] = eligible["home_team_score"].gt(eligible["away_team_score"]).astype(int)
    eligible["season"] = eligible["season"].map(lambda year: f"{year - 1}-{year % 100:02d}")
    return validate_games(eligible.drop(columns=[
        "game_date_est", "game_status", "season_type_id", "home_team_score", "away_team_score",
    ]))


def travel_miles(origin: tuple[float, float] | None, destination: tuple[float, float] | None) -> float:
    if origin is None or destination is None:
        return np.nan
    lat1, lon1 = map(radians, origin)
    lat2, lon2 = map(radians, destination)
    haversine = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * asin(sqrt(min(1, haversine)))


def travel_by_game(schedule: pd.DataFrame) -> dict:
    previous_city = {}
    distances = {}
    for game in schedule.itertuples(index=False):
        location = CITY_COORDS.get(game.arena_city)
        home_key = (game.season, game.home_id)
        away_key = (game.season, game.away_id)
        distances[game.game_id] = (
            travel_miles(previous_city.get(home_key), location),
            travel_miles(previous_city.get(away_key), location),
        )
        previous_city[home_key] = location
        previous_city[away_key] = location
    return distances


def player_minutes(directory: Path, seasons: list[int], schedule: pd.DataFrame) -> dict:
    weights = {
        "points": 1, "field_goals_made": 0.4, "field_goals_attempted": -0.7,
        "free_throws_attempted": -0.4, "free_throws_made": 0.4, "rebounds_offensive": 0.7,
        "rebounds_defensive": 0.3, "steals": 1, "assists": 0.7, "blocks": 0.7,
        "fouls_personal": -0.4, "turnovers": -1,
    }
    players = pd.concat([pd.read_parquet(
        directory / f"player_boxscores_{season}.parquet",
        columns=["game_id", "team_id", "person_id", "minutes", *weights],
    ) for season in seasons], ignore_index=True)
    players = players.merge(schedule[["game_id"]], on="game_id", validate="many_to_one")
    parts = players["minutes"].str.extract(r"^(\d+):(\d{2})$")
    players["played"] = pd.to_numeric(parts[0]) + pd.to_numeric(parts[1]) / 60
    players = players.loc[players["played"].gt(0)]
    players["game_score"] = players[list(weights)].fillna(0).mul(pd.Series(weights)).sum(axis=1)
    return {key: list(zip(frame["person_id"], frame["played"], frame["game_score"])) for key, frame in players.groupby(
        ["game_id", "team_id"], sort=False,
    )}


def unavailable_minutes(team_rows: pd.DataFrame | None, recent: dict, season: int, team: int) -> float:
    if team_rows is None or team_rows.empty or team_rows["current_status"].isna().any():
        return np.nan
    weights = team_rows["current_status"].map(UNAVAILABLE_WEIGHT)
    if weights.isna().any() or team_rows.loc[weights.gt(0), "person_id"].isna().any():
        return np.nan
    total = 0.0
    for report, weight in zip(team_rows.itertuples(index=False), weights):
        if weight == 0:
            continue
        minutes = recent.get((season, team, report.person_id), [])
        total += weight * (sum(minutes[-10:]) / min(len(minutes), 10) if minutes else 0.0)
    return total


def pregame_reports(directory: Path, seasons: list[int], schedule: pd.DataFrame) -> pd.DataFrame:
    reports = pd.concat([pd.read_parquet(
        directory / f"injury_report_{season}.parquet",
        columns=["game_id", "report_datetime", "team_id", "person_id", "report_player_name", "current_status"],
    ) for season in seasons], ignore_index=True).dropna(subset=["game_id", "team_id", "report_datetime"])
    reports["available_at"] = reports["report_datetime"].dt.tz_localize(
        NBA_TZ, ambiguous="NaT", nonexistent="NaT",
    ).dt.tz_convert("UTC")
    schedule = schedule.copy()
    schedule["cutoff"] = [context_cutoff(day, tip) for day, tip in zip(schedule["date"], schedule["tip_at"])]
    reports = reports.merge(schedule[["game_id", "cutoff"]], on="game_id", validate="many_to_one")
    reports = reports.loc[reports["available_at"].le(reports["cutoff"])]
    latest = reports.groupby("game_id")["available_at"].transform("max")
    return reports.loc[reports["available_at"].eq(latest)].drop_duplicates(
        ["game_id", "team_id", "report_player_name", "current_status"],
    )


def context_snapshots(directory: Path, seasons: list[int], schedule: pd.DataFrame) -> pd.DataFrame:
    reports = pregame_reports(directory, seasons, schedule)
    schedule = schedule.copy()
    schedule["cutoff"] = [context_cutoff(day, tip) for day, tip in zip(schedule["date"], schedule["tip_at"])]
    team_reports = dict(tuple(reports.groupby(["game_id", "team_id"], sort=False)))
    report_times = reports.groupby("game_id")["available_at"].max().to_dict()
    travel = travel_by_game(schedule)
    played = player_minutes(directory, seasons, schedule)
    recent = defaultdict(list)
    rotation = RotationHistory()
    output = []
    for _, day_games in schedule.groupby("date", sort=True):
        for game in day_games.itertuples(index=False):
            if pd.isna(game.season_type):
                continue
            miles_home, miles_away = travel[game.game_id]
            missing_home = unavailable_minutes(
                team_reports.get((game.game_id, game.home_id)), recent, game.season, game.home_id,
            )
            missing_away = unavailable_minutes(
                team_reports.get((game.game_id, game.away_id)), recent, game.season, game.away_id,
            )
            lost_home, impact_home = rotation.estimate(
                team_reports.get((game.game_id, game.home_id)), game.season, game.home_id,
            )
            lost_away, impact_away = rotation.estimate(
                team_reports.get((game.game_id, game.away_id)), game.season, game.away_id,
            )
            output.append({
                "game_id": game.game_id, "available_at": game.cutoff.isoformat(),
                "injury_report_at": report_times.get(game.game_id),
                **dict(zip(CONTEXT, (miles_home - miles_away, missing_home - missing_away))),
                **dict(zip(TEAM_CONTEXT, (miles_home, miles_away, missing_home, missing_away))),
                **dict(zip(ROTATION, (lost_home - lost_away, lost_home + lost_away, impact_home - impact_away))),
            })
        # Update after all games on a date, so even a later tip cannot see that day's results.
        for game in day_games.itertuples(index=False):
            for team in (game.home_id, game.away_id):
                performances = played.get((game.game_id, team), [])
                rotation.observe(team_reports.get((game.game_id, team)), game.season, team, performances)
                for player, minutes, _ in performances:
                    recent[game.season, team, player].append(minutes)
    return pd.DataFrame(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--end-years", type=int, nargs="+", required=True)
    parser.add_argument("--through", type=pd.Timestamp, help="Last game date, inclusive. Allows a partial final season.")
    args = parser.parse_args()
    seasons = sorted(set(args.end_years))
    schedule = archived_schedule(args.source_dir, seasons)
    if args.through is not None:
        schedule = schedule.loc[schedule["date"].le(args.through)]
    games = archived_boxscores(args.source_dir, seasons, schedule, args.through)
    context = context_snapshots(args.source_dir, seasons, schedule)
    for name, table in (("games", games), ("context", context)):
        atomic_write(args.output_dir / f"{name}.csv", lambda path: table.to_csv(path, index=False))
    print(games.groupby(["season", "season_type"]).size().to_string())
    print(f"Travel coverage: {context[CONTEXT[0]].notna().mean():.1%}")
    print(f"Injury report availability coverage: {context[CONTEXT[1]].notna().mean():.1%}")


if __name__ == "__main__":
    main()
