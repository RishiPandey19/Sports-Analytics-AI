"""Collect and validate league-wide NBA data."""
from __future__ import annotations

import tempfile
import time
from datetime import date, datetime, timedelta
from json import JSONDecodeError
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import BoxScoreAdvancedV3, LeagueGameLog, ScoreboardV3
from requests.exceptions import RequestException

NBA_TZ = ZoneInfo("America/New_York")
SEASON_TYPES = ("Regular Season", "Playoffs", "PlayIn")
COUNT_STATS = ("PTS", "FGM", "FGA", "FG3M", "FTA", "OREB", "DREB", "TOV")
ADVANCED = {
    "offensiveRating": "off_rating",
    "defensiveRating": "def_rating",
    "pace": "pace",
    "effectiveFieldGoalPercentage": "efg",
    "offensiveReboundPercentage": "oreb_pct",
    "turnoverRatio": "turnover_ratio",
}
GAME_FIELDS = ("game_id", "date", "season", "season_type", "home_id", "away_id")
RAW_FIELDS = [
    f"{side}_{stat.lower()}" for side in ("home", "away") for stat in COUNT_STATS
]


def season_for(day: date) -> str:
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def season_range(last: str, count: int) -> list[str]:
    start = int(last[:4])
    return [f"{year}-{(year + 1) % 100:02d}" for year in range(start - count + 1, start + 1)]


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        writer(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def validate_games(games: pd.DataFrame) -> pd.DataFrame:
    required = {*GAME_FIELDS, *RAW_FIELDS, "home_win"}
    missing = required.difference(games.columns)
    if missing:
        raise ValueError(f"Game data is missing columns: {', '.join(sorted(missing))}")

    data = games.copy()
    data["game_id"] = data["game_id"].astype("string").str.strip()
    data["date"] = pd.to_datetime(data["date"], errors="raise").dt.normalize()
    values = ["home_id", "away_id", "home_win", *RAW_FIELDS]
    data[values] = data[values].apply(pd.to_numeric, errors="raise")
    if data[list(required)].isna().any().any():
        raise ValueError("Game data is missing a required value.")
    if data["game_id"].eq("").any() or data["game_id"].duplicated().any():
        raise ValueError("Game data requires a unique, nonempty game ID per matchup.")
    if (data["home_id"] <= 0).any() or (data["away_id"] <= 0).any():
        raise ValueError("Game data requires positive team IDs.")
    if (data["home_id"] == data["away_id"]).any() or not data["home_win"].isin([0, 1]).all():
        raise ValueError("Each game needs two distinct teams and an official binary home-win label.")
    if (data[list(RAW_FIELDS)] < 0).any().any():
        raise ValueError("Basic box-score counts cannot be negative.")
    return data.sort_values(["date", "game_id"]).reset_index(drop=True)


def pair_team_games(rows: pd.DataFrame, season: str, season_type: str) -> pd.DataFrame:
    fields = [*GAME_FIELDS, "home_win", *RAW_FIELDS]
    if rows.empty:
        return pd.DataFrame(columns=fields)
    rows = rows[rows["WL"].isin(["W", "L"])].copy()
    if rows.duplicated(["GAME_ID", "TEAM_ID"]).any():
        raise ValueError(f"Duplicate NBA team-game rows in {season} {season_type}.")
    matchup = rows["MATCHUP"].str.extract(r"^(\S+) (vs\.|@) (\S+)$")
    home_team = matchup[0].where(matchup[1].eq("vs."), matchup[2])
    away_team = matchup[2].where(matchup[1].eq("vs."), matchup[0])
    abbreviation = rows["TEAM_ABBREVIATION"]
    columns = ["GAME_DATE", "TEAM_ID", "WL", *COUNT_STATS]
    home = rows.loc[abbreviation.eq(home_team)].set_index("GAME_ID")[columns].add_prefix("home_")
    away = rows.loc[abbreviation.eq(away_team)].set_index("GAME_ID")[columns].add_prefix("away_")
    paired = home.join(away, how="inner", validate="one_to_one").reset_index()
    unmatched = rows["GAME_ID"].nunique() - len(paired)
    if unmatched:
        print(f"{season} {season_type}: excluded {unmatched} games without both team rows.")
    if not paired["home_GAME_DATE"].eq(paired["away_GAME_DATE"]).all():
        raise ValueError(f"Home and away dates disagree in {season} {season_type}.")
    if paired["home_WL"].eq(paired["away_WL"]).any():
        raise ValueError(f"Home and away results disagree in {season} {season_type}.")
    paired = paired.rename(columns=str.lower).rename(columns={
        "home_game_date": "date", "home_team_id": "home_id", "away_team_id": "away_id",
    })
    paired["season"] = season
    paired["season_type"] = season_type
    paired["home_win"] = paired["home_wl"].eq("W").astype(int)
    return paired[fields]


def read_games(path: Path) -> pd.DataFrame:
    return validate_games(pd.read_csv(path, dtype={"game_id": "string"}))


def collect_games(
    cache_dir: Path, seasons: list[str], season_types: tuple[str, ...], offline: bool = False,
) -> pd.DataFrame:
    today = datetime.now(NBA_TZ).date()
    completed_before = today - timedelta(days=1)
    frames = []
    for season in seasons:
        for season_type in season_types:
            name = season_type.lower().replace(" ", "-")
            path = cache_dir / "league-v1" / f"{season}-{name}.csv"
            final_snapshot = date(int(season[:4]) + 1, 7, 1)
            if path.exists():
                cached_on = datetime.fromtimestamp(path.stat().st_mtime, NBA_TZ).date()
                if offline or cached_on == today or cached_on >= final_snapshot:
                    frames.append(read_games(path))
                    continue
            if offline:
                raise ValueError(f"No cached league data for {season} {season_type}: {path}")
            print(f"Fetching {season} {season_type} team logs...")
            try:
                endpoint = LeagueGameLog(
                    season=season,
                    season_type_all_star=season_type,
                    date_to_nullable=completed_before.strftime("%m/%d/%Y"),
                    timeout=8,
                )
                raw = endpoint.league_game_log.get_data_frame()
                games = pair_team_games(raw, season, season_type)
            except (RequestException, JSONDecodeError, KeyError) as error:
                if not path.exists():
                    raise ValueError(f"NBA team logs unavailable for {season} {season_type}: {error}") from error
                print(f"Using cached {season} {season_type} logs after fetch failure: {error}")
                frames.append(read_games(path))
                continue
            atomic_write(path, lambda location: games.to_csv(location, index=False))
            frames.append(games)
    return validate_games(pd.concat(frames, ignore_index=True))


def get_schedule(day: date, season_types: tuple[str, ...]) -> pd.DataFrame:
    endpoint = ScoreboardV3(game_date=day.isoformat(), timeout=8)
    games = endpoint.get_dict()["scoreboard"]["games"]
    game_types = {"002": "Regular Season", "004": "Playoffs", "005": "PlayIn"}
    rows = []
    for game in games:
        game_id = game["gameId"]
        season_type = game_types.get(game_id[:3])
        if season_type not in season_types:
            continue
        rows.append({
            "game_id": game_id, "date": pd.Timestamp(day), "season": season_for(day),
            "season_type": season_type, "home_id": game["homeTeam"]["teamId"],
            "away_id": game["awayTeam"]["teamId"], "neutral": game.get("isNeutral", False),
            "tip_at": game.get("gameTimeUTC"),
        })
    return pd.DataFrame(rows, columns=[*GAME_FIELDS, "neutral", "tip_at"])


def advanced_team_rows(frame: pd.DataFrame, game_id: str, expected_teams: set[int]) -> pd.DataFrame:
    columns = ["gameId", "teamId", *ADVANCED]
    if not set(columns).issubset(frame.columns) or len(frame) != 2:
        raise ValueError("Expected two complete advanced team rows with the V3 schema.")
    values = frame[columns].copy()
    values["teamId"] = pd.to_numeric(values["teamId"], errors="raise")
    if set(values["teamId"]) != expected_teams or values["teamId"].duplicated().any():
        raise ValueError("Advanced team IDs disagree with the basic box score.")
    if not values["gameId"].astype(str).eq(game_id).all():
        raise ValueError("Advanced game ID disagrees with the basic box score.")
    values[list(ADVANCED)] = values[list(ADVANCED)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values[list(ADVANCED)].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Advanced team rows contain missing or non-finite values.")
    return values.rename(columns=ADVANCED).set_index("teamId").drop(columns="gameId")


def add_advanced(games: pd.DataFrame, cache_dir: Path, offline: bool) -> pd.DataFrame:
    result = []
    features = [f"{side}_nba_{name}" for side in ("home", "away") for name in ADVANCED.values()]
    has_stats = games.reindex(columns=features).notna().all(axis=1)
    already_available = int(has_stats.sum())
    missing = 0
    consecutive_errors = 0
    for game in games.loc[~has_stats].itertuples(index=False):
        path = cache_dir / "advanced-v3" / f"{game.game_id}.csv"
        try:
            if path.exists():
                raw = pd.read_csv(path, dtype={"gameId": "string"})
            elif offline or consecutive_errors >= 3:
                missing += 1
                continue
            else:
                endpoint = BoxScoreAdvancedV3(game_id=game.game_id, timeout=5)
                raw = endpoint.team_stats.get_data_frame()
                time.sleep(0.35)
            team_rows = advanced_team_rows(raw, game.game_id, {game.home_id, game.away_id})
        except (RequestException, KeyError, ValueError) as error:
            missing += 1
            consecutive_errors += 1
            if consecutive_errors <= 3:
                print(f"Advanced NBA stats unavailable for {game.game_id}: {error}")
            continue
        consecutive_errors = 0
        if not path.exists():
            atomic_write(path, lambda location: raw.to_csv(location, index=False))
        row = {"game_id": game.game_id}
        for side in ("home", "away"):
            row.update({f"{side}_nba_{key}": value for key, value in team_rows.loc[
                getattr(game, f"{side}_id")
            ].items()})
        result.append(row)
    print(f"Advanced box scores available for {already_available + len(result)}/{len(games)} games.")
    if missing and consecutive_errors >= 3:
        print("Advanced requests paused after repeated failures. Valid cached games remain usable.")
    if not result:
        return games
    return games.set_index("game_id").combine_first(
        pd.DataFrame(result).set_index("game_id"),
    ).reset_index().sort_values(["date", "game_id"], ignore_index=True)
