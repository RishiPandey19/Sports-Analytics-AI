from argparse import Namespace
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nba_archive import context_snapshots, travel_miles
from nba_data_source import ADVANCED, COUNT_STATS, GAME_FIELDS, advanced_team_rows, get_schedule, pair_team_games
from nba_model import (
    ADVANCED_V4_COLUMNS, CONTEXT, MATCHUP_COLUMNS, build_matchups, fit_model, predict, read_context,
    run_backtest,
)
from nbaMatchPredictor import forecast_schedule, main
from nba_rotation import RotationHistory, RotationProjection
from nba_replacement_backtest import learned_preferences, minutes_prediction
from nba_rotation_backtest import market_consensus


def game(day, game_id, home=1, away=2, home_win=1, home_points=None):
    home_points = home_points if home_points is not None else (110 if home_win else 97)
    return {
        "game_id": game_id, "date": pd.Timestamp(day), "season": "2023-24",
        "season_type": "Regular Season", "home_id": home, "away_id": away,
        "home_win": home_win,
        **dict(zip((f"home_{stat.lower()}" for stat in COUNT_STATS),
                   (home_points, 38, 86, 11, 21, 9, 30, 11))),
        **dict(zip((f"away_{stat.lower()}" for stat in COUNT_STATS),
                   (102, 40, 90, 8, 20, 10, 32, 14))),
    }


class PredictorTests(unittest.TestCase):
    def test_coach_history_shifts_minutes_to_a_prior_replacement(self):
        project = RotationProjection(
            list(range(9)), np.full(9, 240 / 9), np.ones(9), np.array([1.0, *([0.0] * 8)]),
        )
        case = {1: 0.9, 0: 0.1}
        self.assertIsNone(learned_preferences(project, [case]))
        learned = learned_preferences(project, [case, case])
        baseline = minutes_prediction(project)
        coach = minutes_prediction(project, learned)
        self.assertEqual(coach[0], 0)
        self.assertGreater(coach[1], baseline[1])
        self.assertAlmostEqual(sum(coach.values()), 240)

    def test_same_day_and_future_results_cannot_change_pregame_features(self):
        first = game("2023-11-01", "first")
        nearby = game("2023-11-02", "nearby", home=3, away=1)
        target = game("2023-11-02", "target", home_win=0)
        future = game("2023-11-03", "future", home_points=170)
        slate = pd.DataFrame([{key: target[key] for key in GAME_FIELDS}])
        replay = build_matchups(pd.DataFrame([first, nearby, target, future])).set_index("game_id")
        served = build_matchups(pd.DataFrame([first]), slate).set_index("game_id")
        combined = build_matchups(pd.DataFrame([first, target]), slate).set_index("game_id")
        pd.testing.assert_series_equal(
            replay.loc["target", list(MATCHUP_COLUMNS)], served.loc["target", list(MATCHUP_COLUMNS)],
        )
        self.assertTrue(combined.index.is_unique)
        self.assertEqual(combined.loc["target", "home_win"], 0)
        self.assertEqual(replay.loc["target", "home_games"], 1)
        self.assertEqual(replay.loc["target", "home_back_to_back"], 1)
        self.assertEqual(replay.loc["future", "away_games"], 2)

    def test_timestamped_context_uses_early_snapshot_only(self):
        target = game("2023-11-03", "target")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "context.csv"
            pd.DataFrame([
                ["target", "2023-11-03T05:45:00-04:00", -100, 12],
                ["target", "2023-11-03T06:01:00-04:00", 900, 35],
            ], columns=["game_id", "available_at", *CONTEXT]).to_csv(path, index=False)
            rows = build_matchups(pd.DataFrame([target]), context=read_context(path))
        self.assertEqual(rows.loc[0, list(CONTEXT)].tolist(), [-100, 12])

    def test_archive_uses_only_reports_before_tip_cutoff_and_prior_minutes(self):
        first = pd.Timestamp("2023-11-01")
        last = pd.Timestamp("2023-11-02")
        schedule = pd.DataFrame([
            ("first", 2024, first, pd.Timestamp("2023-11-01T22:00Z"), "Boston", 1, 2, "Regular Season"),
            ("target", 2024, last, pd.Timestamp("2023-11-02T22:00Z"), "New York", 1, 2, "Regular Season"),
        ], columns=["game_id", "season", "date", "tip_at", "arena_city", "home_id", "away_id", "season_type"])
        reports = pd.DataFrame([
            ("target", pd.Timestamp("2023-11-02 16:30"), 1, 10, "Player A", "Out"),
            ("target", pd.Timestamp("2023-11-02 16:30"), 2, 20, "Player B", "Available"),
            ("target", pd.Timestamp("2023-11-02 17:30"), 1, 10, "Player A", "Available"),
            ("target", pd.Timestamp("2023-11-02 17:30"), 2, 20, "Player B", "Out"),
        ], columns=["game_id", "report_datetime", "team_id", "person_id", "report_player_name", "current_status"])
        played = {("first", 1): [(10, 30.0, 12.0)], ("first", 2): [(20, 22.0, 11.0)],
                  ("target", 1): [(10, 40.0, 22.0)]}
        with patch("nba_archive.pd.read_parquet", return_value=reports), patch(
            "nba_archive.player_minutes", return_value=played,
        ):
            features = context_snapshots(Path("."), [2024], schedule).set_index("game_id")
        self.assertEqual(features.loc["target", "unavailable_minutes_diff"], 30.0)
        self.assertEqual(features.loc["target", "travel_miles_diff"], 0.0)
        self.assertGreater(features.loc["target", "home_travel_miles"], 100)
        self.assertTrue(np.isnan(features.loc["first", "home_travel_miles"]))
        self.assertEqual(travel_miles((40.0, -74.0), (40.0, -74.0)), 0.0)

    def test_rotation_replacements_and_market_cutoff(self):
        rotation = RotationHistory()
        strong = (1, 35.0, 31.0)
        performance = [strong, *[(player, 25.0, 6.0) for player in range(2, 10)]]
        for _ in range(3):
            rotation.observe(None, 2027, 123, performance)
        absent = pd.DataFrame({"person_id": [1], "current_status": ["Out"]})
        available = absent.assign(current_status="Available")
        self.assertEqual(rotation.estimate(available, 2027, 123), (0.0, 0.0))
        lost_minutes, lost_impact = rotation.estimate(absent, 2027, 123)
        self.assertGreater(lost_minutes, 30)
        self.assertGreater(lost_impact, 0)
        self.assertTrue(np.isnan(rotation.estimate(absent.assign(person_id=np.nan), 2027, 123)[0]))
        quotes = [
            ("g", "a", "2026-11-01T20:40Z", 2.0, 1.8),
            ("g", "a", "2026-11-01T20:55Z", 1.5, 2.5),
            ("g", "b", "2026-11-01T21:00Z", 2.0, 2.0),
            ("g", "b", "2026-11-01T21:01Z", 8.0, 1.01),
            ("g", "c", "2026-11-01T20:10Z", 8.0, 1.01),
        ]
        games = pd.DataFrame({"game_id": ["g"], "tip_at": ["2026-11-01T22:00Z"]})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "market.csv"
            pd.DataFrame(quotes, columns=[
                "game_id", "book", "observed_at", "home_decimal", "away_decimal",
            ]).to_csv(path, index=False)
            market = market_consensus(games, path, 20).loc["g"]
        self.assertEqual(market["market_books"], 2)
        self.assertAlmostEqual(market["market"], 0.5625)

    def test_source_pairs_one_game_and_rejects_duplicate_advanced_teams(self):
        rows = []
        for abbreviation, team, win in (("A", 1, "W"), ("B", 2, "L")):
            rows.append({"GAME_ID": "0022300020", "GAME_DATE": "2023-11-03",
                         "MATCHUP": "B @ A", "TEAM_ABBREVIATION": abbreviation, "TEAM_ID": team, "WL": win,
                         **dict.fromkeys(COUNT_STATS, 12)})
        paired = pair_team_games(pd.DataFrame(rows), "2023-24", "Regular Season")
        self.assertEqual(paired[["game_id", "home_id", "away_id", "home_win"]].values.tolist(),
                         [["0022300020", 1, 2, 1]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pair_team_games(pd.DataFrame([*rows, rows[0]]), "2023-24", "Regular Season")
        advanced = pd.DataFrame([
            {"gameId": "0022300020", "teamId": team, **dict.fromkeys(ADVANCED, 1.0)}
            for team in (1, 2)
        ])
        self.assertEqual(advanced_team_rows(advanced, "0022300020", {1, 2}).index.tolist(), [1, 2])
        with self.assertRaisesRegex(ValueError, "team IDs"):
            advanced_team_rows(advanced.assign(teamId=1), "0022300020", {1, 2})
        with self.assertRaisesRegex(ValueError, "two complete"):
            advanced_team_rows(pd.concat([advanced, advanced]), "0022300020", {1, 2})

    def test_scoreboard_maps_home_and_away_and_historical_replay_uses_logs(self):
        day = date(2023, 11, 3)
        with patch("nba_data_source.ScoreboardV3") as source:
            source.return_value.get_dict.return_value = {"scoreboard": {"games": [
                {"gameId": "0022300020", "homeTeam": {"teamId": 1}, "awayTeam": {"teamId": 2}},
                {"gameId": "0012300020", "homeTeam": {"teamId": 3}, "awayTeam": {"teamId": 4}},
            ]}}
            slate = get_schedule(day, ("Regular Season",))
        self.assertEqual(slate[["home_id", "away_id"]].values.tolist(), [[1, 2]])
        args = Namespace(mock_only=False, offline=False, teams=None, team1=None, team2=None)
        with patch("nbaMatchPredictor.get_schedule") as source:
            replay = forecast_schedule(args, pd.DataFrame([game(day, "target")]),
                                       day, date(2023, 11, 4), ("Regular Season",))
            source.assert_not_called()
        self.assertEqual(replay["game_id"].tolist(), ["target"])

    def test_backtest_and_cli_model_round_trip(self):
        games = []
        for year in range(2021, 2024):
            for i, day in enumerate(pd.date_range(f"{year}-11-01", periods=18)):
                games.append({
                    **game(day, f"{year}-{i}", home=1 + i % 2, away=2 - i % 2, home_win=i % 3 != 0),
                    "season": f"{year}-{(year + 1) % 100:02d}",
                })
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = root / "historical.csv"
            artifact = root / "model.joblib"
            games = pd.DataFrame(games).assign(home_win=lambda frame: frame["home_win"].astype(int))
            games.to_csv(fixtures, index=False)
            rows = build_matchups(games)
            selected = run_backtest(rows, root, holdout="2023-24")
            folds = pd.read_csv(root / "folds.csv")
            self.assertTrue(folds["train_end"].lt(folds["test_start"]).all())
            predictions = pd.read_csv(root / "predictions.csv")
            for kind in ("home_rate", "elo", "logistic", "forest"):
                standalone = predictions.loc[predictions["candidate"].eq(kind)]
                self.assertEqual(len(standalone), 36)
            self.assertEqual(predictions.loc[predictions["selected_on_validation"], "candidate"].unique().tolist(),
                             [selected])
            np.testing.assert_allclose(predictions["home_probability"] + predictions["away_probability"], 1)

            common = ["--games-file", str(fixtures), "--output-dir", str(root), "--offline"]
            result = main([*common, "--game-date", "11/12/2023", "--train-only", "--save-model", str(artifact)])
            self.assertEqual(result, 0)
            result = main([*common, "--game-date", "2023-11-13", "--load-model", str(artifact)])
            self.assertEqual(result, 0)
            served = pd.read_csv(root / "forecasts-2023-11-13.csv")
            self.assertEqual(served.loc[0, "training_end"], "2023-11-11")
            self.assertAlmostEqual(served.loc[0, "home_probability"] + served.loc[0, "away_probability"], 1)
            self.assertEqual(main([*common, "--game-date", "2023-11-11", "--load-model", str(artifact)]), 1)
            self.assertEqual(main([*common, "--backtest", "--holdout-season", "2023-24"]), 0)
            metadata = json.loads((root / "backtest.json").read_text())
            self.assertEqual(metadata["selected_on_validation"], selected)
            phase = pd.read_csv(root / "season_phase_metrics.csv")
            self.assertEqual(set(phase["season_phase"]), {"early", "middle"})
            coverage = pd.read_csv(root / "team_coverage.csv")
            self.assertTrue(coverage["advanced_boxscore_coverage"].eq(0).all())

            rows[list(CONTEXT)] = 0.0
            extended = fit_model(rows, "context")
            rows.loc[rows.index[-1], list(CONTEXT)] = np.nan
            fallback = fit_model(rows, "logistic")
            self.assertEqual(predict(extended, rows.tail(2), fallback)["model"].tolist(), ["context", "logistic"])

    def test_advanced_v4_offline_cli_and_pregame_coverage(self):
        games = pd.DataFrame([
            game(day, f"g{i}", home_win=int(i % 3 != 0))
            for i, day in enumerate(pd.date_range("2023-11-01", periods=20))
        ])
        for side, offset in (("home", 2), ("away", 0)):
            for stat in ADVANCED.values():
                games[f"{side}_nba_{stat}"] = np.arange(len(games)) + 100 + offset
        rows = build_matchups(games)
        self.assertFalse(rows.loc[7, list(ADVANCED_V4_COLUMNS)].notna().all())
        self.assertTrue(rows.loc[8, list(ADVANCED_V4_COLUMNS)].notna().all())
        self.assertEqual(rows.loc[8, "nba_off_rating_15_diff"], 2.0)
        adjusted = games.copy()
        adjusted.loc[8:, "home_nba_off_rating"] = 1000
        revised = build_matchups(adjusted)
        pd.testing.assert_series_equal(
            rows.loc[8, list(ADVANCED_V4_COLUMNS)], revised.loc[8, list(ADVANCED_V4_COLUMNS)],
        )
        self.assertEqual(predict(fit_model(rows, "advanced-v4"), rows.iloc[[7, 8]],
                                 fit_model(rows, "logistic"))["model"].tolist(),
                         ["logistic", "advanced-v4"])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fixtures = directory / "games.csv"
            model = directory / "advanced-v4.joblib"
            games.to_csv(fixtures, index=False)
            common = ["--games-file", str(fixtures), "--output-dir", str(directory), "--offline"]
            self.assertEqual(main([*common, "--game-date", "2023-11-19", "--model", "advanced-v4",
                                   "--train-only", "--save-model", str(model)]), 0)
            self.assertEqual(main([*common, "--game-date", "2023-11-20", "--load-model", str(model)]), 0)
            forecast = pd.read_csv(directory / "forecasts-2023-11-20.csv").iloc[0]
            self.assertEqual(forecast["model"], "advanced-v4")
            self.assertAlmostEqual(forecast["home_probability"] + forecast["away_probability"], 1)


if __name__ == "__main__":
    unittest.main()
