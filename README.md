# Sports Analytics AI

A Python project that forecasts NBA matchup winners. Each forecast gives one home-win probability and its away-win complement.

## Setup

Use Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Forecasts

```bash
# Today's slate. The season is inferred from today's date in Eastern time.
python nbaMatchPredictor.py

# Replay the historical slate using only history from before that date.
python nbaMatchPredictor.py --game-date 2024-12-25

# Run a mock matchup. The first team is designated home.
python nbaMatchPredictor.py --mock-only --team1 "Boston Celtics" --team2 "Los Angeles Lakers"

# Train once and reuse the model on later dates.
python nbaMatchPredictor.py --train-only --save-model nba_data/nba-model.joblib
python nbaMatchPredictor.py --load-model nba_data/nba-model.joblib
```

The forecast CSV includes game IDs, probabilities, model version, training cutoff, and input fingerprints. A saved model can only forecast games dated after its latest training game. Load model files you created or trust.

Use `--seasons` to change the default four-season history. `--season` sets the final season loaded from the NBA. `--teams` filters scoreboard output, and `--games-per-team` limits the fitting set to the union of each team's last N games while retaining earlier games for feature history.

## Backtesting

```bash
python nbaMatchPredictor.py --backtest --season-type "Regular Season"
python nbaMatchPredictor.py --backtest --calibrate --save-model nba_data/nba-model.joblib
```

The backtest uses expanding training windows and scores one game per row. It selects a core model using pooled validation log loss, then reports that model on the held-out season. The default holdout is the latest available completed season. Use `--holdout-season` to lock a specific season. At least two earlier seasons are required for training and validation. The optional calibration step fits a sigmoid on a separate set of earlier games when there are enough observations.

The core comparison includes the historical home-win rate, home-adjusted Elo, regularized logistic regression, and a Random Forest. Logistic variants compare 5-game form, 15-game form, and both together, each alongside season-to-date form. Additional runs measure changes from adding team form, the Four Factors, rest, travel, and player availability. The opponent-adjusted net rating uses pregame opponent Elo and a venue adjustment. Use accuracy to assess winner picks and log loss, Brier score, and reliability bins to assess the probabilities. Weekly block intervals measure the paired log-loss difference against Elo. Default forecasts use logistic regression unless you choose a model or load a model selected by the backtest.

By default, results go to `nba_data/runs/`. A backtest writes `predictions.csv`, `metrics.csv`, `calibration.csv`, `folds.csv`, `season_phase_metrics.csv`, `team_coverage.csv`, `model_coverage.csv`, and `backtest.json`. Season phase uses the smaller of the two teams' pregame counts. Early means fewer than 10 games, middle means 10–49, and late means at least 50. Team coverage includes raw V3 boxes and usable pregame advanced features. Model coverage records when an optional model could not be fit. The JSON records the input fingerprint, model version, settings, and dependencies.

## Data and forecast timing

Game logs are paired by game ID. The official result provides the home-win label. For each game, feature history contains only completed games dated before the forecast date. Training and serving use the same feature builder. Team form uses 5-game, 15-game, and season-to-date estimates of possession-adjusted efficiency, recent opponent Elo, pace, and the Four Factors. The basic box-score possession and turnover measures are estimates. Historical neutral-site status can be supplied through the game snapshot when known.

League game logs are cached by season and season type. Historical forecasts use the archived game logs to identify fixtures, so they can replay completed games. The live scoreboard identifies today's or upcoming scheduled fixtures. `--offline` uses local data, and `--games-file` accepts a normalized snapshot produced by the league cache. Combine multiple cached CSVs by keeping one header and preserving the game ID strings. The required columns are `game_id,date,season,season_type,home_id,away_id,home_win` and a `home_` and `away_` version of each of `pts,fgm,fga,fg3m,fta,oreb,dreb,tov`.

### Optional inputs

- `--advanced` fetches and caches the named team-level dataset from `BoxScoreAdvancedV3`. A team's advanced rolling features require at least three valid box scores among its last five games. Historical downloads can be slow. Combine `--offline --advanced` to use cached advanced scores. The advanced model can fall back to basic logistic regression when coverage is missing.
- `--context-file PATH` accepts `game_id,available_at,travel_miles_diff,unavailable_minutes_diff`. Use home minus away for each difference and a timestamp with a UTC offset. Supply `tip_at` with a UTC offset in the game snapshot to use the latest context available one hour before scheduled tip. The fallback cutoff when tip time is missing is 6 a.m. Eastern. Optional individual-team columns provide team-level coverage. The backtest compares optional models with basic logistic regression on the same covered test games and also reports a baseline trained on the same covered training games.
- Choose `--model advanced`, `--model travel`, `--model availability`, or `--model context` for optional features. Use corresponding data flags when loading a saved model. The prediction output identifies any game-level fallback.

### Advanced V4 model

`advanced-v4` is a project model version built on the NBA's `BoxScoreAdvancedV3` team feed. It adds 5- and 15-game advanced trends, expected matchup pace, and a net-rating gap to the basic logistic model. Each team needs three valid advanced boxes in its last five games and eight in its last 15. If training or fixture coverage is insufficient, the model uses the basic logistic fallback. V4 coverage is included in `team_coverage.csv` and `model_coverage.csv`.

```bash
python nbaMatchPredictor.py --model advanced-v4 --train-only --save-model nba_data/advanced-v4.joblib
python nbaMatchPredictor.py --load-model nba_data/advanced-v4.joblib
```

Fetching is automatic for V4. Add `--offline` to read cached boxes without network requests, or supply a normalized game snapshot with `home_nba_*` and `away_nba_*` fields for `off_rating`, `def_rating`, `pace`, `efg`, `oreb_pct`, and `turnover_ratio`. Run `--backtest --advanced` to compare V4 with the existing advanced and basic models on covered historical games.

## Replay the five-season archive run

The source is the [SportsDataverse NBA Stats archive](https://github.com/sportsdataverse/hoopR-nba-stats-data/tree/ffc5291a5469b163733fdee170d789be73a49bb5/nba_stats) at revision `ffc5291a5469b163733fdee170d789be73a49bb5`. Place `nba_stats_schedule_master.parquet` and the `team_boxscores_YYYY.parquet`, `player_boxscores_YYYY.parquet`, and `injury_report_YYYY.parquet` files for end years 2022–2026 in `nba_data/hoopr-source/`. Archive preparation also requires `pyarrow`.

```bash
python nba_archive.py nba_data/hoopr-source nba_data/hoopr-normalized --end-years 2022 2023 2024 2025 2026
python nbaMatchPredictor.py --offline --advanced --calibrate --backtest --holdout-season 2025-26 \
  --games-file nba_data/hoopr-normalized/games.csv \
  --context-file nba_data/hoopr-normalized/context.csv \
  --output-dir nba_data/runs/five-season-holdout
```

Travel is the straight-line distance from the team's previous game city to the current one. Actual itineraries may differ. Injury impact weights each listed player's average minutes from up to 10 earlier appearances for the same team by reported status. The archive calculation uses the latest official matchup report within the cutoff. An absent, unsubmitted, or unresolved report leaves the corresponding team's estimate missing. These archive files supply traditional boxes and injury reports. V3 advanced coverage depends on the local advanced box-score cache.

## Regression tests

```bash
python -m unittest discover -s tests -v
```

The tests use offline fixtures to check date boundaries, game pairing, advanced data validation, timestamped context, backtesting, and model save/load.
