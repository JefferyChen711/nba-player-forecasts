# NBA player forecasts

Forecasts every NBA player's minutes and points before tip-off, with a range built to hold the real
result 80% of the time. A scheduled job scores the earlier forecasts, checks model health, retrains
when needed and publishes the next day of games.

[![CI](https://github.com/JefferyChen711/nba-player-forecasts/actions/workflows/ci.yml/badge.svg)](https://github.com/JefferyChen711/nba-player-forecasts/actions/workflows/ci.yml)
[![Nightly forecast](https://github.com/JefferyChen711/nba-player-forecasts/actions/workflows/nightly.yml/badge.svg)](https://github.com/JefferyChen711/nba-player-forecasts/actions/workflows/nightly.yml)

**[Dashboard](https://jefferychen711.github.io/nba-player-forecasts/)** · [Saved forecasts](data/forecasts) · [Training history](models/history.json)

## Results

Walk-forward backtest: each month from October 2025 to December 22, 2026 was predicted by a model
trained only on earlier games (36,778 player appearances).

| Average miss | Minutes | Points |
| --- | --- | --- |
| **This model** | **4.63** | **4.44** |
| Last 10 games average | 5.15 | 4.66 |
| Season average | 5.22 | 4.67 |
| Gain over the 10-game average | 10.1% | 4.8% |

| 80% range | Minutes | Points |
| --- | --- | --- |
| Results inside the range | 80.7% | 80.5% |
| Average width | 15.0 | 14.4 |
| Width of 10-game average ± spread, at similar coverage | 16.9 | 14.8 |

The play probability has a Brier score of 0.122, against 0.205 for always guessing the average rate.

These are backtest numbers. Live results are kept apart in `data/live_scored.csv` and on the
dashboard. Only forecasts generated before tip-off count, and the commit history shows when each was saved.

## How it works

```mermaid
flowchart LR
  A[Box scores and schedule] --> B[Data checks]
  B --> C[Point-in-time features]
  C --> D[Score earlier forecasts]
  D --> E[Coverage, error, drift and freshness checks]
  E -->|weekly or on alert| F[Train challenger]
  F -->|holds up on an unseen week| G[Champion model]
  E --> G
  G --> H[Next forecasts]
  H --> I[Dashboard and API]
```

- **Three questions per player:** will he play, how many minutes if he does, how many points if he does.
- **Model:** LightGBM. A classifier with isotonic calibration gives the chance to play. Quantile
  models for the 10th, 50th and 90th percentiles give minutes and points.
- **Ranges:** conformalized quantile regression on the latest 45 game days, done separately for low, medium
  and high minute players.
- **Features:** 37, covering recent form, stability, role, availability, rest, opponent and teammates' missed games.
- **Leakage:** training and serving share one feature function. A test deletes all later results and
  checks that no feature moves.
- **Monitoring:** alerts when 28-day coverage is over 6 points from 80%, error is over 10% above the
  backtest, a player feature has a PSI above 0.2, or box scores are late. Alerts open a GitHub issue.
- **Retraining:** weekly, or sooner on a model alert. A challenger replaces the champion only if its
  quantile loss is within 1% or better, and its coverage is healthy, on a week neither has trained on.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
nbaforecast nightly     # ingest, score, monitor, retrain if due, forecast
nbaforecast backtest    # takes a few minutes
pytest
python -m http.server -d site 8080   # dashboard
```

The API:

```bash
docker build -t nbaforecast . && docker run -p 8000:8000 nbaforecast
curl 'localhost:8000/forecasts?team=LAL'
curl -X POST localhost:8000/what-if -H 'content-type: application/json' \
  -d '{"athlete_id": 5104157, "changes": {"min_ewm3": 24}}'
```

Interactive docs are at `localhost:8000/docs`. `render.yaml` deploys the same image to Render.

## Layout

| Path | Contents |
| --- | --- |
| `src/nbaforecast` | `data`, `features`, `model`, `evaluate`, `monitor`, `pipeline`, `api` |
| `data/forecasts` | One file per game date, saved before tip-off |
| `models` | Current champion, and a log of every training run |
| `site` | Static dashboard |
| `.github/workflows` | Tests and Docker smoke test on every push, and the daily run |

## Limits

- Same-day injury news is not used, so a late scratch is missed.
- A player gets no forecast for his first game of the season, or his first after a trade.
- `what-if` changes only the features you pass. It does not recompute related ones.

Data: ESPN box scores and schedules, republished by
[sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data). Raw files are not stored here.
Not betting advice.
