"""Paths and constants shared by every step."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("NBAFORECAST_ROOT", Path.cwd()))
RAW = ROOT / "data" / "raw"
FORECASTS = ROOT / "data" / "forecasts"
INJURIES = ROOT / "data" / "injuries"
SCORED = ROOT / "data" / "live_scored.csv"
MONITORING = ROOT / "data" / "monitoring.json"
BACKTEST = ROOT / "data" / "backtest.json"
SLATE_FEATURES = ROOT / "data" / "slate_features.csv"
MODEL_DIR = ROOT / "models" / "champion"
SITE_DATA = ROOT / "site" / "data"

# ESPN box scores and schedules, republished daily by the sportsdataverse project.
SOURCE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FIRST_SEASON = 2018  # seasons are named by the year they end in

TIMEZONE = "America/New_York"
QUANTILES = (0.1, 0.5, 0.9)
TARGET_COVERAGE = 0.8
TARGETS = ("minutes", "points")

# A player stays a candidate for his last known team for this many days / team games.
CANDIDATE_DAYS = 14
CANDIDATE_GAMES = 8


def current_season(today) -> int:
    """Season label for a date. A new season starts in October."""
    return today.year + 1 if today.month >= 10 else today.year
