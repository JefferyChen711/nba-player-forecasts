"""Live scoring checks, feature drift and data freshness."""

import numpy as np
import pandas as pd

from .config import TARGET_COVERAGE, TARGETS
from .evaluate import metrics

COVERAGE_TOLERANCE = 0.06
MAE_TOLERANCE = 1.10
PSI_LIMIT = 0.20
MIN_APPEARANCES = 300
WINDOW_DAYS = 28
DRIFT_DAYS = 14
# The source refreshes around 12:40 UTC on the day after a game.
BOX_SCORE_DUE = pd.Timedelta(days=1, hours=14)
MIN_DRIFT_ROWS = 1500  # about a week of games, so opening night cannot raise an alert
# Player features only. Team and calendar features take few distinct values in two weeks, and
# crossed the limit in most of the backtest while the model stayed accurate.
DRIFT_FEATURES = ["min_ewm10", "pts_ewm10", "min_std10", "ppm_ewm20", "fg3a_ewm10", "fta_ewm10"]


def psi(reference: pd.Series, recent: pd.Series, bins: int = 10) -> float:
    """Population stability index. 0 is identical, above 0.2 is a clear shift."""
    reference, recent = reference.dropna(), recent.dropna()
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    inner = edges[1:-1]
    a = np.bincount(np.searchsorted(inner, reference, side="right"), minlength=len(inner) + 1)
    b = np.bincount(np.searchsorted(inner, recent, side="right"), minlength=len(inner) + 1)
    a, b = np.clip(a / a.sum(), 1e-4, None), np.clip(b / b.sum(), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def feature_drift(panel: pd.DataFrame) -> dict:
    """Last two weeks of games against the 365 days before them."""
    done = panel[panel.played.notna()]
    split = done.game_date.max() - pd.Timedelta(days=DRIFT_DAYS)
    recent = done[done.game_date > split]
    before = done[(done.game_date <= split) & (done.game_date > split - pd.Timedelta(days=365))]
    if min(len(recent), len(before)) < MIN_DRIFT_ROWS:
        return {}
    return {f: round(psi(before[f], recent[f]), 4) for f in DRIFT_FEATURES}


def missing_games(box: pd.DataFrame, games: pd.DataFrame, now: pd.Timestamp) -> list[str]:
    """Games that should have a box score by now but do not."""
    season = games[games.season == games.season.max()]
    due = season[season.game_date.dt.tz_localize("UTC") + BOX_SCORE_DUE < now]
    late = due[~due.game_id.isin(box.game_id)]
    return [
        f"{d:%Y-%m-%d} {a}@{h}"
        for d, a, h in zip(
            late.game_date, late.away_abbreviation, late.home_abbreviation, strict=True
        )
    ]


def check(scored: pd.DataFrame, reference: dict, drift: dict, late: list[str]) -> dict:
    """Compare the last 28 days of live forecasts with the backtest and list alerts."""
    alerts = []
    window = {}
    if len(scored):
        dates = pd.to_datetime(scored.game_date)
        window = metrics(scored[dates > dates.max() - pd.Timedelta(days=WINDOW_DAYS)])
    if window.get("appearances", 0) >= MIN_APPEARANCES:
        for t in TARGETS:
            coverage, mae = window[f"{t}_coverage"], window[f"{t}_mae"]
            if abs(coverage - TARGET_COVERAGE) > COVERAGE_TOLERANCE:
                alerts.append({"kind": "coverage", "detail": f"{t} coverage is {coverage:.1%}"})
            limit = reference[f"{t}_mae"] * MAE_TOLERANCE
            if mae > limit:
                alerts.append(
                    {"kind": "error", "detail": f"{t} error {mae:.2f} is above {limit:.2f}"}
                )
    for name, value in drift.items():
        if value > PSI_LIMIT:
            alerts.append({"kind": "drift", "detail": f"{name} PSI is {value:.2f}"})
    if late:
        alerts.append({"kind": "freshness", "detail": "No box score for " + ", ".join(late[:10])})
    return {"last_28_days": window, "drift": drift, "missing_games": late, "alerts": alerts}
