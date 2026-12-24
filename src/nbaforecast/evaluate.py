"""Metrics and the walk-forward backtest."""

import logging

import numpy as np
import pandas as pd

from .config import QUANTILES, TARGETS
from .model import ForecastModel

log = logging.getLogger(__name__)
GROUPS = ["low", "medium", "high"]


def pinball(y, q, alpha) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def metrics(df: pd.DataFrame) -> dict:
    """Score rows that hold both predictions and outcomes (`actual_*`, `played`)."""
    on = df[df.played == 1]
    out = {"forecasts": int(len(df)), "appearances": int(len(on))}
    if len(df):
        out["brier"] = float(((df.p_play - df.played) ** 2).mean())
    if not len(on):
        return out
    for t in TARGETS:
        y, lo, hi = on[f"actual_{t}"], on[f"{t}_lo"], on[f"{t}_hi"]
        out[f"{t}_mae"] = float((y - on[t]).abs().mean())
        out[f"{t}_coverage"] = float(y.between(lo, hi).mean())
        out[f"{t}_width"] = float((hi - lo).mean())
        out[f"{t}_pinball"] = float(
            np.mean([pinball(y, q, a) for q, a in zip([lo, on[t], hi], QUANTILES, strict=True)])
        )
    return out


def attach_actuals(rows: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    actual = rows[["minutes", "points"]].add_prefix("actual_")
    return pd.concat([rows.drop(columns=["minutes", "points"]), actual, predictions], axis=1)


def walk_forward(panel: pd.DataFrame, seasons: list[int], **fit_args) -> pd.DataFrame:
    """Predict each month with a model trained only on games before that month."""
    done = panel[panel.played.notna()]
    test = done[done.season.isin(seasons)]
    parts = []
    for month, rows in test.groupby(test.game_date.dt.to_period("M")):
        history = done[done.game_date < month.start_time]
        model = ForecastModel.fit(history, **fit_args)
        parts.append(attach_actuals(rows, model.predict(rows)))
        log.info("backtested %s: %d rows", month, len(rows))
    return pd.concat(parts)


def naive_ranges(result: pd.DataFrame, panel: pd.DataFrame, seasons: list[int]) -> dict:
    """10-game average +/- z spreads, with z set for 80% coverage on the earlier seasons."""
    out = {}
    past = panel[(panel.played == 1) & (panel.season < min(seasons))]
    test = result[result.played == 1]
    for t, short in [("minutes", "min"), ("points", "pts")]:
        mean, std = f"{short}_mean10", f"{short}_std10"
        p = past[past[std] > 0]
        z = float(((p[t] - p[mean]).abs() / p[std]).quantile(0.8))
        x = test[test[std] > 0]
        lo, hi = (x[mean] - z * x[std]).clip(lower=0), x[mean] + z * x[std]
        out[t] = {
            "coverage": float(x[f"actual_{t}"].between(lo, hi).mean()),
            "width": float((hi - lo).mean()),
        }
    return out


def report(result: pd.DataFrame, panel: pd.DataFrame, seasons: list[int]) -> dict:
    on = result[result.played == 1]
    base_rate = panel[panel.season < min(seasons)].played.mean()
    baselines = {
        name: {t: float((on[f"actual_{t}"] - on[f"{s}_{col}"]).abs().mean()) for t, s in pairs}
        for name, col in [("last_10_average", "mean10"), ("season_average", "season")]
        for pairs in [[("minutes", "min"), ("points", "pts")]]
    }
    return {
        "seasons": seasons,
        "first_game": str(result.game_date.min().date()),
        "last_game": str(result.game_date.max().date()),
        "model": metrics(result),
        "by_season": {str(s): metrics(r) for s, r in result.groupby("season")},
        "by_month": [
            {"month": str(m)} | metrics(r)
            for m, r in result.groupby(result.game_date.dt.to_period("M"))
        ],
        "by_minute_group": {GROUPS[int(g)]: metrics(r) for g, r in result.groupby("minute_group")},
        "baseline_mae": baselines,
        "baseline_ranges": naive_ranges(result, panel, seasons),
        "baseline_brier": float(((base_rate - result.played) ** 2).mean()),
    }
