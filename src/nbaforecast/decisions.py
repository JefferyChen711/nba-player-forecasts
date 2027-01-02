"""Does the forecast lead to better choices than an average?

A simple fantasy season. Managers draft 13 players on last season's scoring, then start five of
those who have a game each day. Every strategy manages the same rosters on the same days and is
paid in actual points, so the only difference is who gets started.
"""

import numpy as np
import pandas as pd

LEAGUES, TEAMS, ROSTER, STARTERS = 100, 10, 13, 5
BASELINES = ["10-game average", "10-game average + injury report"]
FORECAST = "Forecast"


def scores(rows: pd.DataFrame) -> dict[str, pd.Series]:
    """What each strategy ranks players by, using only what was known before tip-off."""
    ruled_out = rows.inj_status <= 1  # Out or Doubtful
    return {
        BASELINES[0]: rows.pts_mean10,
        BASELINES[1]: rows.pts_mean10.where(~ruled_out, 0.0),
        FORECAST: rows.p_play * rows.points,
    }


def draft(pool: list[int], rng: np.random.Generator) -> np.ndarray:
    """Snake draft in which each manager takes one of the three best players left."""
    left = list(range(len(pool)))
    rosters = [[] for _ in range(TEAMS)]
    for turn in range(ROSTER):
        order = range(TEAMS) if turn % 2 == 0 else range(TEAMS - 1, -1, -1)
        for team in order:
            rosters[team].append(left.pop(rng.integers(3)))
    return np.array(rosters)


def simulate(
    result: pd.DataFrame, panel: pd.DataFrame, season: int, starters: int = STARTERS, seed: int = 0
) -> pd.DataFrame:
    """Average points per lineup for each day and strategy, plus the best possible lineup."""
    rng = np.random.default_rng(seed)
    last = panel[(panel.season == season - 1) & (panel.played == 1)]
    average = last.groupby("athlete_id").points.agg(["mean", "size"])
    average = average[average["size"] >= 20]["mean"].sort_values(ascending=False)
    rows = result[(result.season == season) & (result.playoffs == 0)]
    average = average[average.index.isin(rows.athlete_id)]
    pool = average.index[: TEAMS * ROSTER + 10].tolist()
    rows = rows[rows.athlete_id.isin(pool)]

    def grid(values: pd.Series) -> np.ndarray:
        table = rows.assign(v=values).pivot(index="game_date", columns="athlete_id", values="v")
        return table.reindex(columns=pool).to_numpy()

    actual = np.nan_to_num(grid(rows.actual_points.fillna(0.0)))
    rosters = np.concatenate([draft(pool, rng) for _ in range(LEAGUES)])
    days = np.sort(rows.game_date.unique())
    out = pd.DataFrame(index=pd.Index(days, name="game_date"))
    paid = actual[:, rosters]  # day x roster x player
    has_choice = (~np.isnan(grid(rows.pts_mean10)[:, rosters])).sum(axis=2) > starters
    weight = np.maximum(has_choice.sum(axis=1), 1)
    for name, value in (scores(rows) | {"Best possible": rows.actual_points.fillna(0.0)}).items():
        ranked = np.nan_to_num(grid(value), nan=-1.0)[:, rosters]
        pick = np.argsort(-ranked, axis=2, kind="stable")[:, :, :starters]
        total = np.take_along_axis(paid, pick, axis=2).sum(axis=2)
        out[name] = np.where(has_choice, total, 0).sum(axis=1) / weight
    return out[has_choice.any(axis=1)]


def gain(days: pd.DataFrame, baseline: str, seed: int = 0) -> dict:
    """Extra points per lineup over a baseline, with a 95% interval from resampling weeks."""
    diff = days[FORECAST] - days[baseline]
    weeks = [d.to_numpy() for _, d in diff.groupby(diff.index.to_period("W"))]
    rng = np.random.default_rng(seed)
    draws = [
        np.concatenate([weeks[i] for i in rng.integers(len(weeks), size=len(weeks))]).mean()
        for _ in range(2000)
    ]
    low, high = np.quantile(draws, [0.025, 0.975])
    base = days[baseline].mean()
    return {
        "points": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "percent": float(diff.mean() / base),
        "gap_closed": float(diff.mean() / (days["Best possible"].mean() - base)),
    }


def report(result: pd.DataFrame, panel: pd.DataFrame, seasons: list[int]) -> dict:
    days = pd.concat([simulate(result, panel, s) for s in seasons])
    return {
        "leagues": LEAGUES,
        "teams": TEAMS,
        "roster": ROSTER,
        "starters": STARTERS,
        "days": int(len(days)),
        "points_per_lineup": {name: float(days[name].mean()) for name in days},
        "gain_over": {name: gain(days, name) for name in BASELINES},
        "by_season": {
            str(s): {b: gain(simulate(result, panel, s), b) for b in BASELINES} for s in seasons
        },
        "by_starters": {
            str(k): {
                b: gain(pd.concat([simulate(result, panel, s, k) for s in seasons]), b)
                for b in BASELINES
            }
            for k in (3, 5, 8)
        },
    }
