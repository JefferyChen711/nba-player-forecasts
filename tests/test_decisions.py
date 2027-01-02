import numpy as np
import pandas as pd

from nbaforecast import decisions


def make_result(forecast_is_right):
    """200 players with the same average. Each day half of them score 20 and half score nothing."""
    rng = np.random.default_rng(0)
    parts = []
    for day in pd.date_range("2026-11-01", periods=30):
        points = rng.permutation(np.repeat([0.0, 20.0], 100))
        parts.append(
            pd.DataFrame(
                {
                    "season": 2027,
                    "playoffs": 0,
                    "game_date": day,
                    "athlete_id": range(200),
                    "pts_mean10": 10.0,
                    "inj_status": 5.0,
                    "p_play": 1.0,
                    "points": points if forecast_is_right else 10.0,
                    "actual_points": points,
                }  # fmt: skip
            )
        )
    last = pd.DataFrame(
        {"season": 2026, "played": 1, "athlete_id": np.repeat(range(200), 20), "points": 10.0}
    )
    return pd.concat(parts), last


def test_a_perfect_forecast_matches_hindsight():
    days = decisions.simulate(*make_result(True), 2027)
    np.testing.assert_allclose(days["Forecast"], days["Best possible"])
    assert decisions.gain(days, decisions.BASELINES[0])["low"] > 0


def test_a_forecast_with_no_information_gains_nothing():
    days = decisions.simulate(*make_result(False), 2027)
    assert abs(decisions.gain(days, decisions.BASELINES[0])["points"]) < 1e-9


def test_draft_gives_each_player_to_one_manager():
    rosters = decisions.draft(list(range(200)), np.random.default_rng(0))
    assert rosters.shape == (decisions.TEAMS, decisions.ROSTER)
    assert len(np.unique(rosters)) == rosters.size
