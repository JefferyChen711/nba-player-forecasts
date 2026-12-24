import numpy as np
import pandas as pd
import pytest

from nbaforecast import config, evaluate, monitor
from nbaforecast.model import ForecastModel


@pytest.fixture(scope="module")
def fitted(panel):
    done = panel[panel.played.notna()]
    cut = done.game_date.quantile(0.8)
    model = ForecastModel.fit(done[done.game_date <= cut], rounds=30)
    return model, done[done.game_date > cut]


def test_predictions_are_ordered_and_covered(fitted):
    model, test = fitted
    p = model.predict(test)
    assert p.p_play.between(0, 1).all()
    for t in config.TARGETS:
        assert (p[f"{t}_lo"] <= p[t]).all() and (p[t] <= p[f"{t}_hi"]).all()
        assert (p[f"{t}_lo"] >= 0).all()
    m = evaluate.metrics(evaluate.attach_actuals(test, p))
    assert 0.65 < m["points_coverage"] < 0.95


def test_save_and_load_give_the_same_forecast(fitted, tmp_path):
    model, test = fitted
    model.save(tmp_path)
    loaded = ForecastModel.load(tmp_path)
    pd.testing.assert_frame_equal(model.predict(test), loaded.predict(test))


def test_calibration_uses_only_the_latest_games(fitted):
    meta = fitted[0].meta
    assert meta["calibrated_from"] <= meta["trained_through"]


def test_walk_forward_trains_only_on_earlier_months(panel, monkeypatch):
    done = panel[panel.game_date >= "2026-12-01"]
    seen = []
    original = ForecastModel.fit.__func__

    def spy(cls, rows, **args):
        seen.append(rows.game_date.max())
        return original(cls, rows, **args)

    monkeypatch.setattr(ForecastModel, "fit", classmethod(spy))
    history = panel[panel.game_date < "2026-12-01"].assign(season=2026)
    result = evaluate.walk_forward(pd.concat([history, done]), [2027], rounds=5)
    months = result.game_date.dt.to_period("M").unique()
    assert len(seen) == len(months)
    assert all(last < m.start_time for last, m in zip(seen, months, strict=True))


def test_psi_flags_a_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert monitor.psi(a, pd.Series(rng.normal(size=5000))) < 0.02
    assert monitor.psi(a, pd.Series(rng.normal(1, 1, 5000))) > monitor.PSI_LIMIT
