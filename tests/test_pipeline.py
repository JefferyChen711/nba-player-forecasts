import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nbaforecast import api, config, features, injuries, monitor, pipeline
from nbaforecast.model import ForecastModel

NO_NEWS = pd.DataFrame(columns=injuries.COLUMNS)


@pytest.fixture
def ready(project, league, panel):
    box, games = league
    ForecastModel.fit(panel, rounds=10).save(config.MODEL_DIR)
    tip = games[~games.status_type_completed].game_date_time.min()
    now = (tip - pd.Timedelta(hours=8)).tz_convert("UTC")
    return box, games, panel, now


def finish(box, forecast_rows):
    """Box score rows in which every forecast player hits his forecast."""
    template = box.iloc[[0] * len(forecast_rows)].reset_index(drop=True)
    return template.assign(
        game_id=forecast_rows.game_id.to_numpy(),
        game_date=pd.to_datetime(forecast_rows.game_date).to_numpy(),
        athlete_id=forecast_rows.athlete_id.to_numpy(),
        played=1,
        minutes=forecast_rows.minutes.to_numpy(),
        points=forecast_rows.points.to_numpy(),
    )


def test_forecast_then_score(ready):
    box, games, panel, now = ready
    out = pipeline.forecast(panel, games, now)
    assert out.game_date.nunique() == 1 and out.game_id.nunique() == 2
    assert len(pipeline.score(box)) == 0  # nothing has been played yet
    scored = pipeline.score(pd.concat([box, finish(box, out)]))
    assert len(scored) == len(out)
    assert (scored.actual_points == scored.points).all()


def test_started_games_are_never_rewritten(ready):
    _, games, panel, now = ready
    first = pipeline.forecast(panel, games, now)
    early = first.game_id.min()
    moved = games.copy()
    moved.loc[moved.game_id == early, "game_date_time"] -= pd.Timedelta(hours=5)
    later = now + pd.Timedelta(hours=4)
    second = pipeline.forecast(panel, moved, later)
    kept = second[second.game_id == early]
    assert (pd.to_datetime(kept.generated_at) == now.floor("s")).all()
    assert (pd.to_datetime(second[second.game_id != early].generated_at) > now).all()


def test_late_forecasts_do_not_count(ready):
    box, games, panel, now = ready
    out = pipeline.forecast(panel, games, now)
    path = config.FORECASTS / f"{out.game_date.iloc[0]}.csv"
    out.assign(generated_at=out.tipoff).to_csv(path, index=False)
    assert len(pipeline.score(pd.concat([box, finish(box, out)]))) == 0


def test_pending_game_does_not_look_like_a_missed_game(ready):
    box, games, _, _ = ready
    pending = games[games.game_date == box.game_date.max()]
    before = box[~box.game_id.isin(pending.game_id)]
    now = pending.game_date_time.max() + pd.Timedelta(hours=1)
    panel = features.build_panel(before, pipeline.known_games(before, games, now), NO_NEWS)
    slate = panel[panel.game_id.isin(pipeline.next_slate(games, now).game_id)]
    last = before[before.game_date == before.game_date.max()]
    played = slate[slate.athlete_id.isin(last[last.played == 1].athlete_id)]
    assert len(played) and (played.team_games_missed == 0).all()


def test_promotion_rule():
    good = {f"{t}_{m}": v for t in config.TARGETS for m, v in [("pinball", 1.0), ("coverage", 0.8)]}
    assert pipeline.should_promote(good, None)
    assert pipeline.should_promote(good, good)
    assert not pipeline.should_promote(good | {"points_pinball": 1.2}, good)
    assert not pipeline.should_promote(good | {"points_coverage": 0.6}, good)


def test_retrain_schedule(ready):
    today = pd.Timestamp("2027-02-20")
    history = config.MODEL_DIR.parent / pipeline.HISTORY
    pipeline.write_json(history, [{"date": "2027-02-16"}])
    drift = [{"kind": "drift"}]
    late = [{"kind": "freshness"}]
    assert pipeline.retrain_reason([], today, today) is None
    assert pipeline.retrain_reason(late, today, today) is None
    assert pipeline.retrain_reason(drift, today, today) == "alert: drift"
    week = today + pd.Timedelta(days=3)
    assert pipeline.retrain_reason([], week, week) == "weekly"
    assert pipeline.retrain_reason([], week, today - pd.Timedelta(days=60)) is None


def test_retrain_leaves_the_last_week_out(project, panel):
    today = pd.Timestamp("2027-02-20")
    first = pipeline.retrain(panel, today, "first model")
    meta = ForecastModel.load(config.MODEL_DIR).meta
    assert first["promoted"] and meta["trained_through"] < first["holdout"][0]


def test_alerts_on_bad_coverage(ready):
    box, games, panel, now = ready
    out = pipeline.forecast(panel, games, now)
    scored = pipeline.score(pd.concat([box, finish(box, out)]))
    many = pd.concat([scored] * 20).assign(actual_points=90.0)
    reference = {"minutes_mae": 5.0, "points_mae": 5.0}
    kinds = [a["kind"] for a in monitor.check(many, reference, {"x": 0.5}, [])["alerts"]]
    assert {"coverage", "error", "drift"} <= set(kinds)


def test_missing_games(league):
    box, games = league
    last = box.game_id.max()
    next_day = games[games.game_id == last].game_date.iloc[0].tz_localize("UTC") + pd.Timedelta(
        days=1
    )
    late, early = next_day + pd.Timedelta(hours=15), next_day + pd.Timedelta(hours=10)
    assert monitor.missing_games(box, games, late) == []
    without = box[box.game_id != last]
    assert len(monitor.missing_games(without, games, late)) == 1
    assert monitor.missing_games(without, games, early) == []  # before the source refreshes


def test_api(ready):
    _, games, panel, now = ready
    out = pipeline.forecast(panel, games, now)
    api.model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json()["latest_forecast"] == out.game_date.iloc[0]
    team = out.team.iloc[0]
    rows = client.get("/forecasts", params={"team": team.lower()}).json()
    assert rows and {r["team"] for r in rows} == {team}
    assert client.get("/forecasts", params={"date": "1999-01-01"}).status_code == 404
    assert client.get("/forecasts", params={"date": "../../x"}).status_code == 422
    body = {"athlete_id": int(out.athlete_id.iloc[0]), "changes": {"min_ewm3": 5}}
    answer = client.post("/what-if", json=body).json()
    assert set(answer) == {"player", "forecast", "what_if"}
    bad = client.post("/what-if", json=body | {"changes": {"nope": 1}})
    assert bad.status_code == 422
    api.model.cache_clear()
