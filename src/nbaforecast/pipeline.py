"""The nightly steps. Each one can be rerun safely."""

import json
import logging

import numpy as np
import pandas as pd

from . import config, data, decisions, evaluate, features, injuries, monitor
from .model import ForecastModel

log = logging.getLogger(__name__)

HOLDOUT_DAYS = 7
RETRAIN_EVERY_DAYS = 7
RETRAIN_ON_ALERT_DAYS = 3
HISTORY = "history.json"
FORECAST_COLUMNS = [
    "game_date", "tipoff", "generated_at", "model_trained_through", "game_id", "athlete_id",
    "player", "team", "opponent", "home", "p_play", "minutes", "minutes_lo", "minutes_hi",
    "points", "points_lo", "points_hi", "injury_status",
]  # fmt: skip
STATUS_LABEL = {code: name for name, code in injuries.STATUS_CODE.items()} | {
    injuries.NOT_LISTED: "Not listed"
}


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


# --- forecast ---------------------------------------------------------------------------------


def next_slate(games: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Games not yet started on the next date that has any."""
    ahead = games[(games.game_date_time > now) & ~games.status_type_completed.astype(bool)]
    return ahead[ahead.game_date == ahead.game_date.min()]


def known_games(box: pd.DataFrame, games: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Finished games with a box score, plus the next slate.

    A game that is under way, or whose box score is late, must not look like a game that every
    player missed. Leaving it out keeps rest days and games missed consistent with each other.
    """
    slate = next_slate(games, now)
    return games[games.game_id.isin(box.game_id) | games.game_id.isin(slate.game_id)]


def forecast(panel: pd.DataFrame, games: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Forecast the next slate. Rows for games that already started are never touched."""
    slate = next_slate(games, now)
    if slate.empty:
        log.info("no upcoming games")
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    model = ForecastModel.load(config.MODEL_DIR)
    rows = panel[panel.game_id.isin(slate.game_id)].reset_index(drop=True)
    names = pd.concat(
        [
            games[["home_id", "home_abbreviation"]].set_axis(["id", "abbr"], axis=1),
            games[["away_id", "away_abbreviation"]].set_axis(["id", "abbr"], axis=1),
        ]
    ).drop_duplicates("id", keep="last")
    abbr = names.set_index("id").abbr
    tip = slate.set_index("game_id").game_date_time.dt.tz_convert("UTC")
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    out = model.predict(rows).assign(
        game_date=rows.game_date.dt.strftime("%Y-%m-%d"),
        tipoff=rows.game_id.map(tip).dt.strftime(fmt),
        generated_at=now.strftime(fmt),
        model_trained_through=model.meta["trained_through"],
        game_id=rows.game_id,
        athlete_id=rows.athlete_id,
        player=rows.athlete_display_name,
        team=rows.team_id.map(abbr),
        opponent=rows.opp_id.map(abbr),
        home=rows.home.astype(int),
        injury_status=rows.inj_status.map(STATUS_LABEL).fillna("No report"),
    )[FORECAST_COLUMNS]
    out = out.round({"p_play": 3} | {c: 1 for c in FORECAST_COLUMNS[11:17]})

    path = config.FORECASTS / f"{out.game_date.iloc[0]}.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~old.game_id.isin(out.game_id)], out], ignore_index=True)
    out = out.sort_values(["tipoff", "game_id", "team", "points"], ascending=[True] * 3 + [False])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    inputs = rows[["athlete_id", "athlete_display_name", "game_id", *features.FEATURES]]
    inputs.to_csv(config.SLATE_FEATURES, index=False)
    log.info("wrote %s: %d players in %d games", path.name, len(out), out.game_id.nunique())
    return out


# --- score ------------------------------------------------------------------------------------


def score(box: pd.DataFrame) -> pd.DataFrame:
    """Join every saved forecast made before tip-off to what happened."""
    files = sorted(config.FORECASTS.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    saved = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    saved = saved[pd.to_datetime(saved.generated_at) < pd.to_datetime(saved.tipoff)]
    # Matching the date too leaves out games that were postponed after being forecast.
    done = box.assign(game_date=box.game_date.dt.strftime("%Y-%m-%d"))
    saved = saved.merge(
        done[["game_id", "game_date"]].drop_duplicates(), on=["game_id", "game_date"]
    )
    actual = done[["game_id", "athlete_id", "played", "minutes", "points"]]
    actual = actual.rename(columns={"minutes": "actual_minutes", "points": "actual_points"})
    scored = saved.merge(actual, on=["game_id", "athlete_id"], how="left")
    scored[["played", "actual_minutes", "actual_points"]] = scored[
        ["played", "actual_minutes", "actual_points"]
    ].fillna(0)
    scored.to_csv(config.SCORED, index=False)
    log.info("scored %d live forecasts", len(scored))
    return scored


# --- retrain ----------------------------------------------------------------------------------


def retrain(panel: pd.DataFrame, today: pd.Timestamp, reason: str) -> dict | None:
    """Fit a challenger and promote it only if it holds up on a week neither model has seen."""
    done = panel[panel.played.notna()]
    cutoff = done.game_date.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train, holdout = done[done.game_date <= cutoff], done[done.game_date > cutoff]
    challenger = ForecastModel.fit(train)
    result = {c: evaluate.metrics(evaluate.attach_actuals(holdout, m.predict(holdout)))
              for c, m in [("challenger", challenger)]}  # fmt: skip
    if (config.MODEL_DIR / "model.json").exists():
        champion = ForecastModel.load(config.MODEL_DIR)
        if pd.Timestamp(champion.meta["trained_through"]) > cutoff:
            raise ValueError("The champion has already seen the holdout week")
        result["champion"] = evaluate.metrics(
            evaluate.attach_actuals(holdout, champion.predict(holdout))
        )
    promoted = should_promote(result["challenger"], result.get("champion"))
    if promoted:
        challenger.save(config.MODEL_DIR)
    entry = {
        "date": f"{today:%Y-%m-%d}",
        "reason": reason,
        "holdout": [str(holdout.game_date.min().date()), str(holdout.game_date.max().date())],
        "promoted": promoted,
        **result,
    }
    path = config.MODEL_DIR.parent / HISTORY
    write_json(path, [*read_json(path, []), entry])
    log.info("challenger %s", "promoted" if promoted else "rejected")
    return entry


def should_promote(challenger: dict, champion: dict | None) -> bool:
    if champion is None:
        return True
    ratios = [challenger[f"{t}_pinball"] / champion[f"{t}_pinball"] for t in config.TARGETS]
    healthy = all(0.72 <= challenger[f"{t}_coverage"] <= 0.88 for t in config.TARGETS)
    return healthy and sum(ratios) / len(ratios) <= 1.01


def retrain_reason(alerts: list[dict], today: pd.Timestamp, last_game: pd.Timestamp) -> str | None:
    if not (config.MODEL_DIR / "model.json").exists():
        return "first model"
    if today - last_game > pd.Timedelta(days=HOLDOUT_DAYS):
        return None  # off season
    history = read_json(config.MODEL_DIR.parent / HISTORY, [])
    if ForecastModel.load(config.MODEL_DIR).feature_names() != features.FEATURES:
        return "new features"
    age = (today - pd.Timestamp(history[-1]["date"])).days if history else 999
    if age >= RETRAIN_EVERY_DAYS:
        return "weekly"
    model_alerts = [a["kind"] for a in alerts if a["kind"] != "freshness"]
    if model_alerts and age >= RETRAIN_ON_ALERT_DAYS:
        return "alert: " + ", ".join(sorted(set(model_alerts)))
    return None


# --- site and orchestration -------------------------------------------------------------------


def build_site() -> None:
    """Write the JSON files that the static dashboard reads."""
    latest = max(config.FORECASTS.glob("*.csv"))
    rows = json.loads(pd.read_csv(latest).to_json(orient="records"))
    days = []
    if config.SCORED.exists():
        for date, r in pd.read_csv(config.SCORED).groupby("game_date"):
            days.append({"date": date} | evaluate.metrics(r))
    write_json(config.SITE_DATA / "slate.json", {"date": latest.stem, "forecasts": rows})
    live = {
        "days": days,
        "total": evaluate.metrics(pd.read_csv(config.SCORED)) if days else {},
        "monitoring": read_json(config.MONITORING, {}),
        "model": read_json(config.MODEL_DIR / "model.json", {}).get("meta", {}),
        "retraining": read_json(config.MODEL_DIR.parent / HISTORY, []),
    }
    write_json(config.SITE_DATA / "live.json", live)
    write_json(config.SITE_DATA / "backtest.json", read_json(config.BACKTEST, {}))


def backtest(seasons: list[int]) -> dict:
    box, games = data.load()
    panel = features.build_panel(box, games)
    result = evaluate.walk_forward(panel, seasons)
    summary = evaluate.report(result, panel, seasons)
    blind = panel.assign(**{f: np.nan for f in features.INJURY_FEATURES})
    summary["without_injury_news"] = evaluate.metrics(evaluate.walk_forward(blind, seasons))
    summary["decisions"] = decisions.report(result, panel, seasons)
    write_json(config.BACKTEST, summary)
    return summary


def nightly(now: pd.Timestamp | None = None) -> dict:
    now = now or utc_now()
    today = now.tz_convert(config.TIMEZONE).tz_localize(None).normalize()
    data.ingest(config.current_season(today))
    box, games = data.load()
    has_news = injuries.update(games, now)
    panel = features.build_panel(box, known_games(box, games, now))
    scored = score(box)
    status = monitor.check(
        scored,
        read_json(config.BACKTEST, {})["model"],
        monitor.feature_drift(panel),
        monitor.missing_games(box, games, now),
    )
    if not has_news and len(next_slate(games, now)):
        detail = "No injury report could be read"
        status["alerts"].append({"kind": "freshness", "detail": detail})
    status = {"checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")} | status
    write_json(config.MONITORING, status)
    for alert in status["alerts"]:
        log.warning("%s: %s", alert["kind"], alert["detail"])
    reason = retrain_reason(status["alerts"], today, box.game_date.max())
    if reason:
        retrain(panel, today, reason)
    forecast(panel, games, now)
    build_site()
    return status
