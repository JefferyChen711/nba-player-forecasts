"""HTTP API over the saved forecasts and the current model."""

import re
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from . import config, pipeline
from .features import FEATURES
from .model import ForecastModel

app = FastAPI(title="NBA player forecasts", version="0.1.0")


@lru_cache(maxsize=1)
def model() -> ForecastModel:
    return ForecastModel.load(config.MODEL_DIR)


def forecast_dates() -> list[str]:
    return sorted(f.stem for f in config.FORECASTS.glob("*.csv"))


def read_forecasts(date: str | None) -> pd.DataFrame:
    dates = forecast_dates()
    date = date or (dates[-1] if dates else None)
    if date not in dates:
        raise HTTPException(404, "No forecasts for that date")
    return pd.read_csv(config.FORECASTS / f"{date}.csv")


@app.get("/health")
def health() -> dict:
    dates = forecast_dates()
    return {"status": "ok", "model": model().meta, "latest_forecast": dates[-1] if dates else None}


@app.get("/forecasts")
def forecasts(
    date: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    team: str | None = None,
    player: str | None = None,
) -> list[dict]:
    rows = read_forecasts(date)
    if team:
        rows = rows[rows.team == team.upper()]
    if player:
        rows = rows[rows.player.str.contains(re.escape(player), case=False)]
    return rows.to_dict("records")


@app.get("/metrics")
def metrics() -> dict:
    return {
        "monitoring": pipeline.read_json(config.MONITORING, {}),
        "backtest": pipeline.read_json(config.BACKTEST, {}).get("model", {}),
    }


class WhatIf(BaseModel):
    athlete_id: int
    changes: dict[str, float]


@app.post("/what-if")
def what_if(request: WhatIf) -> dict:
    """Rerun the model for a player on the next slate with some features changed."""
    unknown = sorted(set(request.changes) - set(FEATURES))
    if unknown:
        raise HTTPException(422, f"Unknown features: {', '.join(unknown)}")
    slate = pd.read_csv(config.SLATE_FEATURES)
    row = slate[slate.athlete_id == request.athlete_id]
    if row.empty:
        raise HTTPException(404, "That player is not on the next slate")
    row = row.astype({f: float for f in FEATURES})
    changed = row.assign(**request.changes)
    both = model().predict(pd.concat([row, changed], ignore_index=True)).round(3)
    before, after = both.drop(columns="minute_group").to_dict("records")
    return {"player": row.athlete_display_name.iloc[0], "forecast": before, "what_if": after}
