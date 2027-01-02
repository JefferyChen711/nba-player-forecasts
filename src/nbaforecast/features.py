"""Point-in-time features.

Every box score row produces a *state*: what was known about that player right after that game.
A forecast row joins a team's game to the latest earlier state of each of its players. Training
and nightly serving both go through `build_panel`, so there is one definition of every feature
and no way for a game's own result to reach its features.
"""

import numpy as np
import pandas as pd

from . import injuries
from .config import CANDIDATE_DAYS, CANDIDATE_GAMES

PLAYER_FEATURES = [
    "min_ewm3", "min_ewm10", "min_last", "min_mean5", "min_std10", "min_season",
    "pts_ewm3", "pts_ewm10", "pts_last", "pts_mean5", "pts_std10", "pts_season",
    "ppm_ewm20", "fga_ewm10", "fg3a_ewm10", "fta_ewm10",
    "start_ewm3", "start_last", "games_season", "games_career",
    "listed_play_rate10", "last_injury_dnp",
]  # fmt: skip
GAME_FEATURES = [
    "days_since_played", "team_games_missed", "team_rest", "opp_rest", "team_games_7d", "home",
    "playoffs", "team_game_no", "team_pts_ewm", "team_pace_ewm", "opp_allowed_ewm", "opp_pace_ewm",
    "teammate_min_out", "min_share", "pos_code",
]  # fmt: skip
INJURY_FEATURES = [
    "inj_status", "inj_g_league", "inj_team_out", "inj_new_min_out", "inj_new_pts_out",
    "inj_min_questionable",
]  # fmt: skip
FEATURES = PLAYER_FEATURES + GAME_FEATURES + INJURY_FEATURES


def _ewm(df: pd.DataFrame, key: str, col: str, halflife: float) -> pd.Series:
    out = df.groupby(key, sort=False)[col].ewm(halflife=halflife).mean()
    return out.droplevel(0).reindex(df.index)


def _rolling(df: pd.DataFrame, key: str, col: str, window: int, how: str) -> pd.Series:
    roll = df.groupby(key, sort=False)[col].rolling(window, min_periods=1)
    return getattr(roll, how)().droplevel(0).reindex(df.index)


def player_states(box: pd.DataFrame) -> pd.DataFrame:
    """One row per listed player-game, holding what is known once that game is over."""
    box = box.sort_values(["game_date", "game_id", "athlete_id"]).reset_index(drop=True)
    p = box[box.played == 1].copy()
    key = "athlete_id"
    for short, col in [("min", "minutes"), ("pts", "points")]:
        p[f"{short}_ewm3"] = _ewm(p, key, col, 3)
        p[f"{short}_ewm10"] = _ewm(p, key, col, 10)
        p[f"{short}_last"] = p[col]
        p[f"{short}_mean5"] = _rolling(p, key, col, 5, "mean")
        p[f"{short}_mean10"] = _rolling(p, key, col, 10, "mean")
        p[f"{short}_std10"] = _rolling(p, key, col, 10, "std")
        by_season = p.groupby([key, "season"], sort=False)[col]
        p[f"{short}_season"] = by_season.cumsum() / (by_season.cumcount() + 1)
    p["ppm_ewm20"] = _ewm(p, key, "points", 20) / _ewm(p, key, "minutes", 20)
    p["fga_ewm10"] = _ewm(p, key, "field_goals_attempted", 10)
    p["fg3a_ewm10"] = _ewm(p, key, "three_point_field_goals_attempted", 10)
    p["fta_ewm10"] = _ewm(p, key, "free_throws_attempted", 10)
    p["start_ewm3"] = _ewm(p, key, "starter", 3)
    p["start_last"] = p["starter"]
    p["games_season"] = p.groupby([key, "season"], sort=False).cumcount() + 1
    p["games_career"] = p.groupby(key, sort=False).cumcount() + 1
    p["last_played"] = p["game_date"]
    p["last_played_season"] = p["season"]

    carried = [c for c in p.columns if c not in box.columns]
    states = box.join(p[carried])
    states[carried] = states.groupby(key, sort=False)[carried].ffill()
    states["listed_play_rate10"] = _rolling(states, key, "played", 10, "mean")
    states["last_injury_dnp"] = states["injury_dnp"]
    states["next_listed"] = states.groupby(key, sort=False)["game_date"].shift(-1)
    return states[states.last_played.notna()]


def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, one from each side, numbered in order for each team."""
    base = ["game_id", "season", "game_date", "playoffs"]
    home = games[[*base, "home_id", "away_id"]].set_axis([*base, "team_id", "opp_id"], axis=1)
    away = games[[*base, "away_id", "home_id"]].set_axis([*base, "team_id", "opp_id"], axis=1)
    tg = pd.concat([home.assign(home=1), away.assign(home=0)], ignore_index=True)
    tg = tg.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
    by_team = tg.groupby("team_id", sort=False)
    tg["seq"] = by_team.cumcount()
    tg["team_rest"] = (tg.game_date - by_team.game_date.shift()).dt.days.clip(upper=10)
    tg["team_game_no"] = tg.groupby(["team_id", "season"], sort=False).cumcount() + 1
    recent = sum(
        ((tg.game_date - by_team.game_date.shift(i)).dt.days <= 7).astype(int) for i in range(1, 5)
    )
    return tg.assign(team_games_7d=recent)


def team_states(box: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Rolling team scoring, points allowed and pace, as known before each game."""
    possessions = (
        box.field_goals_attempted
        + 0.44 * box.free_throws_attempted
        - box.offensive_rebounds
        + box.turnovers
    )
    totals = (
        box.assign(poss=possessions)
        .groupby(["game_id", "team_id"], as_index=False)[["points", "poss"]]
        .sum()
    )
    t = tg.merge(totals, on=["game_id", "team_id"], how="left").merge(
        totals.rename(columns={"team_id": "opp_id", "points": "allowed", "poss": "opp_poss"}),
        on=["game_id", "opp_id"],
        how="left",
    )
    t["pace"] = (t.poss + t.opp_poss) / 2
    for col, src in [
        ("team_pts_ewm", "points"), ("team_allowed_ewm", "allowed"), ("team_pace_ewm", "pace")
    ]:  # fmt: skip
        # shift() keeps a game out of its own features. Unplayed games are NaN and are ignored.
        t[col] = t.groupby("team_id", sort=False)[src].transform(
            lambda s: s.ewm(halflife=8, ignore_na=True).mean().shift()
        )
    return t.drop(columns=["points", "poss", "allowed", "opp_poss", "pace"])


def add_injury_news(panel: pd.DataFrame, games: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    """Status of each player and of his teammates, from the last report before tip-off.

    Everything stays NaN when a team had not filed, so "unknown" never looks like "healthy".
    """
    names = pd.concat(
        [
            games[[f"{side}_id", f"{side}_display_name"]].set_axis(["id", "name"], axis=1)
            for side in ("home", "away")
        ]
    ).drop_duplicates("id", keep="last")
    team = panel.team_id.map(names.set_index("id").name.map(injuries.team_key))
    key = panel.game_date.dt.strftime("%Y-%m-%d ") + team
    n = news.assign(
        key=pd.to_datetime(news.game_date).dt.strftime("%Y-%m-%d ")
        + news.team.map(injuries.team_key).astype(str)
    )
    filed = key.isin(n.key[n.player == injuries.SUBMITTED])
    listed = n[n.status.notna()].copy()
    listed["who"] = listed.key + " " + listed.player.map(injuries.name_key).astype(str)
    listed = listed.drop_duplicates("who", keep="last").set_index("who")
    unique = panel.athlete_display_name.drop_duplicates()
    short = dict(zip(unique, unique.map(injuries.name_key), strict=True))
    who = key + " " + panel.athlete_display_name.map(short)

    code = who.map(listed.status.map(injuries.STATUS_CODE).astype(float))
    panel["inj_status"] = code.fillna(injuries.NOT_LISTED).where(filed)
    panel["inj_g_league"] = (who.map(listed.category) == "g_league").astype(float).where(filed)

    out = panel.inj_status <= injuries.STATUS_CODE["Doubtful"]
    new = out & (panel.team_games_missed == 0)  # played last time, so form does not show it yet
    maybe = panel.inj_status == injuries.STATUS_CODE["Questionable"]
    side = [panel.game_id, panel.team_id]
    for name, minutes in [
        ("inj_team_out", panel.min_ewm10.where(out, 0.0)),
        ("inj_new_min_out", panel.min_ewm10.where(new, 0.0)),
        ("inj_new_pts_out", panel.pts_ewm10.where(new, 0.0)),
        ("inj_min_questionable", panel.min_ewm10.where(maybe, 0.0)),
    ]:
        panel[name] = (minutes.groupby(side).transform("sum") - minutes).where(filed)
    return panel


def build_panel(
    box: pd.DataFrame, games: pd.DataFrame, news: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per (game, candidate player), for finished and scheduled games alike.

    A candidate is anyone last listed by the team in the past two weeks who has already played
    this season. `played`, `minutes` and `points` are labels, and are NaN for unplayed games.
    """
    states = player_states(box)
    t = team_states(box, team_games(games))
    seq = t[["game_id", "team_id", "seq"]]
    states = states.merge(seq, on=["game_id", "team_id"])

    state_cols = [
        "athlete_id", "athlete_display_name", "position", "team_id", "seq", "game_date",
        "next_listed", "last_played", "last_played_season", "min_mean10", "pts_mean10",
        *PLAYER_FEATURES,
    ]  # fmt: skip
    s = states[state_cols].rename(columns={"seq": "state_seq", "game_date": "state_date"})
    parts = []
    for ahead in range(1, CANDIDATE_GAMES + 1):
        x = s.assign(seq=s.state_seq + ahead).merge(t, on=["team_id", "seq"])
        fresh = (x.game_date - x.state_date).dt.days <= CANDIDATE_DAYS
        latest = x.next_listed.isna() | (x.game_date <= x.next_listed)
        parts.append(x[fresh & latest & (x.last_played_season == x.season)])
    panel = pd.concat(parts, ignore_index=True)

    opp = t[["game_id", "team_id", "team_allowed_ewm", "team_pace_ewm", "team_rest"]].set_axis(
        ["game_id", "opp_id", "opp_allowed_ewm", "opp_pace_ewm", "opp_rest"], axis=1
    )
    panel = panel.merge(opp, on=["game_id", "opp_id"], how="left")
    # A traded player can briefly be a candidate twice in one game. Keep the fresher state.
    panel = panel.sort_values("state_date").drop_duplicates(["game_id", "athlete_id"], keep="last")

    panel["days_since_played"] = (panel.game_date - panel.last_played).dt.days
    played_seq = states[states.played == 1][["athlete_id", "team_id", "game_date", "seq"]]
    played_seq = played_seq.set_axis(["athlete_id", "team_id", "last_played", "played_seq"], axis=1)
    panel = panel.merge(played_seq, on=["athlete_id", "team_id", "last_played"], how="left")
    panel["team_games_missed"] = panel.seq - panel.played_seq - 1  # NaN right after a trade

    side = [panel.game_id, panel.team_id]
    out = panel.min_ewm10.where(panel.team_games_missed > 0, 0.0)
    panel["teammate_min_out"] = out.groupby(side).transform("sum") - out
    active = panel.min_ewm10.where(panel.team_games_missed.fillna(0) == 0, 0.0)
    total = active.groupby(side).transform("sum")
    panel["min_share"] = panel.min_ewm10 / total.where(total > 0)
    panel["pos_code"] = panel.position.map({"G": 0, "F": 1, "C": 2}).astype(float)

    panel = add_injury_news(panel, games, injuries.load() if news is None else news)

    labels = box[["game_id", "athlete_id", "played", "minutes", "points"]]
    panel = panel.merge(labels, on=["game_id", "athlete_id"], how="left")
    finished = panel.game_id.isin(box.game_id)
    panel.loc[finished, "played"] = panel.loc[finished, "played"].fillna(0)
    panel[FEATURES] = panel[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    keep = [
        "game_id", "season", "game_date", "athlete_id", "athlete_display_name", "team_id",
        "opp_id", "min_mean10", "pts_mean10", "played", "minutes", "points", *FEATURES,
    ]  # fmt: skip
    return panel[keep].sort_values(["game_date", "game_id", "athlete_id"]).reset_index(drop=True)
