"""Download, clean and validate the raw box scores and schedules."""

import logging
import shutil
import urllib.request

import pandas as pd

from . import config

log = logging.getLogger(__name__)

BOX_COLUMNS = [
    "game_id", "season", "season_type", "game_date", "athlete_id", "athlete_display_name",
    "athlete_position_abbreviation", "team_id", "team_abbreviation", "opponent_team_id",
    "minutes", "points", "field_goals_attempted", "three_point_field_goals_attempted",
    "free_throws_attempted", "offensive_rebounds", "turnovers", "starter", "did_not_play", "reason",
]  # fmt: skip
GAME_COLUMNS = [
    "game_id", "season", "season_type", "game_date", "game_date_time", "status_type_completed",
    "status_type_name", "home_id", "away_id", "home_abbreviation", "away_abbreviation",
    "home_display_name", "away_display_name",
]  # fmt: skip


def _download(url: str, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(path)


def ingest(season: int) -> None:
    """Fetch every season once, and always refresh the current one."""
    for year in range(config.FIRST_SEASON, season + 1):
        for release, name in [
            ("espn_nba_player_boxscores", "player_box"),
            ("espn_nba_schedules", "nba_schedule"),
        ]:
            path = config.RAW / f"{name}_{year}.parquet"
            if path.exists() and year < season:
                continue
            log.info("downloading %s", path.name)
            _download(f"{config.SOURCE}/{release}/{path.name}", path)


def _read(name: str, columns: list[str]) -> pd.DataFrame:
    files = sorted(config.RAW.glob(f"{name}_*.parquet"))
    if not files:
        raise FileNotFoundError("No raw data. Run `nbaforecast ingest` first.")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def clean_games(games: pd.DataFrame) -> pd.DataFrame:
    """Regular season and later games between the 30 NBA teams (drops All-Star games)."""
    games = games[games.home_id.between(1, 30) & games.away_id.between(1, 30)]
    games = games[games.season_type.isin([2, 3, 5])]
    dropped = ["STATUS_POSTPONED", "STATUS_CANCELED"]
    games = games[~games.status_type_name.isin(dropped)].copy()
    games["game_date"] = pd.to_datetime(games["game_date"]).astype("datetime64[ns]")
    games["playoffs"] = (games.season_type == 3).astype(int)
    return games.sort_values(["game_date", "game_id"]).drop_duplicates("game_id", keep="last")


def clean_box(box: pd.DataFrame) -> pd.DataFrame:
    box = box[box.team_id.between(1, 30) & box.opponent_team_id.between(1, 30)]
    box = box[box.season_type.isin([2, 3, 5]) & box.athlete_id.notna()].copy()
    box["game_date"] = pd.to_datetime(box["game_date"]).astype("datetime64[ns]")
    stats = [
        "minutes", "points", "field_goals_attempted", "three_point_field_goals_attempted",
        "free_throws_attempted", "offensive_rebounds", "turnovers",
    ]  # fmt: skip
    box[stats] = box[stats].astype(float).fillna(0.0)
    box["played"] = (box.minutes > 0).astype(int)
    box["starter"] = (box.starter.fillna(False).astype(bool) & (box.played == 1)).astype(int)
    box["athlete_id"] = box.athlete_id.astype("int64")
    reason = box.reason.fillna("").str.upper()
    # The feed fills "COACH'S DECISION" for almost everyone, so anything else is an injury note.
    injury = (box.played == 0) & ~reason.isin(["", "COACH'S DECISION", "DNP-COACH'S DECISION"])
    box["injury_dnp"] = injury.astype(int)
    box["position"] = box.athlete_position_abbreviation.fillna("").str[-1:]
    return box.sort_values(["game_date", "game_id", "athlete_id"]).reset_index(drop=True)


def validate(box: pd.DataFrame, games: pd.DataFrame) -> None:
    """Stop the run on data that would silently poison the features."""
    problems = []
    if box.duplicated(["game_id", "athlete_id"]).any():
        problems.append("duplicate player rows in a game")
    if not box.minutes.between(0, 70).all():
        problems.append("minutes outside 0-70")
    if not box.points.between(0, 110).all():
        problems.append("points outside 0-110")
    starters = box[box.played == 1].groupby(["game_id", "team_id"]).starter.sum()
    if len(starters) and (starters == 5).mean() < 0.95:
        problems.append("over 5% of teams do not have five starters")
    if not set(box.game_id).issubset(games.game_id):
        missing = box[~box.game_id.isin(games.game_id)].game_id.nunique()
        if missing > 0.02 * box.game_id.nunique():
            problems.append(f"{missing} box score games missing from the schedule")
    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = clean_games(_read("nba_schedule", GAME_COLUMNS))
    box = clean_box(_read("player_box", BOX_COLUMNS))
    validate(box, games)
    return box[box.game_id.isin(games.game_id)].reset_index(drop=True), games
