import numpy as np
import pandas as pd
import pytest

from nbaforecast import config, data, features, injuries

TEAMS = {1: "AAA", 2: "BBB", 3: "CCC", 4: "DDD"}


def make_league(days=60, future_days=4, seed=0):
    """A small invented league: four teams, ten players each, a game every other day."""
    rng = np.random.default_rng(seed)
    box, games = [], []
    start = pd.Timestamp("2026-10-20")
    pairings = [[(1, 2), (3, 4)], [(1, 3), (2, 4)], [(4, 1), (3, 2)]]
    game_id = 100
    for d in range(days + future_days):
        date = start + pd.Timedelta(days=2 * d)
        for home, away in pairings[d % 3]:
            game_id += 1
            done = d < days
            games.append(
                {
                    "game_id": game_id,
                    "season": 2027,
                    "season_type": 2,
                    "game_date": date.date(),
                    "game_date_time": (date + pd.Timedelta(hours=19)).tz_localize(config.TIMEZONE),
                    "status_type_completed": done,
                    "status_type_name": "STATUS_FINAL" if done else "STATUS_SCHEDULED",
                    "home_id": home,
                    "away_id": away,
                    "home_abbreviation": TEAMS[home],
                    "away_abbreviation": TEAMS[away],
                    "home_display_name": f"Team {TEAMS[home]}",
                    "away_display_name": f"Team {TEAMS[away]}",
                }  # fmt: skip
            )
            if not done:
                continue
            for team, opp in [(home, away), (away, home)]:
                for i in range(10):
                    out = i >= 5 and rng.random() < 0.2
                    minutes = np.nan if out else float(np.clip(rng.normal(34 - 2.5 * i, 4), 1, 48))
                    points = np.nan if out else float(rng.poisson(minutes * 0.5))
                    box.append(
                        {
                            "game_id": game_id,
                            "season": 2027,
                            "season_type": 2,
                            "game_date": date.date(),
                            "athlete_id": team * 100 + i,
                            "athlete_display_name": f"Player {'ABCD'[team - 1]}{'abcdefghij'[i]}",
                            "athlete_position_abbreviation": "GFC"[i % 3],
                            "team_id": team,
                            "team_abbreviation": TEAMS[team],
                            "opponent_team_id": opp,
                            "minutes": minutes,
                            "points": points,
                            "field_goals_attempted": points,
                            "three_point_field_goals_attempted": 1.0,
                            "free_throws_attempted": 2.0,
                            "offensive_rebounds": 1.0,
                            "turnovers": 1.0,
                            "starter": i < 5,
                            "did_not_play": out,
                            "reason": "LEFT KNEE" if out else "COACH'S DECISION",
                        }  # fmt: skip
                    )
    return data.clean_box(pd.DataFrame(box)), data.clean_games(pd.DataFrame(games))


@pytest.fixture(scope="session")
def league():
    return make_league()


def make_news(box, games):
    """Every team files at 13:30. The report lists each absent player as Out."""
    rows = []
    for g in games[games.status_type_completed].itertuples():
        when = g.game_date + pd.Timedelta(hours=13, minutes=30)
        for team, name in [(g.home_id, g.home_display_name), (g.away_id, g.away_display_name)]:
            rows.append([g.game_date, name, injuries.SUBMITTED, None, None, when])
            absent = box[(box.game_id == g.game_id) & (box.team_id == team) & (box.played == 0)]
            rows += [[g.game_date, name, p, "Out", "other", when]
                     for p in absent.athlete_display_name]  # fmt: skip
    return pd.DataFrame(rows, columns=injuries.COLUMNS)


@pytest.fixture(scope="session")
def news(league):
    return make_news(*league)


@pytest.fixture(scope="session")
def panel(league, news):
    return features.build_panel(*league, news)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point every output path at a temporary folder."""
    for name in ["RAW", "FORECASTS", "SCORED", "INJURIES", "MONITORING", "BACKTEST",
                 "SLATE_FEATURES",
                 "MODEL_DIR", "SITE_DATA"]:  # fmt: skip
        path = getattr(config, name)
        monkeypatch.setattr(config, name, tmp_path / path.relative_to(config.ROOT))
    return tmp_path
