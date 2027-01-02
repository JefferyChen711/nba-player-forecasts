import numpy as np
import pandas as pd

from nbaforecast import features, injuries

REPORT = """
                     Injury Report: 12/25/26 05:30 PM
Game Date   Game Time   Matchup  Team                   Player Name      Current Status  Reason

12/25/2026  05:00 (ET)  PHI@LAL  Philadelphia 76ers     Embiid, Joel     Out           Left Ankle
                                                                                       Sprain
                                 Los Angeles Lakers     Doncic, Luka     Questionable  Right Quad
                                                        Duke Jr., David  Out           G League - Two-Way
            08:00 (ET)  OKC@MIN  Oklahoma City Thunder                          NOT YET SUBMITTED
12/26/2026  07:00 (ET)  DET@CHI  Chicago Bulls          O'Neal, Nikola   Available
"""  # noqa: E501


def test_parse():
    r = injuries.parse(REPORT, pd.Timestamp("2026-12-25 17:30"))
    players = r[r.status.notna()].set_index("player")
    assert players.status.to_dict() == {
        "Embiid, Joel": "Out",
        "Doncic, Luka": "Questionable",
        "Duke Jr., David": "Out",
        "O'Neal, Nikola": "Available",
    }
    assert players.team["Duke Jr., David"] == "Los Angeles Lakers"
    assert players.category["Duke Jr., David"] == "g_league"
    assert players.game_date["O'Neal, Nikola"] == pd.Timestamp("2026-12-26")
    unfiled = r[r.player == injuries.NOT_SUBMITTED]
    assert list(unfiled.team) == ["Oklahoma City Thunder"]


def test_names_match_the_box_score():
    assert injuries.name_key("Doncic, Luka") == injuries.name_key("Luka Dončić")
    assert injuries.name_key("Shannon Jr, Terrence") == injuries.name_key("Terrence Shannon Jr.")
    assert injuries.name_key("Gilgeous-Alexander, Shai") == "shaigilgeousalexander"


def test_reports_after_tipoff_are_ignored(league, news):
    _, games = league
    late = news.assign(
        status="Out", report_time=news.game_date + pd.Timedelta(hours=18, minutes=30)
    )
    kept = injuries.latest_before_tip(pd.concat([news, late]), games)
    assert len(kept) == len(news)
    assert (kept.report_time.dt.hour == 13).all()


def test_status_and_teammate_minutes(league, news, panel):
    out = panel[panel.played.notna() & (panel.inj_status == 0)]
    assert len(out) and (out.played == 0).all()
    game = panel[(panel.game_id == out.game_id.iloc[-1]) & (panel.team_id == out.team_id.iloc[-1])]
    missing = game.min_ewm10.where(game.inj_status == 0, 0)
    np.testing.assert_allclose(game.inj_team_out, missing.sum() - missing)


def test_team_that_has_not_filed_is_unknown_not_healthy(league, news):
    box, games = league
    panel = features.build_panel(box, games, news[news.team != "Team AAA"])
    assert panel[panel.team_id == 1][features.INJURY_FEATURES].isna().all().all()
    done = panel[(panel.team_id == 2) & panel.played.notna()]
    assert done.inj_status.notna().all()
