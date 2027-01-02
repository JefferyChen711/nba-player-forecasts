import pandas as pd
import pytest

from nbaforecast import data, features, injuries


def test_features_do_not_see_the_future(league, news, panel):
    """Delete every later result. The features for that date must not move."""
    box, games = league
    for date in sorted(box.game_date.unique())[10::15]:
        blind = features.build_panel(box[box.game_date < date], games, news)
        key = ["game_id", "athlete_id"]
        a = panel[panel.game_date == date].set_index(key)[features.FEATURES].sort_index()
        b = blind[blind.game_date == date].set_index(key)[features.FEATURES].sort_index()
        assert len(a) > 0
        pd.testing.assert_frame_equal(a, b)


def test_one_row_per_player_and_game(panel):
    assert not panel.duplicated(["game_id", "athlete_id"]).any()


def test_labels(league, panel):
    box, _ = league
    finished = panel.game_id.isin(box.game_id)
    assert panel.loc[finished, "played"].isin([0, 1]).all()
    assert panel.loc[~finished, "played"].isna().all()


def test_traded_player_moves_to_his_new_team(league):
    box, games = league
    box = box.copy()
    days = sorted(box.game_date.unique())
    # Player 100 leaves team 1. From day 20 he appears in the games of team 2.
    box = box[~((box.athlete_id == 100) & (box.game_date >= days[20]))]
    new_rows = box[(box.athlete_id == 200) & (box.game_date >= days[20])].assign(athlete_id=100)
    panel = features.build_panel(
        pd.concat([box, new_rows]), games, pd.DataFrame(columns=injuries.COLUMNS)
    )
    later = panel[(panel.athlete_id == 100) & (panel.game_date > days[20])]
    assert set(later.team_id) == {2}


def test_validation_rejects_bad_data(league):
    box, games = league
    with pytest.raises(ValueError, match="duplicate"):
        data.validate(pd.concat([box, box.head(1)]), games)
    with pytest.raises(ValueError, match="minutes"):
        data.validate(box.assign(minutes=99.0), games)
