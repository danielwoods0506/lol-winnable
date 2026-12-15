import pandas as pd
from synthetic import matches, team_minutes

from winnable.features import game_states
from winnable.taking import add_takes


def takes(blue, red, minutes):
    tm = team_minutes("a", minutes, blue, red)
    tm.loc[tm.frame_index == tm.frame_index.max(), "minute"] = float("nan")  # end-of-game frame
    tables = {"fact_team_minute": tm, "fact_match": matches(["a"])}
    return add_takes(game_states(tables), tables).set_index("minute")


def test_dragons_are_split_into_dragon_soul_and_elder():
    s = takes({"dragons": [2, 3, 4, 4, 5]}, {"dragons": [0, 0, 0, 1, 1]}, range(20, 25))
    assert s.take_dragon.tolist() == [1, 0, 0, 0]
    assert s.take_soul.tolist() == [0, 1, 0, 0]
    # red's first dragon after the soul, then blue's, which is in the final frame
    assert s.take_elder.tolist() == [0, 0, -1, 1]


def test_rewards_are_the_change_until_the_next_frame():
    s = takes({"barons": [0, 1, 1], "total_gold": [1000, 3000, 3500]},
              {"total_gold": [1000, 1500, 1500]}, range(20, 23))
    assert s.take_baron.tolist() == [1, 0]
    assert s.gold_change.tolist() == [1.5, 0.5]
    assert isinstance(s, pd.DataFrame)
