import numpy as np
import pandas as pd
import pytest
from synthetic import matches, simulated_states, team_minutes

from winnable.data import REQUIRED, SchemaError, load, read_table
from winnable.evaluate import auc, calibration, cross_validate
from winnable.exchange import exchange_table
from winnable.features import champion_matrix, game_states
from winnable.logit import fit_logit


def test_soul_goes_to_first_team_with_four_and_later_dragons_are_elders():
    blue = {"dragons": [3, 4, 4, 5, 5, 5, 5]}
    red = {"dragons": [1, 1, 1, 1, 1, 2, 2]}
    tm = team_minutes("a", range(25, 32), blue, red)
    s = game_states({"fact_team_minute": tm, "fact_match": matches(["a"])}).set_index("minute")
    assert s.soul.tolist() == [0, 1, 1, 1, 1, 1, 1]
    assert s.dragons.tolist() == [2, 2, 2, 2, 2, 2, 2]  # 3 vs 1 elemental, soul kept separate
    # blue's 5th dragon (28') and red's 2nd (30') are Elders, and each buff lasts 3 minutes
    assert s.elder.tolist() == [0, 0, 0, 1, 1, 0, -1]


def test_red_side_is_the_mirror_image():
    a = {"dragons": [3, 4, 5], "barons": [0, 1, 1], "total_gold": [30000, 34000, 40000]}
    b = {"dragons": [0, 0, 0], "total_gold": [29000, 30000, 33000]}
    m = matches(["a"])
    s1 = game_states({"fact_team_minute": team_minutes("a", [24, 25, 26], a, b), "fact_match": m})
    s2 = game_states({"fact_team_minute": team_minutes("a", [24, 25, 26], b, a), "fact_match": m})
    cols = ["gold", "dragons", "soul", "elder", "baron"]
    np.testing.assert_allclose(s1[cols], -s2[cols])


def test_baron_buff_expires():
    tm = team_minutes("a", range(20, 26), {"barons": [0, 1, 1, 1, 1, 1]}, {})
    s = game_states({"fact_team_minute": tm, "fact_match": matches(["a"])})
    assert s.baron.tolist() == [0, 1, 1, 1, 0, 0]


def test_exchange_rate_recovers_the_true_value():
    table = exchange_table(simulated_states(20000, dragon_gold_k=0.7)).set_index("item")
    dragon = table.loc["dragons"]
    assert dragon.ci_low < 0.7 < dragon.ci_high
    assert dragon.gold_k == pytest.approx(0.7, abs=0.12)
    assert table.loc["2 dragons", "gold_k"] == pytest.approx(2 * dragon.gold_k)
    assert table.loc["3 grubs", "ci_low"] < 0 < table.loc["3 grubs", "ci_high"]


def test_repeated_rows_of_a_match_do_not_shrink_the_interval():
    s = simulated_states(3000, dragon_gold_k=0.7)
    two = exchange_table(s).set_index("item").loc["dragons"]
    one = exchange_table(s[s.minute == 13]).set_index("item").loc["dragons"]
    assert two.ci_high - two.ci_low == pytest.approx(one.ci_high - one.ci_low, rel=0.01)


def test_ridge_shrinks_and_leaves_intercept_alone():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(1 + X[:, 0])))).astype(int)
    free, tight = fit_logit(X, y), fit_logit(X, y, penalty=np.array([1e6, 1e6]))
    assert free.beta[1] == pytest.approx(1, abs=0.2)
    assert abs(tight.beta[1]) < 0.01
    assert tight.beta[0] == pytest.approx(np.log(y.mean() / (1 - y.mean())), abs=0.01)


def test_cross_validation_finds_nothing_in_noise():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(3000, 3)), rng.integers(0, 2, 3000)
    assert auc(y, cross_validate(X, y, np.full(3, 1e-6))) == pytest.approx(0.5, abs=0.04)


def test_calibration_keeps_every_row():
    pred = pd.DataFrame({"p": [0.0, 0.05, 0.95, 1.0], "y": [0, 0, 1, 1]})
    table = calibration(pred)
    assert table.n.sum() == 4 and table.actual.tolist() == [0, 1]


def test_champion_matrix_signs():
    p = pd.DataFrame({"match_id": ["a", "a"], "team_id": [100, 200],
                      "champion_name": ["Ahri", "Zed"]})
    c = champion_matrix({"fact_participant": p})
    assert c.loc["a", "Ahri"] == 1 and c.loc["a", "Zed"] == -1


def write_tables(root, match):
    root.mkdir(parents=True)
    match.drop(columns="server").to_parquet(root / "fact_match.parquet")
    pd.concat([team_minutes(i, [0, 1], {}, {}) for i in match.match_id]).to_parquet(
        root / "fact_team_minute.parquet")
    pd.DataFrame({"match_id": match.match_id, "team_id": 100, "champion_name": "Ahri",
                  "team_position": "MIDDLE"}
                 ).to_parquet(root / "fact_participant.parquet")


def test_load_drops_remakes_and_games_left_early(tmp_path):
    na = matches(["a", "b", "c", "stopped"], [100, 100, 100, float("nan")])
    na.loc[0, "is_remake"], na.loc[1, "surrender_before_15"] = True, True
    write_tables(tmp_path / "processed", na)
    write_tables(tmp_path / "kr" / "processed", matches(["d"]))
    tables = load(tmp_path, ["na", "kr"])
    for name in REQUIRED:
        assert set(tables[name].match_id) == {"c", "d"}


def test_missing_column_is_reported(tmp_path):
    pd.DataFrame({"match_id": ["a"]}).to_parquet(tmp_path / "fact_match.parquet")
    with pytest.raises(SchemaError, match="winning_team_id"):
        read_table(tmp_path, "fact_match")
