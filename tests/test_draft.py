import json

import numpy as np
import pandas as pd
import pytest

from winnable.draft import (
    composition,
    even_game_chance,
    fit_draft_only,
    main,
    page_data,
    parse_team,
    profile_of,
    read_profiles,
)
from winnable.draft_tests import matchup_matrix
from winnable.features import LANES, draft_matrix
from winnable.model import ANCHORS, TERMS, WinModel, centre
from winnable.power import MINUTES, curve_table, fit_power, power_curves, turns_strong


def test_draft_matrix_has_champion_and_lane_columns():
    p = pd.DataFrame({"match_id": "a", "team_id": [100, 200, 200],
                      "champion_name": ["Ahri", "Zed", "Lux"],
                      "team_position": ["MIDDLE", "MIDDLE", ""]})
    row = draft_matrix({"fact_participant": p}).loc["a"]
    assert row.to_dict() == {"Ahri": 1, "Ahri|MIDDLE": 1, "Lux": -1, "Zed": -1, "Zed|MIDDLE": -1}


def test_centring_does_not_change_five_against_five():
    rng = np.random.default_rng(0)
    names = [f"c{i}" for i in range(20)]
    rows = []
    for m in range(40):
        picks = rng.permutation(names)[:10]
        rows += [{"match_id": m, "team_id": 100 if i < 5 else 200, "champion_name": c,
                  "team_position": LANES[i % 5]} for i, c in enumerate(picks)]
    d = draft_matrix({"fact_participant": pd.DataFrame(rows)})
    w = rng.normal(1, 1, d.shape[1])
    np.testing.assert_allclose(d.to_numpy() @ w, d.to_numpy() @ centre(w, d), atol=1e-5)


def simulated_gains(n=6000, seed=0):
    """'Early' gains 0.5 sd more at minute 2 and 0.5 less at minute 32; 'Late' the reverse."""
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], n)
    champions = pd.DataFrame({"Early": sign, "Late": -sign, "Early|TOP": sign, "Late|TOP": -sign},
                             index=[f"m{i}" for i in range(n)])
    g = pd.DataFrame({"match_id": np.repeat(champions.index, len(MINUTES)),
                      "minute": np.tile(MINUTES, n), "server": "na", "sd_k": 2.0})
    power = -np.repeat(sign, len(MINUTES)) * (g.minute - 17) / 15  # Early minus Late = 2 x 0.5
    return g.assign(extra=power + rng.normal(0, 1, len(g))), champions


def test_power_curve_finds_early_and_late_champions():
    g, champions = simulated_gains()
    curves = power_curves(g, champions)
    early = curves["Early"] + curves["Early|TOP"]
    late = curves["Late"] + curves["Late|TOP"]
    assert early[2] == pytest.approx(1.0, abs=0.1)  # half of the 2-sided gap, times sd_k
    assert early[32] == pytest.approx(-1.0, abs=0.1)
    table = curve_table(curves, champions).set_index("champion")
    assert table.loc["Late", "strong_from"] == pytest.approx(17, abs=1)
    assert np.isnan(table.loc["Early", "strong_from"])
    np.testing.assert_allclose(late, -early, atol=1e-6)


def test_flat_power_has_no_shape():
    g, champions = simulated_gains(500)
    assert not fit_power(g, champions, flat=True)[1:].any()


def test_turns_strong():
    def k(*v):
        return pd.Series(v, index=[0, 10, 20], dtype=float)

    assert turns_strong(k(-1, -1, 1)) == 15
    assert turns_strong(k(-2, 1, 1)) == pytest.approx(6.7)
    assert np.isnan(turns_strong(k(1, -1, 1)))  # strong at the start already
    assert np.isnan(turns_strong(k(-1, 1, -1)))  # doesn't last


def test_composition_uses_the_lane_profile_and_weights_by_damage():
    index = pd.MultiIndex.from_tuples([("A", ""), ("A", "TOP"), ("B", "")])
    prof = pd.DataFrame({"ap_share": [0.0, 1.0, 0.5], "damage": [100, 300, 100],
                         "durability": [1, 2, 3], "cc": [0, 0, 1], "healing": [0, 0, 0]},
                        index=index)
    assert profile_of(prof, "A", "JUNGLE").ap_share == 0
    assert profile_of(prof, "C", "TOP") is None
    c = composition(prof, [("A", "TOP"), ("B", "MIDDLE"), ("C", "BOTTOM")])
    assert c["ap_share"] == pytest.approx(350 / 400) and c["durability"] == 5


def test_profiles_file_is_sane():
    p = read_profiles()
    assert p.ap_share.between(0, 1).all() and p.index.is_unique
    assert p.loc[("Syndra", ""), "ap_share"] > 0.9 and p.loc[("Draven", ""), "ap_share"] < 0.1


def test_matchups_are_signed_by_alphabet_not_by_side():
    p = pd.DataFrame({"match_id": ["a", "a", "b", "b", "c", "c"], "team_id": [100, 200] * 3,
                      "champion_name": ["Ahri", "Zed", "Zed", "Ahri", "Lux", "Lux"],
                      "team_position": "MIDDLE"})
    m = matchup_matrix({"fact_participant": p}, pd.Index(["a", "b", "c"])).toarray()
    assert m.tolist() == [[1], [-1], [0]]  # the same pair on swapped sides; a mirror is nothing


@pytest.fixture
def page():
    names = ["Ahri", "Zed"]
    rng = np.random.default_rng(0)
    blue_ahri = rng.random(400) < 0.5
    rows = [{"match_id": i, "team_id": team, "champion_name": names[int(b == (team == 200))],
             "team_position": "MIDDLE"} for i, b in enumerate(blue_ahri) for team in (100, 200)]
    d = draft_matrix({"fact_participant": pd.DataFrame(rows)})
    wins = pd.Series(np.where(rng.random(400) < 0.8, blue_ahri, ~blue_ahri).astype(int), d.index)
    alone = fit_draft_only(wins, d)
    columns = ["intercept", "gold", "xp", *TERMS, *d.columns]
    weights = np.zeros((len(ANCHORS), len(columns)))
    weights[:, 1] = 0.3
    weights[:, columns.index("Ahri")] = 0.5
    weights[:, columns.index("Zed|MIDDLE")] = -0.25
    model = WinModel(list(ANCHORS), columns, weights, np.ones(len(ANCHORS)))
    power = pd.DataFrame(0.1, index=list(MINUTES), columns=d.columns)
    teams = pd.DataFrame({"ap_share": [.1, .5], "won": [0, 1], "damage": 1.0, "durability": 1.0,
                          "cc": 1.0, "healing": 1.0})
    return page_data(model, alone, d, power, teams, read_profiles())


def test_page_data_scores_a_draft_from_champion_and_lane(page):
    p = even_game_chance(page, {"MIDDLE": "Ahri"}, {"MIDDLE": "Zed"})
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-0.75)), atol=1e-4)
    assert page["champions"]["Ahri"]["alone"] > 0 > page["champions"]["Zed"]["alone"]


def test_team_names_are_forgiving(page):
    champions = dict.fromkeys(["Kaisa", "MonkeyKing", "Ahri", "LeeSin", "Nami"])
    team = parse_team("wukong, Lee Sin, ahri, Kai'Sa, NAMI", champions)
    assert list(team.values()) == ["MonkeyKing", "LeeSin", "Ahri", "Kaisa", "Nami"]
    with pytest.raises(ValueError, match="not 2"):
        parse_team("Ahri,Nami", champions)
    with pytest.raises(ValueError, match="Teeemo"):
        parse_team("Teeemo,Lee Sin,Ahri,Kaisa,Nami", champions)


def test_command_writes_the_page(page, tmp_path):
    data, out = tmp_path / "d.json", tmp_path / "d.html"
    data.write_text(json.dumps(page))
    main(["--data", str(data), "--lang", "ko", "--out", str(out)])
    html = out.read_text(encoding="utf-8")
    assert "__DATA__" not in html and '"lang":"ko"' in html
