import json

import numpy as np
import pandas as pd
import pytest
from synthetic import matches, simulated_states, team_minutes

from winnable.logit import sigmoid
from winnable.model import ANCHORS, TERMS, WinModel, fit_model
from winnable.report import events, game_data, render, tables_from_raw, turning_points

CHAMPIONS = ["Ahri", "Zed"]


@pytest.fixture
def model():
    names = ["intercept", "gold", "xp", *TERMS, *CHAMPIONS]
    weights = np.tile([0.1, 0.4, 0.2, 0.3, 0.2, 0.8, 0.1, 0.2, -0.2], (len(ANCHORS), 1))
    weights[:, 1] = np.linspace(0.6, 0.2, len(ANCHORS))
    return WinModel(list(ANCHORS), names, weights, np.full(len(ANCHORS), 0.9))


@pytest.fixture
def tables():
    n = 30
    blue = {"total_gold": [600 * i for i in range(n)], "total_xp": [500 * i for i in range(n)],
            "dragons": [i // 7 for i in range(n)], "kills": [i // 2 for i in range(n)]}
    red = {"total_gold": [550 * i for i in range(n)], "total_xp": [520 * i for i in range(n)]}
    players = pd.DataFrame({"match_id": "a", "team_id": [100, 200], "champion_name": CHAMPIONS,
                            "server": "na"})
    return {"fact_match": matches(["a"]), "fact_participant": players,
            "fact_team_minute": team_minutes("a", range(n), blue, red)}


def test_ledger_lines_add_up_to_the_win_chance(model, tables):
    g = game_data("a", tables, model)
    total = np.sum(list(g["items"].values()), axis=0)
    np.testing.assert_allclose(total, g["lead_k"], atol=0.006)
    gold_weight = [model.at(m)[0]["gold"] for m in g["minutes"]]
    np.testing.assert_allclose(sigmoid(np.array(gold_weight) * g["lead_k"]), g["blue_win"],
                               atol=0.001)


def test_ledger_agrees_with_bulk_prediction(model, tables):
    from winnable.features import champion_matrix, game_states

    states = game_states(tables)
    p = model.predict(states, champion_matrix(tables))
    ledger = model.ledger(states, champion_matrix(tables).iloc[0])
    np.testing.assert_allclose(ledger.blue_win, p)


def test_model_survives_saving(model, tmp_path):
    model.save(tmp_path / "m.json")
    again = WinModel.read(tmp_path / "m.json")
    pd.testing.assert_series_equal(again.at(12.5)[0], model.at(12.5)[0], rtol=1e-3)


def test_fitted_model_finds_a_strong_champion():
    s = simulated_states(8000, dragon_gold_k=0.7)
    rng = np.random.default_rng(3)
    blue_has = rng.integers(0, 2, 8000) * 2.0 - 1
    champions = pd.DataFrame({"Ahri": blue_has, "Zed": -blue_has},
                             index=[f"m{i}" for i in range(8000)])
    s["blue_win"] = np.where(rng.random(len(s)) < .3, s.match_id.map(champions.Ahri) > 0,
                             s.blue_win).astype(int)
    parts = [s[s.minute == 13].assign(minute=m) for a in ANCHORS for m in (a - 1, a, a + 1)]
    w, _ = fit_model(pd.concat(parts), champions, terms=("dragons",)).at(14)
    assert w["Ahri"] > 0.1 and w["Zed"] == pytest.approx(-w["Ahri"])


def test_events_name_the_soul_and_elder(tables):
    red = {"dragons": [0] * 25 + [1] * 5}
    tm = team_minutes("a", range(30), {"dragons": [min(i // 6, 4) for i in range(30)]}, red)
    found = [(e["minute"], e["team"], e["what"]) for e in events(tm)]
    assert found == [(6, 100, "dragon"), (12, 100, "dragon"), (18, 100, "dragon"),
                     (24, 100, "soul"), (25, 200, "elder")]


def test_turning_points_merge_neighbours_and_skip_small_moves():
    ledger = pd.DataFrame({"minute": range(10, 17),
                           "blue_win": [.50, .52, .62, .75, .74, .50, .51]})
    moves = [(t["from"], t["to"], t["change"]) for t in turning_points(ledger)]
    assert moves == [(11, 13, 0.23), (14, 15, -0.24)]


def test_page_data_cannot_close_the_script_element(model, tables):
    g = game_data("a", tables, model)
    g["drafts"]["100"][0]["name"] = "</script><b>x"
    page = render([g], "ko")
    assert "</script><b>x" not in page and "__DATA__" not in page
    data = page.split('id="data">')[1].split("</script>")[0]
    assert json.loads(data)["games"][0]["drafts"]["100"][0]["name"] == "</script><b>x"


def test_unknown_match_is_reported(model, tables):
    with pytest.raises(LookupError, match="not in the data"):
        game_data("nope", tables, model)


def test_raw_match_goes_through_the_pipeline_parsers(model):
    pytest.importorskip("lolpipe")
    players = [{"participantId": i, "teamId": 100 if i < 6 else 200, "win": i < 6,
                "championName": CHAMPIONS[i > 5]} for i in range(1, 11)]
    match = {"metadata": {"matchId": "NA1_1"},
             "info": {"participants": players, "gameDuration": 1500, "queueId": 420,
                      "gameVersion": "16.24.1", "teams": [{"teamId": 100, "win": True},
                                                          {"teamId": 200, "win": False}]}}
    frames = [{"timestamp": m * 60000, "events": [], "participantFrames": {
        str(i): {"totalGold": 400 * m, "xp": 300 * m} for i in range(1, 11)}} for m in range(26)]
    tables = tables_from_raw(match, {"metadata": {"matchId": "NA1_1"},
                                     "info": {"frames": frames}}, "na")
    g = game_data("NA1_1", tables, model)
    assert g["minutes"] == list(range(5, 25)) and g["winner"] == 100
