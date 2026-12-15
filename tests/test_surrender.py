import numpy as np
import pandas as pd
import pytest

from winnable.logit import sigmoid
from winnable.surrender import played_out_weights, winnability_table


def simulate(n=12000, seed=0):
    """Gold is a random walk; whoever leads at minute 32 wins. Teams far behind may give up.

    Returns (states as observed, the true outcome of every game had it been played on).
    """
    rng = np.random.default_rng(seed)
    minutes = np.arange(12, 33)
    gold = rng.normal(0, 2.5, (n, 1)) + np.cumsum(rng.normal(0, 0.9, (n, len(minutes))), axis=1)
    truth = gold[:, -1] > 0
    frames = []
    stop, quitter = np.full(n, 99), np.zeros(n)
    for j, m in enumerate(minutes[:-1]):
        if m < 15:
            continue
        for sign in (1, -1):
            deficit = np.clip(-sign * gold[:, j], 0, None)
            quits = (rng.random(n) < sigmoid(-5.5 + 0.7 * deficit)) & (stop == 99) & (deficit > 0)
            stop[quits], quitter[quits] = m, sign
    for j, m in enumerate(minutes):
        on = stop >= m
        frames.append(pd.DataFrame({
            "match_id": np.flatnonzero(on), "minute": m, "gold": gold[on, j],
            "gold_3min_ago": gold[on, max(j - 3, 0)],
            "blue_win": np.where(stop == 99, truth, quitter == -1)[on].astype(int),
            "ended_in_surrender": (stop < 99)[on]}))
    s = pd.concat(frames, ignore_index=True).assign(
        xp=0.0, dragons=0, soul=0, inhibitors=0, towers=0, kills=0, server="na", tier_group="x")
    return s, pd.Series(truth)


def test_weighting_recovers_the_win_rate_of_games_played_on():
    states, truth = simulate()
    table = winnability_table(states)
    at15 = states[states.minute == 15]
    behind_wins = np.where(at15.gold < 0, at15.match_id.map(truth), ~at15.match_id.map(truth))
    row = table[(table.minute == 15) & (table.deficit_from_k == 2)].iloc[0]
    true_rate = behind_wins[at15.gold.abs().between(2, 3, inclusive="left")].mean()
    assert row.surrendered_share > 0.2  # the problem exists in the simulation
    assert row.as_losses < true_rate < row.dropped
    assert row.if_played_on == pytest.approx(true_rate, abs=0.025)


def test_weights_multiply_over_the_remaining_minutes():
    h = pd.DataFrame({"match_id": ["a"] * 4, "minute": [15, 15, 16, 16],
                      "hazard": [0.1, 0.1, 0.5, 0.0]})
    assert played_out_weights(h, 15)["a"] == pytest.approx(1 / (0.8 * 0.5))
    assert played_out_weights(h, 16)["a"] == pytest.approx(2)
