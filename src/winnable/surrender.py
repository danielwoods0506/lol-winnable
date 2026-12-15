"""How winnable is a deficit if the team plays on?

A surrendered game is recorded as a loss, but nobody knows how it would have ended. Two simple
answers are both off: counting surrenders as losses makes comebacks look too rare, and dropping
surrendered games keeps mostly the hopeful ones, which makes them look too common.

Here a surrender is a game that stopped being observed. A model estimates each team's chance of
surrendering in the next minute from the state of the game, and games that were played out are
weighted by 1 / P(not having surrendered by then), so they also stand in for similar games that
were given up (inverse probability of censoring weighting). This assumes the state captures why
teams give up. Teams that play on may be more hopeful for reasons the data can't show, so the
truth probably lies between the "as losses" and the weighted number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from winnable.logit import fit_logit

VOTE_OPENS = 15
MINUTES = (15, 20, 25)
DEFICIT_BINS = (0, 1, 2, 3, 4, 5, 6, 8, 100)
MAX_WEIGHT_QUANTILE = 0.99
STATE = ("gold", "xp", "dragons", "soul", "inhibitors", "towers", "kills", "gold_3min_ago")


def team_view(states: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match-minute, one from each team's side. Positive = that team is ahead."""
    sides = []
    for side, sign in (("blue", 1), ("red", -1)):
        t = states[["match_id", "minute", "server", "tier_group", "ended_in_surrender"]].copy()
        t["side"] = side
        for c in STATE:
            t[c] = sign * states[c]
        t["won"] = states.blue_win if sign == 1 else 1 - states.blue_win
        sides.append(t)
    return pd.concat(sides, ignore_index=True)


def hazard_features(t: pd.DataFrame) -> np.ndarray:
    deficit = -t.gold
    cols = [np.clip(deficit, 0, None), np.clip(deficit - 4, 0, None), np.clip(deficit - 8, 0, None),
            np.clip(-deficit, 0, 6), -t.xp, t.gold_3min_ago.fillna(t.gold) - t.gold,
            t.dragons, t.soul, t.inhibitors, t.towers, t.kills,
            (t.minute >= 20).astype(float), (t.minute - 20) / 5, ((t.minute - 20) / 5) ** 2]
    for column in ("server", "tier_group"):
        for value in sorted(t[column].unique())[1:]:
            cols.append((t[column] == value).astype(float))
    return np.column_stack(cols).astype(float)


def surrender_hazard(view: pd.DataFrame) -> pd.DataFrame:
    """Add `hazard`: the chance that this team surrenders before the next minute."""
    v = view[view.minute >= VOTE_OPENS].copy()
    last = v.groupby("match_id").minute.transform("max")
    gave_up = v.ended_in_surrender & (v.minute == last) & (v.won == 0)
    X = hazard_features(v)
    v["gave_up"] = gave_up.astype(int)
    v["hazard"] = fit_logit(X, v.gave_up.to_numpy(), np.full(X.shape[1], 1.0)).predict(X)
    return v


def played_out_weights(hazard: pd.DataFrame, minute: int) -> pd.Series:
    """Per match still going at `minute`: 1 / P(nobody surrenders until the game ends)."""
    h = hazard[hazard.minute >= minute]
    either = h.groupby(["match_id", "minute"]).hazard.sum().clip(upper=0.95)
    weight = np.exp(-np.log1p(-either).groupby("match_id").sum())
    return weight


def winnability_table(states: pd.DataFrame, seed: int = 0, boot: int = 300) -> pd.DataFrame:
    """Win rate of the team behind, by deficit, under the three ways of treating surrenders.

    Intervals for the weighted rate resample matches, with the hazard model held fixed.
    """
    hazard = surrender_hazard(team_view(states))
    rng = np.random.default_rng(seed)
    rows = []
    for minute in MINUTES:
        now = hazard[(hazard.minute == minute) & (hazard.gold < 0)].copy()
        now["weight"] = now.match_id.map(played_out_weights(hazard, minute))
        played = ~now.ended_in_surrender
        now["weight"] = now.weight.clip(upper=now.weight[played].quantile(MAX_WEIGHT_QUANTILE))
        now["bin"] = pd.cut(-now.gold, DEFICIT_BINS, right=False)
        for interval, g in now.groupby("bin", observed=True):
            p = g[~g.ended_in_surrender]
            if len(p) < 30:
                continue
            won, weight = p.won.to_numpy(), p.weight.to_numpy()
            pick = rng.integers(0, len(p), (boot, len(p)))
            draws = (won[pick] * weight[pick]).sum(1) / weight[pick].sum(1)
            rows.append({"minute": minute, "deficit_from_k": interval.left,
                         "deficit_to_k": interval.right, "games": len(g), "played_out": len(p),
                         "surrendered_share": g.ended_in_surrender.mean(),
                         "as_losses": g.won.mean(), "dropped": won.mean(),
                         "if_played_on": np.average(won, weights=weight),
                         "ci_low": np.quantile(draws, 0.025), "ci_high": np.quantile(draws, 0.975),
                         "effective_games": weight.sum() ** 2 / (weight ** 2).sum()})
    return pd.DataFrame(rows)


def hazard_calibration(states: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    h = surrender_hazard(team_view(states))
    b = pd.qcut(h.hazard, bins, labels=False, duplicates="drop")
    return (h.groupby(b).agg(predicted=("hazard", "mean"), actual=("gave_up", "mean"),
                             n=("gave_up", "size")).reset_index(drop=True))
