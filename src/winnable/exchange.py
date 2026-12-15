"""What is an objective worth in gold?

    gold value = (effect of the objective on the log-odds of winning)
                 / (effect of a 1k gold lead at the same time)

Gold and XP leads move together, so "a 1k gold lead" here means 1k gold *plus the XP that usually
comes with it*: XP enters the model only as the part that gold doesn't explain. Gold already paid
out by an objective is in the gold lead, so the values are what it is worth beyond that gold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from winnable.logit import Fit, fit_logit

WINDOWS = ((10, 12), (13, 15), (16, 19), (20, 24), (25, 29), (30, 34))
FIRST_WINDOW = {"dragons": 10, "grubs": 10, "towers": 10, "heralds": 16, "soul": 20, "baron": 20,
                "inhibitors": 20, "elder": 30}
# named combinations: units of each objective
COMBOS = {
    "2 dragons": {"dragons": 2},
    "3 grubs": {"grubs": 1},
    "2 dragons minus 3 grubs": {"dragons": 2, "grubs": -1},
    "soul (4 dragons in total)": {"dragons": 3, "soul": 1},
}
FIRST_COMBO_MINUTE = 13  # before this almost no team has two dragons


def objectives_at(minute: int) -> list[str]:
    return [name for name, first in FIRST_WINDOW.items() if minute >= first]


def xp_per_gold(states: pd.DataFrame) -> float:
    return float(np.polyfit(states.gold, states.xp, 1)[0])


def fit_window(states: pd.DataFrame, terms: list[str]) -> Fit:
    """Coefficient order: intercept, gold, xp beyond gold, *terms."""
    X = np.column_stack([states.gold, states.xp - xp_per_gold(states) * states.gold,
                         states[terms]])
    return fit_logit(X, states.blue_win.to_numpy(), clusters=states.match_id.to_numpy())


def ratio(fit: Fit, weights: np.ndarray) -> tuple[float, float]:
    """(weights . beta) / beta_gold and its standard error (delta method)."""
    gold = fit.beta[1]
    value = float(weights @ fit.beta / gold)
    grad = weights / gold
    grad[1] -= value / gold
    return value, float(np.sqrt(grad @ fit.cov @ grad))


def exchange_table(states: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Gold value (in k) of each objective and combination per time window, with 95% CIs.

    `extra` adds control columns, for robustness checks.
    """
    rows = []
    for low, high in WINDOWS:
        w = states[states.minute.between(low, high)].dropna(subset=list(extra))
        if w.match_id.nunique() < 200:
            continue
        objectives = [o for o in objectives_at(low) if w[o].std() > 0.02]
        terms = [*objectives, *extra]
        fit = fit_window(w, terms)
        wanted = {o: {o: 1} for o in objectives}
        if low >= FIRST_COMBO_MINUTE:
            wanted |= {k: v for k, v in COMBOS.items() if set(v) <= set(objectives)}
        for name, parts in wanted.items():
            weights = np.zeros(len(fit.beta))
            for term, units in parts.items():
                weights[3 + terms.index(term)] = units
            value, se = ratio(fit, weights)
            rows.append({"window": f"{low}-{high}", "item": name, "gold_k": value,
                         "ci_low": value - 1.96 * se, "ci_high": value + 1.96 * se,
                         "log_odds_per_1k_gold": fit.beta[1], "matches": w.match_id.nunique()})
    return pd.DataFrame(rows)


def robustness_table(states: pd.DataFrame) -> pd.DataFrame:
    """The same values under other controls and in each subset of the data."""
    runs = {"main": exchange_table(states),
            "+ kill difference": exchange_table(states, ("kills",)),
            "+ gold lead 3 min earlier": exchange_table(states, ("gold_3min_ago",))}
    for column in ("server", "tier_group"):
        for value, part in states.groupby(column):
            runs[f"{column} = {value}"] = exchange_table(part)
    return pd.concat([t.assign(run=name) for name, t in runs.items()], ignore_index=True)
