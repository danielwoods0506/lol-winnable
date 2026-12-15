"""What is it worth to take an objective now, everything included?

`exchange.py` answers "what is a dragon you already have worth, beyond the gold on the scoreboard".
That hides most of Baron: its reward is paid out at once, mainly as XP, and is then part of the
gold and XP lead. Here each minute is compared with similar minutes in which nobody took the
objective, using the state *before* it was taken:

    blue wins ~ state now + (blue takes it before the next frame) - (red takes it)

This is an upper estimate. The fight that made the objective possible often happens in the same
minute, and its kills are counted too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from winnable.exchange import objectives_at, ratio, xp_per_gold
from winnable.logit import fit_logit

# objective -> windows (minutes of the state before it is taken)
TAKE_WINDOWS = {
    "grubs": ((6, 12),),
    "dragon": ((5, 9), (10, 14), (15, 19), (20, 24), (25, 29)),
    "herald": ((14, 19),),
    "soul": ((20, 24), (25, 29), (30, 34)),
    "baron": ((20, 24), (25, 29), (30, 34)),
    "elder": ((28, 44),),
}


def add_takes(states: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Add take_* (+1 blue, -1 red before the next frame) and the change in gold and XP.

    The next frame can be the end-of-game frame, so an Elder that ends the game still counts.
    """
    t = tables["fact_team_minute"].sort_values(["match_id", "frame_index"])
    sign = np.where(t.team_id == 100, 1, -1)
    key = ["match_id", "frame_index"]
    diff = (t[["total_gold", "total_xp", "barons", "heralds", "grubs", "kills", "dragons"]]
            .mul(sign, axis=0).join(t[key]).groupby(key, as_index=False).sum())
    diff["minute"] = t.groupby(key).minute.first().to_numpy()
    step = diff.groupby("match_id")[["total_gold", "total_xp", "barons", "heralds", "grubs",
                                     "kills", "dragons"]].shift(-1)
    out = diff[["match_id", "minute"]].copy()
    out["gold_change"] = (step.total_gold - diff.total_gold) / 1000
    out["xp_change"] = (step.total_xp - diff.total_xp) / 1000
    out["kills_change"] = step.kills - diff.kills
    for name, column, unit in (("baron", "barons", 1), ("herald", "heralds", 1),
                               ("grubs", "grubs", 3)):
        out[f"take_{name}"] = ((step[column] - diff[column]) / unit).clip(-1, 1)
    dragon = (step.dragons - diff.dragons).clip(-1, 1)
    out = out[out.minute.notna()].assign(minute=lambda d: d.minute.astype(int), _dragon=dragon)
    out = states.merge(out, on=["match_id", "minute"], how="left")

    # what a dragon is depends on who already has how many
    mine = np.where(out._dragon > 0, out.blue_dragons, out.red_dragons)
    soul_taken = out.soul != 0
    out["take_elder"] = out._dragon.where(soul_taken, 0)
    out["take_soul"] = out._dragon.where(~soul_taken & (mine == 3), 0)
    out["take_dragon"] = out._dragon.where(~soul_taken & (mine < 3), 0)
    return out.drop(columns="_dragon")


def taking_table(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item, windows in TAKE_WINDOWS.items():
        take = f"take_{item}"
        for low, high in windows:
            w = states[states.minute.between(low, high)].dropna(subset=[take, "gold_change"])
            taken = int((w[take] != 0).sum())
            if taken < 200:
                continue
            others = [f"take_{o}" for o in TAKE_WINDOWS if o != item and w[f"take_{o}"].std() > .02]
            held = [o for o in objectives_at(low) if w[o].std() > 0.02]
            X = np.column_stack([w.gold, w.xp - xp_per_gold(w) * w.gold, w[[take, *others, *held]]])
            fit = fit_logit(X, w.blue_win.to_numpy(), clusters=w.match_id.to_numpy())
            weights = np.zeros(len(fit.beta))
            weights[3] = 1
            value, se = ratio(fit, weights)
            rows.append({"item": item, "window": f"{low}-{high}", "total_k": value,
                         "ci_low": value - 1.96 * se, "ci_high": value + 1.96 * se,
                         "paid_gold_k": _paid(w, take, others, "gold_change"),
                         "paid_xp_k": _paid(w, take, others, "xp_change"), "times_taken": taken})
    return pd.DataFrame(rows)


def _paid(w: pd.DataFrame, take: str, others: list[str], column: str) -> float:
    """Average change in the lead when taking it, with kills in that minute held equal."""
    A = np.column_stack([np.ones(len(w)), w[[take, *others, "kills_change", "gold", "xp"]]])
    return float(np.linalg.lstsq(A, w[column].to_numpy(), rcond=None)[0][1])
