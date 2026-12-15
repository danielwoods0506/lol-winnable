"""When is a champion strong? A power curve from how the lead moves, not from who won.

For a team at minute m, look at how far its lead moves over the next HORIZON minutes, compared
with other teams in the same position (gold, XP, dragons). A champion whose teams keep gaining
more than that is strong *right now*. The lead is the one of the report without the draft:
gold, XP and objectives in k gold.

This needs far fewer games than win rate by game length: every game gives a measurement at every
minute, and "gained 1.2k" says more than "won".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from winnable.features import LANES
from winnable.model import TERMS, WinModel, centre, draft_penalty

HORIZON = 4
MINUTES = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32)
PENALTY = (400.0, 400.0, 800.0)  # level, slope, bend; a champion in a lane gets LANE times that
LANE = 5.0


def state_lead(states: pd.DataFrame, model: WinModel) -> np.ndarray:
    """Blue's lead in k gold from gold, XP and objectives only."""
    lead = np.empty(len(states))
    for minute, idx in states.groupby("minute").indices.items():
        w, slope = model.at(minute)
        s = states.iloc[idx]
        rest = w["xp"] * (s.xp - slope * s.gold) + sum(w[t] * s[t] for t in TERMS)
        lead[idx] = s.gold + rest / w["gold"]
    return lead


def gains(states: pd.DataFrame, model: WinModel) -> pd.DataFrame:
    """How far blue's lead moved beyond what its position predicts, in standard deviations.

    Games that end within HORIZON minutes have no later lead and are left out.
    """
    s = states.sort_values(["match_id", "minute"], ignore_index=True)
    s["lead"] = state_lead(s, model)
    later = s[["match_id", "minute", "lead"]].assign(minute=s.minute - HORIZON)
    s = s[s.minute.isin(MINUTES)].merge(later, on=["match_id", "minute"], suffixes=("", "_later"))
    parts = []
    for _, g in s.groupby("minute"):
        X = np.column_stack([np.ones(len(g)), g.gold, g.xp, g.dragons])
        moved = (g.lead_later - g.lead).to_numpy()
        extra = moved - X @ np.linalg.lstsq(X, moved, rcond=None)[0]
        parts.append(g[["match_id", "minute", "server"]].assign(
            extra=extra / extra.std(), sd_k=extra.std()))
    return pd.concat(parts, ignore_index=True)


def _shapes(minute: np.ndarray) -> list[np.ndarray]:
    t = (np.asarray(minute, dtype=float) - 17) / 10
    return [np.ones_like(t), t, t**2 - 1]


def fit_power(g: pd.DataFrame, champions: pd.DataFrame, flat: bool = False) -> np.ndarray:
    """Level, slope and bend of every draft column (3 x columns). `flat` keeps only the level."""
    D = sp.csr_matrix(champions.to_numpy(dtype=float))[champions.index.get_indexer(g.match_id)]
    shapes = _shapes(g.minute)[:1 if flat else 3]
    X = sp.hstack([sp.diags(s) @ D for s in shapes]).tocsr()
    base = draft_penalty(list(champions.columns), 1.0, LANE)
    ridge = np.concatenate([base * k for k in PENALTY[:len(shapes)]])
    w = np.linalg.solve((X.T @ X).toarray() + np.diag(ridge), X.T @ g.extra.to_numpy())
    out = np.zeros((3, champions.shape[1]))
    out[:len(shapes)] = w.reshape(len(shapes), -1)
    return out


def predict_power(w: np.ndarray, g: pd.DataFrame, champions: pd.DataFrame) -> np.ndarray:
    per_match = champions.to_numpy(dtype=float) @ w.T
    at = per_match[champions.index.get_indexer(g.match_id)]
    return sum(s * at[:, j] for j, s in enumerate(_shapes(g.minute)))


def power_curves(g: pd.DataFrame, champions: pd.DataFrame) -> pd.DataFrame:
    """k gold of lead a champion adds over the next HORIZON minutes: minutes x draft columns."""
    w = fit_power(g, champions)
    sd = g.groupby("minute").sd_k.first()
    rows = [sd[m] * centre(sum(float(s[0]) * p for s, p in zip(_shapes(np.array([m])), w,
                                                             strict=True)), champions)
            for m in MINUTES]
    return pd.DataFrame(rows, index=list(MINUTES), columns=champions.columns)


def power_tests(g: pd.DataFrame, champions: pd.DataFrame, folds: int = 5) -> pd.DataFrame:
    """Correlation of predicted and actual extra gains on unseen games and the other server."""
    fold = np.random.default_rng(0).permutation(len(champions)) % folds
    f = fold[champions.index.get_indexer(g.match_id)]

    def r(name, test, train, flat):
        w = fit_power(g[train], champions, flat)
        return np.corrcoef(predict_power(w, g[test], champions), g.extra[test])[0, 1]

    rows = []
    for flat in (True, False):
        curve = "same at every minute" if flat else "curve over time"
        held = np.mean([r(curve, f == k, f != k, flat) for k in range(folds)])
        rows.append({"curve": curve, "test": "unseen games", "correlation": held})
        for a, b in (("na", "kr"), ("kr", "na")):
            train, test = (g.server == a).to_numpy(), (g.server == b).to_numpy()
            if train.any() and test.any():
                rows.append({"curve": curve, "test": f"{a} to {b}",
                             "correlation": r(curve, test, train, flat)})
    return pd.DataFrame(rows)


def server_agreement(g: pd.DataFrame, champions: pd.DataFrame, games: int = 400) -> pd.DataFrame:
    """Do NA and KR, fitted apart, agree on the curves of champions picked often in a lane?"""
    picks = champions.abs().sum()
    lanes = [c for c in champions.columns if "|" in c and picks[c] >= games]
    both = []
    for server in ("na", "kr"):
        part = g[g.server == server]
        c = power_curves(part, champions.loc[champions.index.isin(part.match_id)])
        both.append(np.column_stack([c[n] + c[n.partition("|")[0]] for n in lanes]))
    rows = [{"minute": m, "champions": len(lanes), "correlation":
             np.corrcoef(both[0][i], both[1][i])[0, 1]} for i, m in enumerate(MINUTES)]
    late = [b[MINUTES.index(29)] - b[MINUTES.index(5)] for b in both]
    rows.append({"minute": "29 minus 5", "champions": len(lanes),
                 "correlation": np.corrcoef(*late)[0, 1]})
    return pd.DataFrame(rows)


def curve_table(curves: pd.DataFrame, champions: pd.DataFrame, games: int = 100) -> pd.DataFrame:
    """One row per champion and lane, with the minute it turns strong for good (if it does)."""
    picks = champions.abs().sum()
    rows = []
    for column in curves.columns:
        champion, _, lane = column.partition("|")
        if lane in LANES and picks[column] >= games:
            k = curves[champion] + curves[column]
            rows.append({"champion": champion, "lane": lane, "games": int(picks[column]),
                         "strong_from": turns_strong(k),
                         **{f"min_{m}": v for m, v in k.items()}})
    return pd.DataFrame(rows)


def turns_strong(k: pd.Series) -> float:
    """Minute from which the curve stays above average after starting below it."""
    if k.iloc[0] >= 0 or k.iloc[-1] <= 0:
        return float("nan")
    i = int(np.flatnonzero(k.to_numpy() <= 0)[-1])
    a, b = k.iloc[i], k.iloc[i + 1]
    return round(float(k.index[i] + (k.index[i + 1] - k.index[i]) * -a / (b - a)), 1)
