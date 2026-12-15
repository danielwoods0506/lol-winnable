"""The model behind the game report: one set of weights per minute, readable as a gold ledger.

    log-odds of blue winning = gold weight x (gold lead + everything else in gold)

Weights are fitted at anchor minutes and interpolated between them, so the curve doesn't jump
where one time window ends and the next begins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from winnable.evaluate import CHAMPION_PENALTY, calibration, log_loss
from winnable.logit import fit_sparse, sigmoid

ANCHORS = (5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
# first anchor at which each term is used
TERMS = {"dragons": 8, "inhibitors": 23, "soul": 23, "baron": 29}
# tried, but predictions of unseen games did not improve (results/term_tests.csv)
LEFT_OUT = {"grubs": 11, "heralds": 17, "towers": 11, "elder": 32}

LANE_PENALTY = 150.0
# a champion's curve = level + slope * t + bend * (t^2 - 1), each with its own extra shrinkage
CURVE = ((np.ones_like, 6.0), (lambda t: t, 12.0), (lambda t: t**2 - 1, 30.0))


def curve_time(minute: float) -> float:
    return (minute - 20) / 10


@dataclass(frozen=True)
class WinModel:
    anchors: list[int]
    names: list[str]  # intercept, gold, xp, *TERMS, *champions
    weights: np.ndarray  # anchors x names; xp is the weight of XP beyond the usual amount
    xp_slope: np.ndarray  # usual XP lead per 1 gold of lead, per anchor

    def at(self, minute: float) -> tuple[pd.Series, float]:
        w = [np.interp(minute, self.anchors, column) for column in self.weights.T]
        return pd.Series(w, index=self.names), float(np.interp(minute, self.anchors, self.xp_slope))

    def ledger(self, states: pd.DataFrame, champions: pd.Series) -> pd.DataFrame:
        """Every item in k gold for blue, one row per minute. They add up to `lead_k`."""
        rows = []
        for s in states.to_dict("records"):
            w, slope = self.at(s["minute"])
            k = w / w["gold"]
            draft = k.reindex(champions.index).fillna(0) @ champions
            row = {"minute": s["minute"], "gold": s["gold"],
                   "xp": k["xp"] * (s["xp"] - slope * s["gold"]),
                   **{t: k[t] * s[t] for t in TERMS if t in k.index},
                   "draft": draft, "side": k["intercept"]}
            row["lead_k"] = sum(v for name, v in row.items() if name != "minute")
            row["blue_win"] = float(sigmoid(np.array(w["gold"] * row["lead_k"])))
            rows.append(row)
        return pd.DataFrame(rows)

    def predict(self, states: pd.DataFrame, champions: pd.DataFrame) -> np.ndarray:
        """Chance that blue wins, for many matches at once."""
        base = self.names[:3] + [t for t in TERMS | LEFT_OUT if t in self.names]
        known = [c for c in champions.columns if c in self.names]
        C, row = champions[known].to_numpy(), champions.index.get_indexer(states.match_id)
        p = np.empty(len(states))
        for minute, idx in states.groupby("minute").indices.items():
            w, slope = self.at(minute)
            s = states.iloc[idx]
            z = w["intercept"] + w["gold"] * s.gold + w["xp"] * (s.xp - slope * s.gold)
            z = z + s[base[3:]].to_numpy() @ w[base[3:]].to_numpy()
            p[idx] = sigmoid(z.to_numpy() + (C @ w[known].to_numpy())[row[idx]])
        return p

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "anchors": self.anchors, "names": self.names,
            "weights": np.round(self.weights, 5).tolist(),
            "xp_slope": np.round(self.xp_slope, 5).tolist()}) + "\n")

    @classmethod
    def read(cls, path: Path) -> WinModel:
        d = json.loads(path.read_text())
        return cls(d["anchors"], d["names"], np.array(d["weights"]), np.array(d["xp_slope"]))


def draft_penalty(names: list[str], champion: float, lane: float) -> np.ndarray:
    return np.array([lane if "|" in n else champion for n in names])


def centre(weights: np.ndarray, champions: pd.DataFrame) -> np.ndarray:
    """Make 0 the average pick: over all champions, and over the champions of each lane.

    With five players a side these constants cancel out, so predictions don't change.
    """
    picks = champions.abs().sum().to_numpy()
    lane = pd.Series([n.partition("|")[2] for n in champions.columns])
    out = weights.copy()
    for idx in lane.groupby(lane).indices.values():
        out[idx] -= np.average(out[idx], weights=picks[idx])
    return out


def fit_model(states: pd.DataFrame, champions: pd.DataFrame,
              terms: tuple[str, ...] = tuple(TERMS)) -> WinModel:
    """All anchors at once. Gold and objectives get free weights at each anchor; a champion gets
    one smooth curve over the game, so a minute with few games borrows from the others."""
    first = TERMS | LEFT_OUT
    names = ["intercept", "gold", "xp", *terms, *champions.columns]
    slopes, blocks, index, y, time, scales = np.zeros(len(ANCHORS)), [], [], [], [], []
    for i, anchor in enumerate(ANCHORS):
        w = states[states.minute == anchor]
        slopes[i] = np.polyfit(w.gold, w.xp, 1)[0]
        used = [t for t in terms if anchor >= first[t]]
        X = np.column_stack([np.ones(len(w)), w.gold, w.xp - slopes[i] * w.gold, w[used]])
        scale = np.r_[1, np.maximum(X[:, 1:].std(axis=0), 1e-6)]
        blocks.append(sp.csr_matrix(X / scale))
        scales.append((["intercept", "gold", "xp", *used], scale))
        index.append(champions.index.get_indexer(w.match_id))
        y.append(w.blue_win.to_numpy(dtype=float))
        time.append(np.full(len(w), curve_time(anchor)))
    D = sp.csr_matrix(champions.to_numpy())[np.concatenate(index)]
    tau = np.concatenate(time)
    B = sp.block_diag(blocks).tocsr()
    base = draft_penalty(list(champions.columns), CHAMPION_PENALTY, LANE_PENALTY)
    X = sp.hstack([B, *(sp.diags(shape(tau)) @ D for shape, _ in CURVE)]).tocsr()
    beta = fit_sparse(X, np.concatenate(y),
                      np.r_[np.full(B.shape[1], 1e-4), *(base * k for _, k in CURVE)])

    weights, at = np.zeros((len(ANCHORS), len(names))), 0
    for i, (used, scale) in enumerate(scales):
        weights[i, [names.index(n) for n in used]] = beta[at:at + len(used)] / scale
        at += len(used)
    parts = beta[at:].reshape(len(CURVE), -1)
    for i, anchor in enumerate(ANCHORS):
        t = np.array([float(curve_time(anchor))])
        curve = sum(float(shape(t)[0]) * p for (shape, _), p in zip(CURVE, parts, strict=True))
        weights[i, -champions.shape[1]:] = centre(curve, champions)
    return WinModel(list(ANCHORS), names, weights, slopes)


def held_out_predictions(states: pd.DataFrame, champions: pd.DataFrame,
                         terms: tuple[str, ...] = tuple(TERMS), folds: int = 5,
                         seed: int = 0) -> np.ndarray:
    """Predictions for every match-minute from a model that never saw that match."""
    matches = np.sort(states.match_id.unique())
    fold = pd.Series(np.random.default_rng(seed).permutation(len(matches)) % folds, index=matches)
    f = states.match_id.map(fold).to_numpy()
    p = np.empty(len(states))
    for k in range(folds):
        model = fit_model(states[f != k], champions, terms)
        p[f == k] = model.predict(states[f == k].reset_index(drop=True), champions)
    return p


def term_tests(states: pd.DataFrame, champions: pd.DataFrame) -> pd.DataFrame:
    """Log loss on unseen games without each used term, and with each left-out term.

    `gain` is what having the term buys (positive = it helps), averaged per match.
    """
    y = states.blue_win.to_numpy()
    base = log_loss(y, held_out_predictions(states, champions))
    rows = []
    for term in (*TERMS, *LEFT_OUT):
        used = term in TERMS
        terms = tuple(t for t in TERMS if t != term) if used else (*TERMS, term)
        other = log_loss(y, held_out_predictions(states, champions, terms))
        gain = other - base if used else base - other
        for low, high in ((8, 19), (20, 29), (30, 40)):
            if high < (TERMS | LEFT_OUT)[term]:
                continue
            m = states.minute.between(low, high).to_numpy()
            g = pd.Series(gain[m]).groupby(states.match_id.to_numpy()[m]).mean()
            half = 1.96 * g.std() / np.sqrt(len(g))
            rows.append({"term": term, "used": used, "minutes": f"{low}-{high}", "gain": g.mean(),
                         "gain_low": g.mean() - half, "gain_high": g.mean() + half})
    return pd.DataFrame(rows)


def report_calibration(states: pd.DataFrame, champions: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs actual win rate at every minute the report shows, on unseen games."""
    p = held_out_predictions(states, champions)
    parts = []
    for low, high in ((5, 14), (15, 24), (25, 40)):
        m = states.minute.between(low, high).to_numpy()
        table = calibration(pd.DataFrame({"p": p[m], "y": states.blue_win.to_numpy()[m]}))
        parts.append(table.assign(minutes=f"{low}-{high}"))
    return pd.concat(parts, ignore_index=True)
