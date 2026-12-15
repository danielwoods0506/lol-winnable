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

from winnable.evaluate import CHAMPION_PENALTY, SMALL, calibration, log_loss
from winnable.logit import fit_logit, sigmoid

ANCHORS = (5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
# first anchor at which each term is used
TERMS = {"dragons": 8, "inhibitors": 23, "soul": 23, "baron": 29}
# tried, but predictions of unseen games did not improve (results/term_tests.csv)
LEFT_OUT = {"grubs": 11, "heralds": 17, "towers": 11, "elder": 32}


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
        base = [n for n in self.names if n not in champions.columns]
        C = champions.reindex(states.match_id).to_numpy()
        p = np.empty(len(states))
        for minute, idx in states.groupby("minute").indices.items():
            w, slope = self.at(minute)
            s = states.iloc[idx]
            z = w["intercept"] + w["gold"] * s.gold + w["xp"] * (s.xp - slope * s.gold)
            z = z + s[base[3:]].to_numpy() @ w[base[3:]].to_numpy()
            p[idx] = sigmoid(z.to_numpy() + C[idx] @ w[champions.columns].to_numpy())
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


def fit_model(states: pd.DataFrame, champions: pd.DataFrame,
              terms: tuple[str, ...] = tuple(TERMS)) -> WinModel:
    first = TERMS | LEFT_OUT
    picks = champions.abs().sum().to_numpy()
    names = ["intercept", "gold", "xp", *terms, *champions.columns]
    weights, slopes = np.zeros((len(ANCHORS), len(names))), np.zeros(len(ANCHORS))
    for i, anchor in enumerate(ANCHORS):
        w = states[states.minute.between(anchor - 1, anchor + 1)]
        slopes[i] = np.polyfit(w.gold, w.xp, 1)[0]
        used = [t for t in terms if anchor >= first[t]]
        X = np.column_stack([w.gold, w.xp - slopes[i] * w.gold, w[used],
                             champions.reindex(w.match_id).to_numpy()])
        # three minutes per match count as one match's worth of evidence, so triple the penalty
        penalty = np.r_[np.full(2 + len(used), SMALL),
                        np.full(champions.shape[1], 3 * CHAMPION_PENALTY)]
        beta = fit_logit(X, w.blue_win.to_numpy(), penalty).beta
        # centre on the average pick: cancels out 5 v 5, and makes each champion readable alone
        k = champions.shape[1]
        beta[-k:] -= np.average(beta[-k:], weights=picks)
        where = [names.index(n) for n in ["intercept", "gold", "xp", *used, *champions.columns]]
        weights[i, where] = beta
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
