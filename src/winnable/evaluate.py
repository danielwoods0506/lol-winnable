"""Does each layer predict games the model has not seen?

Layers: gold -> + xp -> + objectives -> + champions. One row per match at a given minute, so no
match is ever in both training and test data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from winnable.exchange import objectives_at
from winnable.logit import Fit, fit_logit

MINUTES = (10, 15, 20, 25, 30)
LAYERS = ("gold", "+ xp", "+ objectives", "+ champions")
CHAMPION_PENALTY = 30.0
SMALL = 1e-6


def snapshot(states: pd.DataFrame, minute: int) -> pd.DataFrame:
    return states[states.minute == minute].reset_index(drop=True)


def design(w: pd.DataFrame, champions: pd.DataFrame, layer: str, minute: int,
           champion_penalty: float = CHAMPION_PENALTY) -> tuple[np.ndarray, np.ndarray]:
    """Model matrix and per-column penalty for a layer."""
    cols = ["gold"]
    if layer != "gold":
        cols.append("xp")
    if layer in LAYERS[2:]:
        cols += [o for o in objectives_at(minute) if w[o].std() > 0.05]
    X = w[cols].to_numpy(dtype=float)
    penalty = np.full(X.shape[1], SMALL)
    if layer == "+ champions":
        C = champions.reindex(w.match_id).to_numpy(dtype=float)
        X = np.column_stack([X, C])
        penalty = np.r_[penalty, np.full(C.shape[1], champion_penalty)]
    return X, penalty


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    rank = pd.Series(p).rank().to_numpy()
    wins = y.sum()
    return float((rank[y == 1].sum() - wins * (wins + 1) / 2) / (wins * (len(y) - wins)))


def cross_validate(X: np.ndarray, y: np.ndarray, penalty: np.ndarray, folds: int = 10,
                   seed: int = 0) -> np.ndarray:
    fold = np.random.default_rng(seed).permutation(len(y)) % folds
    p = np.empty(len(y))
    for k in range(folds):
        test = fold == k
        p[test] = fit_logit(X[~test], y[~test], penalty).predict(X[test])
    return p


def _score(y: np.ndarray, preds: dict[str, np.ndarray], **labels) -> list[dict]:
    rows, previous = [], None
    for layer, p in preds.items():
        loss = log_loss(y, p)
        row = {**labels, "layer": layer, "matches": len(y), "log_loss": loss.mean(),
               "brier": float(((p - y) ** 2).mean()), "auc": auc(y, p)}
        if previous is not None:
            gain = previous - loss
            half = 1.96 * gain.std(ddof=1) / np.sqrt(len(y))
            row |= {"gain": gain.mean(), "gain_low": gain.mean() - half,
                    "gain_high": gain.mean() + half}
        rows.append(row)
        previous = loss
    return rows


def evaluate_layers(states: pd.DataFrame, champions: pd.DataFrame) -> tuple[pd.DataFrame,
                                                                            pd.DataFrame]:
    """(scores per minute and layer, calibration of the full model). 10-fold CV by match."""
    rows, predictions = [], []
    for minute in MINUTES:
        w = snapshot(states, minute)
        y = w.blue_win.to_numpy()
        preds = {layer: cross_validate(*_xy(w, champions, layer, minute)) for layer in LAYERS}
        rows += _score(y, preds, minute=minute)
        predictions.append(pd.DataFrame({"p": preds["+ champions"], "y": y}))
    return pd.DataFrame(rows), calibration(pd.concat(predictions, ignore_index=True))


def _xy(w, champions, layer, minute):
    X, penalty = design(w, champions, layer, minute)
    return X, w.blue_win.to_numpy(), penalty


def calibration(pred: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual win rate. Rows pool minutes, so a match can appear several times."""
    b = np.minimum((pred.p * bins).astype(int), bins - 1)
    return (pred.groupby(b).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
            .reset_index(drop=True))


def transfer(states: pd.DataFrame, champions: pd.DataFrame) -> pd.DataFrame:
    """Train on one server, test on the other.

    The same player can appear in many matches of one server, so a champion effect found by plain
    cross-validation could be a few strong one-tricks. No player is in both servers' data.
    """
    rows = []
    for train, test in (("na", "kr"), ("kr", "na")):
        for minute in MINUTES:
            w = snapshot(states, minute)
            y, tr = w.blue_win.to_numpy(), (w.server == train).to_numpy()
            te = (w.server == test).to_numpy()
            if tr.sum() < 200 or te.sum() < 200:
                continue
            preds = {}
            for layer in LAYERS:
                X, penalty = design(w, champions, layer, minute)
                preds[layer] = fit_logit(X[tr], y[tr], penalty).predict(X[te])
            rows += _score(y[te], preds, minute=minute, train=train, test=test)
    return pd.DataFrame(rows)


def champion_values(states: pd.DataFrame, champions: pd.DataFrame) -> tuple[pd.DataFrame,
                                                                            pd.DataFrame]:
    """(value of each champion in k gold at each minute, spread of draft values between teams).

    "Value at minute m" = how much better a team does from minute m on than its gold, XP and
    objectives say. Early strength has already turned into gold by then, so what is left is mostly
    scaling. Values are shrunk toward 0 and centred on the average pick.
    """
    picks = champions.abs().sum()
    rows, spread = [], []
    for minute in MINUTES:
        w = snapshot(states, minute)
        # gold coefficient must mean "1k gold with its usual XP", as in exchange.py
        slope = np.polyfit(w.gold, w.xp, 1)[0]
        w = w.assign(xp=w.xp - slope * w.gold)
        X, penalty = design(w, champions, "+ champions", minute)
        fit: Fit = fit_logit(X, w.blue_win.to_numpy(), penalty)
        k = champions.shape[1]
        beta, se = fit.beta[-k:], np.sqrt(np.diag(fit.cov))[-k:]
        beta = beta - np.average(beta, weights=picks)
        gold = fit.beta[1]
        rows.append(pd.DataFrame({"minute": minute, "champion": champions.columns,
                                  "gold_k": beta / gold, "se_k": se / gold,
                                  "games": picks.to_numpy().astype(int)}))
        draft = np.abs(X[:, -k:] @ beta) / gold
        spread.append({"minute": minute, "median_gap_k": np.median(draft),
                       "p90_gap_k": np.quantile(draft, 0.9),
                       "share_over_2k": (draft > 2).mean(), "share_over_4k": (draft > 4).mean()})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(spread)
