"""What would make the champion values better? Each idea against the same held-out games.

Gains are in log loss per game at a given minute; positive means better predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from winnable.evaluate import CHAMPION_PENALTY, auc, log_loss, snapshot
from winnable.exchange import objectives_at
from winnable.features import LANES
from winnable.logit import fit_logit, fit_sparse, sigmoid
from winnable.model import LANE_PENALTY, draft_penalty, fit_model

FOLDS = 10
SHARES = (0.125, 0.25, 0.5, 0.75, 1.0)


def matchup_matrix(tables: dict[str, pd.DataFrame], index: pd.Index) -> sp.csr_matrix:
    """One column per pair of champions meeting in a lane, signed by who is on blue."""
    p = tables["fact_participant"]
    p = p[p.team_position.isin(LANES)].drop_duplicates(["match_id", "team_id", "team_position"])
    key = ["match_id", "team_position"]
    m = p[p.team_id == 100].merge(p[p.team_id == 200], on=key, suffixes=("", "_red"))
    m = m[m.champion_name != m.champion_name_red]
    first = m.champion_name < m.champion_name_red
    low = m.champion_name.where(first, m.champion_name_red)
    high = m.champion_name_red.where(first, m.champion_name)
    code, names = pd.factorize(low + "|" + high + "|" + m.team_position)
    return sp.csr_matrix((np.where(first, 1.0, -1.0), (index.get_indexer(m.match_id), code)),
                         shape=(len(index), len(names)))


def _folds(n: int) -> np.ndarray:
    return np.random.default_rng(0).permutation(n) % FOLDS


def _held_out(X, y, penalty, fold, use=None) -> np.ndarray:
    p = np.empty(len(y))
    for k in range(FOLDS):
        train = (fold != k) & (True if use is None else use)
        p[fold == k] = sigmoid(X[fold == k] @ fit_sparse(X[train], y[train], penalty))
    return p


def _row(test, variant, minute, gain, **more) -> dict:
    half = 1.96 * gain.std(ddof=1) / np.sqrt(len(gain))
    return {"test": test, "variant": variant, "minute": minute, "games": len(gain),
            "gain": gain.mean(), "gain_low": gain.mean() - half, "gain_high": gain.mean() + half,
            **more}


def in_game_tests(states: pd.DataFrame, tables: dict, champions: pd.DataFrame,
                  minutes=(15, 20, 25, 30)) -> pd.DataFrame:
    """Lanes, lane matchups, and more games, on top of the state of the game."""
    single = [c for c in champions.columns if "|" not in c]
    lanes = [c for c in champions.columns if "|" in c]
    C, R = sp.csr_matrix(champions[single].to_numpy()), sp.csr_matrix(champions[lanes].to_numpy())
    M = matchup_matrix(tables, champions.index)
    fold, rank = _folds(len(champions)), np.random.default_rng(5).random(len(champions))
    rows = []
    for minute in minutes:
        w = snapshot(states, minute)
        i, y = champions.index.get_indexer(w.match_id), w.blue_win.to_numpy(dtype=float)
        cols = ["gold", "xp", *(o for o in objectives_at(minute) if w[o].std() > 0.05)]
        S = sp.csr_matrix(np.column_stack([np.ones(len(w)), w[cols] / w[cols].std()]))
        free = np.full(S.shape[1], 1e-4)

        def loss(parts, use=None, S=S, free=free, y=y, i=i):
            X = sp.hstack([S, *(m[i] for m, _ in parts)]).tocsr()
            penalty = np.r_[free, *(np.full(m.shape[1], k) for m, k in parts)]
            return log_loss(y, _held_out(X, y, penalty, fold[i], use))

        champion, lane = (C, CHAMPION_PENALTY), (R, LANE_PENALTY)
        none, plain = loss([]), loss([champion])
        rows.append(_row("champions", "any lane", minute, none - plain))
        rows.append(_row("lanes", "+ champion in a lane", minute, plain - loss([champion, lane])))
        rows.append(_row("matchups", "+ lane opponent", minute,
                         plain - loss([champion, (M, 100.0)])))
        for share in SHARES:
            use = rank[i] < share
            same_games = loss([], use)
            rows.append(_row("more games", f"{share:.0%} of the games", minute,
                             same_games - loss([champion, lane], use)))
    return pd.DataFrame(rows)


def draft_only_tests(wins: pd.Series, champions: pd.DataFrame, teams: pd.DataFrame,
                     penalty: tuple[float, float]) -> pd.DataFrame:
    """The result from the draft alone, and whether team composition adds anything."""
    y = wins.to_numpy(dtype=float)
    fold = _folds(len(y))
    one = np.ones((len(y), 1))
    D = sp.csr_matrix(champions.reindex(wins.index).to_numpy())
    k = draft_penalty(list(champions.columns), *penalty)
    side = log_loss(y, _held_out(sp.csr_matrix(one), y, np.array([1e-4]), fold))
    p = _held_out(sp.hstack([one, D]).tocsr(), y, np.r_[1e-4, k], fold)
    base = log_loss(y, p)
    rows = [_row("draft only", "champions", 0, side - base, auc=auc(y, p))]

    t = teams.assign(ap_balance=(teams.ap_share - 0.5) ** 2, all_ad=teams.ap_share < 0.25,
                     all_ap=teams.ap_share > 0.75).set_index("match_id")
    for name, cols in (("+ AD/AP balance", ["ap_balance"]),
                       ("+ nearly all AD or AP", ["all_ad", "all_ap"]),
                       ("+ damage, durability, CC, healing",
                        ["damage", "durability", "cc", "healing"])):
        diff = (t[t.team_id == 100][cols].astype(float).reindex(wins.index)
                - t[t.team_id == 200][cols].astype(float).reindex(wins.index))
        X = sp.hstack([one, D, diff / diff.std()]).tocsr()
        q = _held_out(X, y, np.r_[1e-4, k, np.ones(len(cols))], fold)
        rows.append(_row("draft only", name, 0, base - log_loss(y, q), auc=auc(y, q)))
    return pd.DataFrame(rows)


def even_game_calibration(states: pd.DataFrame, champions: pd.DataFrame,
                          folds: int = 5) -> pd.DataFrame:
    """Is the draft part of the report model the right size on unseen games?

    `slope` 1 = exactly right, below 1 = the draft is given too much weight. The low and high
    chances are the 1st and 99th percentile of "blue's chance if the game were even now".
    """
    states = states.reset_index(drop=True)
    fold = np.random.default_rng(0).permutation(len(champions)) % folds
    row = champions.index.get_indexer(states.match_id)
    draft, total = np.empty(len(states)), np.empty(len(states))
    D = champions.to_numpy()
    for k in range(folds):
        test = fold[row] == k
        model = fit_model(states[~test], champions)
        part = states[test].reset_index(drop=True)
        p = model.predict(part, champions)
        total[test] = np.log(p / (1 - p))
        z = np.empty(len(part))
        for minute, idx in part.groupby("minute").indices.items():
            z[idx] = (D @ model.at(minute)[0][champions.columns].to_numpy())[row[test][idx]]
        draft[test] = z
    rows = []
    for low, high in ((8, 12), (13, 17), (18, 22), (23, 27), (28, 33)):
        m = states.minute.between(low, high).to_numpy()
        fit = fit_logit(np.column_stack([total[m] - draft[m], draft[m]]),
                        states.blue_win.to_numpy()[m], clusters=states.match_id.to_numpy()[m])
        half = 1.96 * np.sqrt(fit.cov[2, 2])
        rows.append({"minutes": f"{low}-{high}", "slope": fit.beta[2],
                     "slope_low": fit.beta[2] - half, "slope_high": fit.beta[2] + half,
                     "chance_p01": np.quantile(sigmoid(draft[m]), 0.01),
                     "chance_p99": np.quantile(sigmoid(draft[m]), 0.99)})
    return pd.DataFrame(rows)
