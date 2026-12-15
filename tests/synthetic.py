"""Small synthetic tables with a known answer."""

import numpy as np
import pandas as pd

from winnable.data import COUNTERS


def team_minutes(match_id: str, minutes, blue: dict, red: dict) -> pd.DataFrame:
    """`blue` / `red`: counter -> list with one value per minute (missing counters are 0)."""
    rows = []
    for team, values in ((100, blue), (200, red)):
        for i, minute in enumerate(minutes):
            row = dict.fromkeys(COUNTERS, 0) | {k: v[i] for k, v in values.items()}
            rows.append({"match_id": match_id, "team_id": team, "frame_index": i,
                         "minute": minute, **row})
    return pd.DataFrame(rows)


def matches(ids, winners=None) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame({"match_id": ids, "tier_group": "iron_emerald", "patch": "16.24",
                         "game_duration_s": 1800,
                         "winning_team_id": winners if winners is not None else [100] * n,
                         "is_remake": False, "surrender_before_15": False,
                         "ended_in_surrender": False, "server": "na"})


def simulated_states(n: int, dragon_gold_k: float, seed: int = 0) -> pd.DataFrame:
    """Two snapshots per match. A dragon is worth exactly `dragon_gold_k` thousand gold."""
    rng = np.random.default_rng(seed)
    gold = rng.normal(0, 3, n)
    dragons = np.clip(np.round(gold / 4 + rng.normal(0, 1, n)), -2, 2)  # leaders take more
    win = rng.random(n) < 1 / (1 + np.exp(-0.4 * (gold + dragon_gold_k * dragons)))
    one = pd.DataFrame({"match_id": [f"m{i}" for i in range(n)], "gold": gold,
                        "xp": 0.8 * gold + rng.normal(0, 1, n), "dragons": dragons,
                        "grubs": rng.choice([-1.0, 1.0], n), "towers": rng.integers(-1, 2, n),
                        "blue_win": win.astype(int), "server": "na", "ended_in_surrender": False,
                        "tier_group": "iron_emerald"})
    return pd.concat([one.assign(minute=13), one.assign(minute=14)], ignore_index=True)
