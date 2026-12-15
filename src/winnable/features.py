"""Turn team-minute counters into one row per match per minute, as blue minus red."""

from __future__ import annotations

import numpy as np
import pandas as pd

from winnable.data import COUNTERS

BUFF_MINUTES = 3  # Baron and Elder buffs last about this long
NEVER = 10_000
LANES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


def game_states(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Columns are differences (blue - red), so positive always favours blue.

    gold, xp           in thousands
    dragons            elemental dragons, at most 3 per team; the 4th is counted as the soul
    soul               +1 / -1 for the team that reached 4 dragons first
    elder, baron       buff taken within the last BUFF_MINUTES
    grubs              void grubs taken, as a share of the full set of 3
    """
    t = tables["fact_team_minute"]
    t = t[t.minute.notna()].copy()
    t["minute"] = t.minute.astype(int)
    key = ["match_id", "minute"]
    blue = t[t.team_id == 100].set_index(key)[list(COUNTERS)]
    red = t[t.team_id == 200].set_index(key)[list(COUNTERS)]
    d = blue.join(red, lsuffix="_b", rsuffix="_r", how="inner").reset_index()
    d = d.sort_values(key, ignore_index=True)

    for side in "br":
        reached = d.minute.where(d[f"dragons_{side}"] >= 4)
        d[f"soul_at_{side}"] = reached.groupby(d.match_id).transform("min").fillna(NEVER)
    soul_at = np.minimum(d.soul_at_b, d.soul_at_r)
    for side, enemy in (("b", "r"), ("r", "b")):
        n = d[f"dragons_{side}"]
        # both teams reaching 4 within the same minute can't be ordered: no one gets the soul
        d[f"soul_{side}"] = ((d[f"soul_at_{side}"] < d[f"soul_at_{enemy}"])
                             & (d.minute >= soul_at)).astype(int)
        # once a soul is taken, every further dragon is an Elder
        at_soul = n.where(d.minute == soul_at).groupby(d.match_id).transform("max")
        d[f"elders_{side}"] = (n - at_soul).where(d.minute > soul_at, 0).fillna(0).clip(lower=0)
        d[f"elemental_{side}"] = (n - d[f"elders_{side}"]).clip(upper=3)
        for total, buff in (("barons", "baron"), ("elders", "elder")):
            c = d[f"{total}_{side}"]
            before = c.groupby(d.match_id).shift(BUFF_MINUTES).fillna(0)
            d[f"{buff}_{side}"] = (c - before).clip(0, 1)

    out = d[key].copy()
    out["gold"] = (d.total_gold_b - d.total_gold_r) / 1000
    out["xp"] = (d.total_xp_b - d.total_xp_r) / 1000
    out["grubs"] = (d.grubs_b - d.grubs_r) / 3
    for name, col in (("dragons", "elemental"), ("soul", "soul"), ("elder", "elder"),
                      ("baron", "baron"), ("heralds", "heralds"), ("towers", "towers_destroyed"),
                      ("inhibitors", "inhibitors_destroyed"), ("kills", "kills")):
        out[name] = (d[f"{col}_b"] - d[f"{col}_r"]).astype(float)
    out["blue_dragons"], out["red_dragons"] = d.elemental_b, d.elemental_r
    out["gold_3min_ago"] = out.gold.groupby(out.match_id).shift(3)

    m = tables["fact_match"]
    out = out.merge(m[["match_id", "server", "tier_group", "winning_team_id",
                       "ended_in_surrender"]], on="match_id")
    out["blue_win"] = (out.winning_team_id == 100).astype(int)
    return out.drop(columns="winning_team_id")


def champion_matrix(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per match, one column per champion: +1 on blue, -1 on red."""
    p = tables["fact_participant"]
    sign = pd.Series(np.where(p.team_id == 100, 1.0, -1.0), index=p.index)
    return (p.assign(sign=sign)
            .pivot_table(index="match_id", columns="champion_name", values="sign",
                         aggfunc="sum", fill_value=0.0))


def draft_matrix(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """champion_matrix plus one column per champion in a lane ("Viktor|MIDDLE")."""
    p = tables["fact_participant"]
    lanes = p[p.team_position.isin(LANES)]
    lanes = lanes.assign(champion_name=lanes.champion_name + "|" + lanes.team_position)
    both = pd.concat([p, lanes], ignore_index=True)
    return champion_matrix({"fact_participant": both}).astype("float32")
