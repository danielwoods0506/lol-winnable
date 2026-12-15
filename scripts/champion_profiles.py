"""Rebuild src/winnable/champion_profiles.csv from the raw matches of lol-match-pipeline.

    python scripts/champion_profiles.py ../lol-match-pipeline/data > champion_profiles.csv

Per minute played, over all collected games of 15 minutes or more: damage to champions, damage
taken plus mitigated (durability), seconds of crowd control, healing and shielding of teammates.
A lane gets its own row when the champion is built differently there (AP share 12 points apart).
Read-only: it needs damage fields that the Parquet tables don't have.
"""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ("physicalDamageDealtToChampions", "magicDamageDealtToChampions",
          "trueDamageDealtToChampions", "totalDamageTaken", "damageSelfMitigated",
          "timeCCingOthers", "totalHealsOnTeammates", "totalDamageShieldedOnTeammates")


def profile(t):
    minutes, phys, magic, true, taken, mitigated, cc, heal, shield = t[1:]
    return (round(100 * magic / (phys + magic)), round((phys + magic + true) / minutes / 10),
            round((taken + mitigated) / minutes / 10), round(10 * cc / minutes),
            round((heal + shield) / minutes / 10))


def main(data_dir):
    by_lane, total = defaultdict(lambda: [0.0] * 10), defaultdict(lambda: [0.0] * 10)
    for path in sorted(Path(data_dir).glob("**/raw/matches/*.json.gz")):
        info = json.loads(gzip.decompress(path.read_bytes()))["info"]
        if info["gameDuration"] < 900:
            continue
        for p in info["participants"]:
            row = [1, info["gameDuration"] / 60, *(p.get(f, 0) for f in FIELDS)]
            for t in (by_lane[p["championName"], p.get("teamPosition", "")],
                      total[p["championName"]]):
                for i, v in enumerate(row):
                    t[i] += v
    print("champion,role,ap_share,damage,durability,cc,healing")
    for champion in sorted(total):
        base = profile(total[champion])
        rows = [("", base)]
        rows += [(lane, profile(t)) for (c, lane), t in sorted(by_lane.items())
                 if c == champion and lane and t[0] >= 20 and abs(profile(t)[0] - base[0]) >= 12]
        for lane, (ap, damage, durable, cc, heal) in rows:
            print(champion, lane, f"{ap / 100:.2f}", damage * 10, durable * 10,
                  f"{cc / 10:.1f}", heal * 10, sep=",")


if __name__ == "__main__":
    main(sys.argv[1])
