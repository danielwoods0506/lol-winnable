# Design

## Goal

Show how winnable a game is as a gold-equivalent lead, not a bare percentage: "you are 3k behind
in gold, but it plays like 1k". Each item on that sheet must come from data.

## Definitions

- **Gold value of X at minute m** = effect of X on the log-odds of winning ÷ effect of a 1k gold
  lead, both from one logistic regression on games at that minute.
- **"1k gold lead"** includes the XP that usually comes with it. XP enters the model only as the
  part gold doesn't explain. Otherwise gold and XP, which are correlated at 0.9, would split the
  credit and inflate every gold value.
- **Beyond gold already paid.** The gold lead is in the model, so plates, tower gold and monster
  bounties are not counted twice.
- **Dragons / soul / Elder.** Up to 3 elemental dragons per team count as `dragons`; the first
  team to reach 4 has the `soul`; every dragon after that is an Elder.
- **Baron, Elder** = taken within the last 3 minutes (roughly the buff).
- **Champion value at minute m** = how much better a champion's team does from then on than its
  gold, XP and objectives say. Early strength has become gold by then, so this is mostly scaling.

## Decisions

| Decision | Why |
|---|---|
| Separate values per time window | 1k gold is worth less later: its log-odds effect falls from 0.51 (10–12 min) to 0.26 (30–34 min) |
| Errors clustered by match, delta method for ratios | Minutes of one match are not independent. A match-level bootstrap gives the same intervals |
| Combinations such as "2 dragons" start at 13 min | Before that almost no team has two |
| Ridge penalty of 30 on champions | 173 champions, median about 590 games. The gain holds from 30 to 300; 30 was picked on this data, so the server transfer test is the more independent check |
| Train on one server, test on the other | A player appears in several matches of one server, which plain cross-validation can exploit |
| Remakes and surrenders before 15:00 dropped | Someone left; not a normal game |

## Surrender correction

A surrendered game is recorded as a loss at every minute before it. `surrender.py` treats it as
censored instead: a logistic model gives each team's chance of surrendering before the next
minute (gold, XP, trend, objectives, kills, time, server, tier), and games played to the end are
weighted by 1 / P(no surrender until the end). Weights are capped at their 99th percentile. A
simulation with known outcomes is in `tests/test_surrender.py`, and the model's predicted and
actual surrender rates agree in every decile (`results/surrender_hazard.csv`, in-sample).

Result: the correction is between -1 and +3 percentage points (0.5 on average), so the main models keep the simpler
"surrender = loss" label for now.

## Known problems

1. **Surrender label.** See above; the exchange table and draft values are not corrected.
2. **Survivors.** Late windows only contain games that were still going.
3. **Live inputs.** Riot's live API doesn't list the enemy's gold. The live version needs item
   value instead of total gold, and the model must be trained on that same quantity.
4. **Patch changes.** Values must be recomputed when objectives change.
