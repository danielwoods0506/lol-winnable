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
| Separate values per time window | 1k gold is worth less later: its log-odds effect falls from 0.52 (10–12 min) to 0.27 (30–34 min) |
| Errors clustered by match, delta method for ratios | Minutes of one match are not independent. A match-level bootstrap gives the same intervals |
| Combinations such as "2 dragons" start at 13 min | Before that almost no team has two |
| Ridge penalty of 30 on champions | 173 champions, median about 1,140 games. The gain holds from 30 to 300; 30 was picked on this data, so the server transfer test is the more independent check |
| Train on one server, test on the other | A player appears in several matches of one server, which plain cross-validation can exploit |
| Remakes and surrenders before 15:00 dropped | Someone left; not a normal game |

## Fresh-game test (2026-12-16)

The second collection run doubled the data. Before retraining, the model from the first 11,649
games was scored on the 11,569 games it had never seen (same servers and patches):

| Minutes | AUC | Average gap, predicted vs actual | Gain from champions (log loss x 1000) |
|---|---|---|---|
| 5-14 | 0.784 | 0.5 points | 6.3 +/- 3.2 |
| 15-24 | 0.881 | 0.5 points | 10.5 +/- 2.9 |
| 25-40 | 0.884 | 0.8 points | 5.8 +/- 3.3 |

Power curves: correlation 0.103 with what happened next, against 0.100 in cross-validation.
Draft alone: AUC 0.521, against 0.532 in cross-validation, so even that small number was a little
optimistic. This was a one-off: the current model has been trained on all of these games.

## Surrender correction

A surrendered game is recorded as a loss at every minute before it. `surrender.py` treats it as
censored instead: a logistic model gives each team's chance of surrendering before the next
minute (gold, XP, trend, objectives, kills, time, server, tier), and games played to the end are
weighted by 1 / P(no surrender until the end). Weights are capped at their 99th percentile. A
simulation with known outcomes is in `tests/test_surrender.py`, and the model's predicted and
actual surrender rates agree in every decile (`results/surrender_hazard.csv`, in-sample).

Result: the correction is between -1 and +3 percentage points (0.4 on average), so the main models keep the simpler
"surrender = loss" label for now.

## Taking an objective now

The exchange table showed Baron at about zero, which looked wrong. It isn't a data error: Baron
pays about 0.7k gold and 3.3k XP at once, so by the next minute its reward is *in* the lead, and
the table only counts what is left. `taking.py` therefore compares the state before the
objective falls with similar minutes in which nobody took it. The end-of-game frame counts as the
next frame, otherwise Elders that end the game would be missing.

One-off checks on the raw timelines: adding the difference in living players, unspent gold and
recent kills lowers Baron's total only from 2.6k to 2.5k at 20–24 min and from 3.1k to 2.9k at
25–29 min, so the minute tables are enough. (That check used a slightly different comparison
group, hence the small differences from `taking.csv`.)

## Game report

- **Model.** Weights are fitted at anchor minutes (5, 8, ... 35) and interpolated. After 35 min
  the last weights are reused; calibration was checked up to 40 min.
- **Ledger = model.** Each line is weight x value ÷ gold weight, so the lines add up exactly to
  the lead that gives the win chance. Nothing is shown that the model doesn't use.
- **Terms must earn their place.** `results/term_tests.csv` has the gain of each term on unseen
  games. Baron is used from 29 min on, where its gain is clear; grubs, Herald, towers and Elder are left out. The terms were chosen on the same games the gains
  are measured on.
- **Champion curves.** Each champion gets one smooth curve over the game (level, slope, bend),
  plus a smaller correction for its lane, fitted jointly over all anchors with scipy. Fitting each
  anchor alone, as before, was noisier where few games are left: the joint fit improves log loss
  at 25-40 min by 0.0022 (95% CI 0.0012-0.0032) and changes nothing measurable before that. The
  shrinkage was chosen among five settings on the same games.
- **Turning points** are one-minute changes of 5 points or more, with neighbours in the same
  direction merged.
- **Sample games** were in the training data. One game in 23,218 barely moves the weights, but
  the report is not an out-of-sample demonstration; the calibration table is.

## Player search

- `winnable-web` is the game report plus a search bar and a comparison of the games found. Same page,
  same model; the server is Python's own `http.server`.
- **Local only.** A public site would need a product registered with Riot; a development key expires every 24 hours. The
  server listens on 127.0.0.1 and refuses requests made under any other host name. The key stays on
  the server side and is read again for each search.
- Finished games never change, so each is downloaded once while the server runs.
- The small charts use no team colours: the player is blue in one game and red in the next, so
  position (above or below 50%) carries the meaning.

## Draft lab

- **Before the game and during it are different questions.** The result alone, from ten picks,
  is nearly a coin flip. Given an even game at 20 min, the same picks matter much more.
- **Limits of the even-game chance.** Checked on unseen games: right size from 13 min on (slope
  0.92-1.01, 1 is perfect), too strong at 8-12 min (0.85). So the page starts at 15 min. Real
  drafts stay within about 25-75%; anything above 80% is shown as "80%+", because there are no
  games to check it on.
- **Power curve = what happens next, not who won.** Win rate by game length is the usual
  definition, but about 12,000 games were too few for it (Renekton came out as a late-game champion).
  Here the outcome is the change in the lead over the next 4 minutes, compared with teams in the
  same position. Every game gives a measurement at every minute. Correlations are small (0.11 on
  unseen games) because most of what happens in 4 minutes has nothing to do with the draft; what
  matters is that the curve beats a flat line (0.04) and carries over between servers (0.09).
- **This is not the "value" in the game report.** That one asks who is favoured from now to the
  end, so a late-game champion has a high value early on. The curve asks who is strong now.
- **Composition** is measured, not taken from class labels: `scripts/champion_profiles.py`
  averages real damage types, damage taken and mitigated, crowd control and healing.
- The idea of a power curve by minute is common on stats sites (lol.ps draws one); no data from
  other sites is used.

## Known problems

1. **Surrender label.** See above; the exchange table and draft values are not corrected.
2. **Survivors.** Late windows only contain games that were still going.
3. **Live inputs.** Riot's live API doesn't list the enemy's gold. The live version needs item
   value instead of total gold, and the model must be trained on that same quantity.
4. **Patch changes.** Values must be recomputed when objectives change.
