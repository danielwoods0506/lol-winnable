# lol-winnable

**How winnable is this League of Legends game?** This project puts everything on the map on one
scale, gold: what two dragons, a dragon soul or a late-game draft are worth, measured from
23,218 ranked games rather than guessed.

![Game report: Red is behind on the scoreboard but ahead once dragons and draft are counted](docs/report.png)

*A real game from the [report](#report-on-one-game): Red trails in gold but is already the favourite.*

![Gold value of two dragons and three grubs over the game](results/exchange.png)

## First findings

| Question | Answer (95% interval) |
|---|---|
| Two dragons or three void grubs, at 13–15 min? | **Two dragons.** They are worth 1.2k gold (1.0–1.3k); three grubs 0.2k (0.1–0.3k) |
| What is one elemental dragon worth? | 0.5–0.75k, depending on the minute |
| What is a dragon soul worth at 25–29 min? | **4.4k** (3.8–5.0k) for all four dragons, about 2k of it from the 4th |
| Can a better late-game draft make up for that? | **Rarely on its own.** At 25 min the draft gap is above 2k in 16% of games and above 4k in 0.4% |

All values above are *on top of* the gold and usual XP an objective has already paid out. A tower,
for example, shows almost no extra value because its worth is already in the gold lead.

### What is it worth to take it now?

Everything included: the payout, the buff and what follows from it.

| Objective | Worth in gold (95% interval) | Paid out at once |
|---|---|---|
| Three void grubs, 6–12 min | 0.3k (0.2–0.3k) | |
| Dragon, 10–14 min | 0.7k (0.7–0.8k) | |
| Dragon, 20–24 min (not the soul) | 1.7k (1.5–1.9k) | |
| **Baron**, 25–29 min | **3.0k** (2.6–3.3k) | 0.7k gold, 3.3k XP |
| **Dragon soul**, 25–29 min | **3.7k** (3.1–4.3k) | |
| **Elder**, 28–44 min | **4.6k** (3.7–5.6k) | 0.8k gold, 3.5k XP |

These are upper estimates: the fight that made the objective possible often falls in the same
minute. All windows: [taking.csv](results/taking.csv).

**Every layer improves predictions on unseen games** (10-fold cross-validation, at 20 min):

| Model | Log loss | AUC |
|---|---|---|
| Gold lead only | 0.455 | 0.866 |
| + XP | 0.451 | 0.868 |
| + objectives | 0.440 | 0.876 |
| + champions | **0.424** | **0.885** |

**The hardest test: 11,569 games collected after the model was built.** The version trained on the
first 11,649 games was scored on them before they were used for anything. Its chances were off by
less than 1 percentage point on average at every stage of the game, the draft part still helped,
and the power curves held up as well as in cross-validation ([details](docs/design.md)).

Objectives and champions also help when the model is
trained on NA and tested on KR, or the reverse ([transfer](results/transfer.csv)). The two
servers share no players, so the champion effect is not just a few strong one-tricks.

## Is a deficit still winnable?

About a third of these games end in a surrender, which is recorded as a loss even though nobody
knows how the game would have ended. Correcting for that changes less than expected:

| Behind at 15 min | Surrenders as losses | Surrendered games dropped | **If played on** (95% interval) |
|---|---|---|---|
| 2–3k | 25% | 28% | **25%** (24–27%) |
| 3–4k | 19% | 23% | **20%** (18–21%) |
| 5–6k | 9% | 13% | **10%** (8–12%) |
| 8k+ | 1% | 4% | **4%** (2–6%) |

Simply dropping surrendered games is the bigger mistake, because it keeps the more hopeful ones. The
estimate treats a surrender as a game that stopped being observed and lets similar games that
were played out stand in for it ([method](docs/design.md), [all deficits](results/winnability.csv)).

## How it works

```mermaid
flowchart LR
    A["lol-match-pipeline<br/>Parquet tables, NA + KR"] --> B["Schema check"]
    B --> C["Game state per minute<br/>gold, XP, dragons, soul, grubs, draft"]
    C --> D["Exchange rates<br/>objective effect ÷ 1k gold effect"]
    C --> E["Champion values<br/>shrunken, per minute"]
    D --> F["Checks on unseen games<br/>and the other server"]
    E --> F
```

Data collection lives in [lol-match-pipeline](https://github.com/danielwoods0506/lol-match-pipeline);
this repo only reads its output. Definitions and reasoning: [docs/design.md](docs/design.md).

## Search a player

![Five games compared: win chance over each game, at 15 minutes, and the low or high point](docs/web.png)

*Five collected KR games as a sample; a real search also shows KDA and date.*

```bash
pip install -e ".[fetch]"
winnable-web          # opens http://localhost:8765 (on Windows, double-click winnable-web.cmd)
```

Enter a Riot ID to compare that player's last 5, 10 or 20 ranked games: how the win chance moved
in each, where it stood at 15 minutes, and how close a win came to being lost or a loss to being
won. Select a game for the full report. Recent searches are one click away, in English or Korean.

It runs only on your computer and needs `RIOT_API_KEY` in a `.env` file here or in a
`lol-match-pipeline` folder next to this one. After replacing an expired key, just search again.

## Report on one game

```bash
pip install -e ".[fetch]"
winnable-report --riot-id "Name#NA1" --open                           # your last 5 ranked games
winnable-report NA1_1234567890 --fetch                                # any Ranked Solo/Duo game
winnable-report KR_8494661895 --data-dir ../lol-match-pipeline/data   # a collected game
```

The first command also compares the games side by side. It writes one self-contained `report.html`: win chance at every minute, the gold ledger behind
it, turning points and the value of each champion. Add `--lang ko` for Korean, and
`--server kr` or `euw` for accounts outside NA. The first two need `RIOT_API_KEY` in a `.env` file
in this folder or in a `lol-match-pipeline` folder next to it; they reuse that project's client
and parsers.

The ledger holds gold, XP, dragons, soul, inhibitors, Baron, draft and map side. Grubs, Herald,
towers and Elder were tested and left out because they did not improve predictions on unseen
games ([tests](results/term_tests.csv)). The chances are calibrated at every stage of the game
([table](results/report_calibration.csv)).

## Draft lab

![Draft lab: ten picks with a power curve for each champion](docs/draft.png)

```bash
winnable-draft --open                                  # pick champions in the page
winnable-draft --blue "Yorick, Wukong, Viktor, Kai'Sa, Leona" \
               --red "Garen, Nocturne, Yasuo, Draven, Pyke" --open
```

Pick ten champions and see what the draft alone says. Each number comes with how well it held up
on unseen games ([tests](results/draft_tests.csv)):

| What it shows | Does it hold up? |
|---|---|
| Win chance before the game | **Barely.** AUC 0.54, and 80% of real drafts land between 45% and 55% |
| Win chance if the game is even at 15–30 min | **Yes.** The right size on unseen games ([calibration](results/draft_calibration.csv)) |
| Power curves: when each champion is strong | **Yes.** Curves from one server predict the other ([tests](results/power_tests.csv)) |
| AD/AP split, damage, durability, crowd control, healing | **Not proven.** Shown for information, not scored |

A power curve measures how much more a champion's team gains in the next 4 minutes than other
teams in the same position. It finds Kassadin strong from 10 min, Kayle and Bel'Veth from 15, and
Lee Sin and Lucian fading after the early game ([all curves](results/power_curves.csv)).

Teams with under 25% AP did win less (46.5%, 95% interval 44.1–48.9%, against 51.1% for an even
split), but adding it to the champions themselves did not improve predictions.

**What would improve champion values?** Lanes helped a little and are now in the model. Lane
matchups did not, even after doubling the data: there are 14,547 different ones and half were
seen at most twice. Doubling the games did sharpen the curves: NA and KR, fitted apart, now agree
better on how each champion changes from early to late (correlation 0.66, up from 0.55). More games
would still help, but less each time: the gain from champions is 9.5 with a quarter of the data,
13.4 with half and 16.4 with all of it (log loss x 1000, at 20 min).

## Run the analysis

```bash
pip install -e ".[dev,charts]"
winnable-analyze --data-dir ../lol-match-pipeline/data   # about 5 minutes
pytest
```

## Limitations

- **Association, not proof of cause.** The model holds gold, XP and other objectives equal, but
  teams that take dragons may also be better in ways it can't see.
- **Elder is rare** (about 1,200 in this data), so its value is a wide range.
- **Surrenders count as losses in the exchange table and draft values.** The section above
  suggests the effect is small. Its correction assumes the game state captures why teams give up;
  if teams that play on are more hopeful in ways the data can't show, the true rate is lower.
- **Draft value is a sum of single champions**, with no synergies or counters, and it is shrunk
  toward zero. Before about 13 minutes it is overstated (it should be about 15% smaller).
- **Power curves measure the whole team's gains**, so a duelist who wins lane but not the game can
  look weak. They are rough for rarely picked champions.
- Two patches only (26.23–26.24).
## Roadmap

1. ~~Gold exchange table~~ and first champion values
2. ~~Surrender bias, Baron and Elder~~
3. ~~Post-game report~~
4. ~~Draft lab with power curves~~
5. Live view during a game, from Riot's Live Client Data API

---
lol-winnable isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games
or anyone officially involved in producing or managing Riot Games properties. Riot Games and all
associated properties are trademarks or registered trademarks of Riot Games, Inc.
