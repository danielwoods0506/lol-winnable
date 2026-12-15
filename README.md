# lol-winnable

**How winnable is this League of Legends game?** This project puts everything on the map on one
scale, gold: what two dragons, a dragon soul or a late-game draft are worth, measured from
11,649 ranked games rather than guessed.

![Gold value of two dragons and three grubs over the game](results/exchange.png)

## First findings

| Question | Answer (95% interval) |
|---|---|
| Two dragons or three void grubs, at 13–15 min? | **Two dragons.** They are worth 1.2k gold (1.0–1.4k); three grubs 0.2k (0.1–0.3k) |
| What is one elemental dragon worth? | 0.5–0.75k, depending on the minute |
| What is a dragon soul worth at 25–29 min? | **4.2k** (3.4–5.0k) for all four dragons, about 2k of it from the 4th |
| Can a better late-game draft make up for that? | **Rarely on its own.** At 25 min the draft gap is above 2k in 14% of games and above 4k in 0.2% |

All values are *on top of* the gold and usual XP an objective has already paid out. A tower, for
example, shows almost no extra value because its worth is already in the gold lead.

**Every layer improves predictions on unseen games** (10-fold cross-validation, at 20 min):

| Model | Log loss | AUC |
|---|---|---|
| Gold lead only | 0.457 | 0.865 |
| + XP | 0.453 | 0.868 |
| + objectives | 0.441 | 0.875 |
| + champions | **0.429** | **0.882** |

The probabilities are honest too: games given a 35% chance were won 35% of the time
([calibration](results/calibration.csv)). Objectives and champions also help when the model is
trained on NA and tested on KR, or the reverse ([transfer](results/transfer.csv)). The two
servers share no players, so the champion effect is not just a few strong one-tricks. At 10 and
30 minutes the champion gain is smaller, and from NA to KR it is not statistically clear.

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

## Run it

```bash
pip install -e ".[dev,charts]"
winnable-analyze --data-dir ../lol-match-pipeline/data
pytest
```

## Limitations

- **Association, not proof of cause.** The model holds gold, XP and other objectives equal, but
  teams that take dragons may also be better in ways it can't see.
- **Baron and Elder are unresolved.** Baron shows almost no value beyond its gold and XP, which
  probably says more about minute-level data and who gets to take it than about Baron. Elder has
  too few games.
- **Surrenders count as losses**, so a game that was given up looks less winnable than it was.
- **Draft value is a sum of single champions**, with no synergies or counters, and it is shrunk
  toward zero, so real draft gaps may be somewhat larger.
- Two patches only (26.23–26.24).

## Roadmap

1. ~~Gold exchange table~~ and first champion values
2. Surrender bias, Baron from event-level data, more games for champion power curves
3. Post-game view: winnability minute by minute, with turning points
4. Live view during a game, from Riot's Live Client Data API

---
lol-winnable isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games
or anyone officially involved in producing or managing Riot Games properties. Riot Games and all
associated properties are trademarks or registered trademarks of Riot Games, Inc.
