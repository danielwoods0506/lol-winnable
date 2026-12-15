# Project context for Claude

"How winnable is this game": expresses everything on the map as gold-equivalent value.

- Definitions and decisions: `docs/design.md`. Read it before changing a model; update it when a decision changes.
- Reply to the owner in Korean. Code, comments, commit messages, README and docs are in English.
- Python 3.11+, `src/` layout, package `winnable`. Lint with `ruff`, test with `pytest`.
- Work on a feature branch and open a pull request; don't push to `main` directly.
- Match data comes from the sibling repo `lol-match-pipeline` (read-only Parquet). Don't copy its
  collector here: extend it there. Never commit match data or secrets.
- Every new term must beat the simpler model out of sample before it goes in the product.
