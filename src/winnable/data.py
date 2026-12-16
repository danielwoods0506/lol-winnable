"""Read the Parquet tables produced by lol-match-pipeline, and check the columns we rely on."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COUNTERS = ("total_gold", "total_xp", "kills", "towers_destroyed", "inhibitors_destroyed",
            "dragons", "heralds", "grubs", "barons")
REQUIRED = {
    "fact_match": ("match_id", "tier_group", "patch", "game_duration_s", "winning_team_id",
                   "is_remake", "surrender_before_15", "ended_in_surrender"),
    "fact_team_minute": ("match_id", "team_id", "frame_index", "minute", *COUNTERS),
    "fact_participant": ("match_id", "team_id", "champion_name", "team_position"),
}


class SchemaError(ValueError):
    """The upstream tables no longer have the columns this project needs."""


def server_dir(data_dir: Path, server: str) -> Path:
    """Same layout as lol-match-pipeline: NA in data/, other servers in data/<server>/."""
    return (data_dir if server == "na" else data_dir / server) / "processed"


def read_table(processed: Path, name: str) -> pd.DataFrame:
    path = processed / f"{name}.parquet"
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED[name] if c not in df.columns]
    if missing:
        raise SchemaError(f"{path} is missing columns: {', '.join(missing)}")
    return df[list(REQUIRED[name])]


def load(data_dir: Path, servers: list[str]) -> dict[str, pd.DataFrame]:
    """All tables for the given servers, without remakes, games a team left before 15:00, and games
    stopped without a winner (by anti-cheat)."""
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in REQUIRED}
    for server in servers:
        for name in REQUIRED:
            parts[name].append(
                read_table(server_dir(data_dir, server), name).assign(server=server))
    tables = {name: pd.concat(dfs, ignore_index=True) for name, dfs in parts.items()}
    match = tables["fact_match"]
    match = match[~match.is_remake & ~match.surrender_before_15
                  & match.winning_team_id.isin([100, 200])].reset_index(drop=True)
    if match.match_id.duplicated().any():
        raise ValueError("duplicate match_id across servers")
    tables["fact_match"] = match
    for name in ("fact_team_minute", "fact_participant"):
        t = tables[name]
        tables[name] = t[t.match_id.isin(match.match_id)].reset_index(drop=True)
    return tables
