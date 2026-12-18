"""Finished games straight from the Riot API, for the report.

The client, rate limiter and parsers are lol-match-pipeline's (pip install -e ".[fetch]"). Only
the key lookup is done here: an installed lolpipe would search next to its own files, not in the
folder the command is run from.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from winnable.data import REQUIRED

RANKED_SOLO = 420


def env_file(start: Path | None = None) -> Path | None:
    """.env in the current folder or one above it, or in a lol-match-pipeline folder beside it."""
    start = (start or Path.cwd()).resolve()
    places = [start, *start.parents, start.parent / "lol-match-pipeline",
              Path.home() / "lol-match-pipeline"]
    return next((p / ".env" for p in places if (p / ".env").is_file()), None)


def riot_client(server: str):
    from dotenv import load_dotenv
    from lolpipe.config import load_settings
    from lolpipe.ingest.riot_client import RiotClient

    if path := env_file():
        load_dotenv(path)
    s = load_settings(server=server)
    return RiotClient(s.riot_api_key, s.platform, s.region)


def server_of(match_id: str) -> str:
    from lolpipe.config import SERVERS

    prefix = match_id.split("_")[0].lower()
    for server, (platform, _) in SERVERS.items():
        if platform == prefix:
            return server
    raise LookupError(f"unknown server in {match_id}; known: {', '.join(SERVERS)}")


def recent_games(client, riot_id: str, count: int) -> tuple[str, list[str]]:
    """(puuid, newest Ranked Solo/Duo match ids) for a Riot ID such as "Name#NA1"."""
    # names copied from the League client can carry invisible text-direction marks
    cleaned = re.sub("[\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "", riot_id)
    name, tag = (part.strip() for part in cleaned.rpartition("#")[::2])
    if not name or not tag:
        raise ValueError(f'a Riot ID looks like "Name#TAG", not "{riot_id}"')
    path = f"/riot/account/v1/accounts/by-riot-id/{quote(name, safe='')}/{quote(tag, safe='')}"
    puuid = client._get(client.region_host, path)["puuid"]
    return puuid, client.match_ids(puuid, count=count)


def tables_from_raw(match: dict, timeline: dict, server: str) -> dict[str, pd.DataFrame]:
    """The tables this project reads, for one raw match, using lol-match-pipeline's parsers."""
    from lolpipe.transform.parse import parse_match, parse_timeline

    row, participants = parse_match(match, tier_group="unknown")
    team_of = {p["participant_id"]: p["team_id"] for p in participants}
    raw = {"fact_match": pd.DataFrame([row]), "fact_participant": pd.DataFrame(participants),
           "fact_team_minute": pd.DataFrame(parse_timeline(timeline, team_of))}
    tables = {name: t[list(REQUIRED[name])].assign(server=server) for name, t in raw.items()}
    tables["fact_team_minute"]["minute"] = tables["fact_team_minute"].minute.astype(float)
    return tables


def fetch_game(client, match_id: str, server: str,
               puuid: str | None = None) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """(tables, the player's own side of it). Raises ValueError if it can't be reported."""
    match = client.match(match_id)
    if match["info"].get("queueId") != RANKED_SOLO:
        raise ValueError("not Ranked Solo/Duo, the only queue the model knows")
    you = next(({"team": p["teamId"], "champion": p["championName"],
                 "kda": [p.get(k) for k in ("kills", "deaths", "assists")],
                 "start": match["info"].get("gameStartTimestamp")}
                for p in match["info"]["participants"] if puuid and p.get("puuid") == puuid), None)
    tables = tables_from_raw(match, client.timeline(match_id), server)
    if tables["fact_match"].is_remake.iloc[0]:
        raise ValueError("a remake")
    return tables, you


def fetch_games(match_ids: list[str], riot_id: str | None = None, server: str = "na",
                count: int = 5, client_for: Callable = riot_client,
                ) -> tuple[list[tuple[str, dict, dict | None]], list[str]]:
    """([(match id, tables, you)], [why a game was skipped]), newest first for a Riot ID."""
    clients: dict = {}
    puuid = None
    ids = list(match_ids)
    if riot_id:
        clients[server] = client_for(server)
        puuid, recent = recent_games(clients[server], riot_id, count)
        ids = ids or recent
    games, skipped = [], []
    for match_id in ids:
        where = server_of(match_id)
        if where not in clients:
            clients[where] = client_for(where)
        try:
            games.append((match_id, *fetch_game(clients[where], match_id, where, puuid)))
        except ValueError as why:
            skipped.append(f"{match_id}: {why}")
    return games, skipped
