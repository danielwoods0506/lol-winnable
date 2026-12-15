"""winnable-report: one finished game as an interactive page.

    winnable-report NA1_123 KR_456 --data-dir ../lol-match-pipeline/data
    winnable-report NA1_123 --fetch        # any ranked game, straight from the Riot API

Fetching reuses the client and parsers of lol-match-pipeline (pip install -e ".[fetch]").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from winnable.data import REQUIRED, load
from winnable.features import champion_matrix, game_states
from winnable.model import WinModel

FIRST_MINUTE = 5
TEMPLATE = Path(__file__).with_name("report.html")
COUNTED = {"kills": "kill", "towers_destroyed": "tower", "inhibitors_destroyed": "inhibitor",
           "grubs": "grub", "heralds": "herald", "barons": "baron"}


def events(minutes: pd.DataFrame) -> list[dict]:
    """What each team took between frames: {minute (of the frame after), team, what, n}."""
    out, dragons, soul = [], {100: 0, 200: 0}, False
    frames = minutes.sort_values(["frame_index", "team_id"])
    before = {team: dict.fromkeys([*COUNTED, "dragons"], 0) for team in (100, 200)}
    for index, pair in frames.groupby("frame_index"):
        minute = pair.minute.iloc[0]
        minute = int(index) if pd.isna(minute) else int(minute)
        for row in pair.to_dict("records"):
            team = row["team_id"]
            for column, what in COUNTED.items():
                n = int(row[column] - before[team][column])
                if n > 0:
                    out.append({"minute": minute, "team": team, "what": what, "n": n})
                before[team][column] = row[column]
            for _ in range(int(row["dragons"] - before[team]["dragons"])):
                dragons[team] += 1
                what = "elder" if soul else "soul" if dragons[team] == 4 else "dragon"
                soul = soul or what == "soul"
                out.append({"minute": minute, "team": team, "what": what, "n": 1})
            before[team]["dragons"] = row["dragons"]
    return out


def turning_points(ledger: pd.DataFrame, count: int = 3, smallest: float = 0.05) -> list[dict]:
    """The biggest one-minute moves in blue's chances; neighbouring moves one way are merged."""
    minute, p = ledger.minute.to_numpy(), ledger.blue_win.to_numpy()
    moves = []
    for i in range(1, len(p)):
        change = p[i] - p[i - 1]
        last = moves[-1] if moves else None
        if abs(change) < smallest:
            continue
        if last and last["to"] == minute[i - 1] and (last["change"] > 0) == (change > 0):
            last["to"], last["change"] = int(minute[i]), last["change"] + change
        else:
            moves.append({"from": int(minute[i - 1]), "to": int(minute[i]), "change": change})
    top = sorted(moves, key=lambda m: -abs(m["change"]))[:count]
    return sorted(({**m, "change": round(float(m["change"]), 3)} for m in top),
                  key=lambda m: m["from"])


def game_data(match_id: str, tables: dict[str, pd.DataFrame], model: WinModel) -> dict:
    one = {name: t[t.match_id == match_id] for name, t in tables.items()}
    if one["fact_match"].empty:
        raise LookupError(f"{match_id} is not in the data (or is a remake / was left early)")
    match = one["fact_match"].iloc[0]
    states = game_states(one)
    states = states[states.minute >= FIRST_MINUTE]
    if len(states) < 2:
        raise ValueError(f"{match_id} is too short to report on")
    champions = champion_matrix(one).iloc[0]
    ledger = model.ledger(states, champions)

    drafts = {}
    for team, g in one["fact_participant"].groupby("team_id"):
        values = []
        for name in g.champion_name:
            per_minute = [model.at(m)[0] for m in ledger.minute] if name in model.names else None
            values.append({"name": name, "k": [round(float(w[name] / w["gold"]), 3)
                                               for w in per_minute] if per_minute else None})
        drafts[str(team)] = values
    items = [c for c in ledger if c not in ("minute", "lead_k", "blue_win")]
    return {"id": match_id, "server": match.server, "tier_group": match.tier_group,
            "winner": int(match.winning_team_id), "seconds": int(match.game_duration_s),
            "surrender": bool(match.ended_in_surrender),
            "minutes": ledger.minute.astype(int).tolist(),
            "blue_win": ledger.blue_win.round(4).tolist(),
            "lead_k": ledger.lead_k.round(3).tolist(),
            "items": {c: ledger[c].round(3).tolist() for c in items},
            "drafts": drafts, "events": events(one["fact_team_minute"]),
            "turning_points": turning_points(ledger)}


def render(games: list[dict], lang: str = "en") -> str:
    data = json.dumps({"lang": lang, "games": games}, separators=(",", ":"), allow_nan=False)
    # "<" can't end the script element early if it never appears in the data
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data.replace("<", "\\u003c"))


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


def fetch_tables(match_ids: list[str]) -> dict[str, pd.DataFrame]:
    from lolpipe.config import SERVERS, load_settings
    from lolpipe.ingest.riot_client import RiotClient

    parts = []
    for match_id in match_ids:
        prefix = match_id.split("_")[0].lower()
        server = next((s for s, (platform, _) in SERVERS.items() if platform == prefix), None)
        if server is None:
            raise LookupError(f"unknown server in {match_id}; known: {', '.join(SERVERS)}")
        settings = load_settings(server=server)
        client = RiotClient(settings.riot_api_key, settings.platform, settings.region)
        match = client.match(match_id)
        if match["info"].get("queueId") != 420:
            raise ValueError(f"{match_id} is not Ranked Solo/Duo, the only queue the model knows")
        parts.append(tables_from_raw(match, client.timeline(match_id), server))
    return {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in REQUIRED}


def default_model() -> Path:
    return Path(__file__).resolve().parents[2] / "results" / "model.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("match_ids", nargs="+")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="the data/ folder of lol-match-pipeline")
    source.add_argument("--fetch", action="store_true", help="download from the Riot API")
    parser.add_argument("--servers", nargs="+", default=["na", "kr"])
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--lang", choices=("en", "ko"), default="en")
    parser.add_argument("--out", type=Path, default=Path("report.html"))
    args = parser.parse_args()
    tables = fetch_tables(args.match_ids) if args.fetch else load(args.data_dir, args.servers)
    model = WinModel.read(args.model)
    games = [game_data(m, tables, model) for m in args.match_ids]
    args.out.write_text(render(games, args.lang), encoding="utf-8")
    print(f"Wrote {args.out} ({len(games)} game{'s' if len(games) > 1 else ''})")


if __name__ == "__main__":
    main()
