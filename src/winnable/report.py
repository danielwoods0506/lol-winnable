"""winnable-report: one finished game as an interactive page.

    winnable-report --riot-id "Name#NA1"   # your latest ranked games, from the Riot API
    winnable-report NA1_123 --fetch        # any ranked game by its ID, from the Riot API
    winnable-report NA1_123 KR_456 --data-dir ../lol-match-pipeline/data   # collected games

With --riot-id and match IDs, those games are shown from that player's side.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import pandas as pd

from winnable.data import load
from winnable.features import LANES, draft_matrix, game_states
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


def game_data(match_id: str, tables: dict[str, pd.DataFrame], model: WinModel,
              you: dict | None = None) -> dict:
    one = {name: t[t.match_id == match_id] for name, t in tables.items()}
    if one["fact_match"].empty:
        raise LookupError(f"{match_id} is not in the data (or is a remake / was left early)")
    match = one["fact_match"].iloc[0]
    states = game_states(one)
    states = states[states.minute >= FIRST_MINUTE]
    if len(states) < 2:
        raise ValueError(f"{match_id} is too short to report on")
    champions = draft_matrix(one).iloc[0]
    ledger = model.ledger(states, champions)

    drafts = {}
    weights = [model.at(m)[0] for m in ledger.minute]
    for team, g in one["fact_participant"].groupby("team_id"):
        lane_order = g.team_position.map({lane: i for i, lane in enumerate(LANES)})
        values = []
        for p in g.iloc[lane_order.argsort(kind="stable")].itertuples():
            name, lane = p.champion_name, f"{p.champion_name}|{p.team_position}"
            known = name in model.names
            values.append({"name": name, "k": [
                round(float((w[name] + w.get(lane, 0)) / w["gold"]), 3) for w in weights]
                if known else None})
        drafts[str(team)] = values
    items = [c for c in ledger if c not in ("minute", "lead_k", "blue_win")]
    return {"id": match_id, "server": match.server, "tier_group": match.tier_group,
            "winner": int(match.winning_team_id), "seconds": int(match.game_duration_s),
            "surrender": bool(match.ended_in_surrender), "you": you,
            "minutes": ledger.minute.astype(int).tolist(),
            "blue_win": ledger.blue_win.round(4).tolist(),
            "lead_k": ledger.lead_k.round(3).tolist(),
            "items": {c: ledger[c].round(3).tolist() for c in items},
            "drafts": drafts, "events": events(one["fact_team_minute"]),
            "turning_points": turning_points(ledger)}


def render(games: list[dict], lang: str = "en", search: dict | None = None) -> str:
    """The page. `search` adds the search bar of winnable-web."""
    data = json.dumps({"lang": lang, "games": games, "search": search},
                      separators=(",", ":"), allow_nan=False)
    # "<" can't end the script element early if it never appears in the data
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data.replace("<", "\\u003c"))


def default_model() -> Path:
    return Path(__file__).resolve().parents[2] / "results" / "model.json"


def fetched_reports(args: argparse.Namespace, model: WinModel) -> list[dict]:
    from winnable.fetch import fetch_games

    found, skipped = fetch_games(args.match_ids, args.riot_id, args.server, args.count)
    games = []
    for match_id, tables, you in found:
        try:
            games.append(game_data(match_id, tables, model, you))
        except ValueError as why:
            skipped.append(str(why))
    for line in skipped:
        print(f"Skipped {line}")
    return games


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("match_ids", nargs="*")
    parser.add_argument("--riot-id", help='"Name#TAG": report on this player\'s latest games')
    parser.add_argument("--count", type=int, default=5, help="how many with --riot-id (default 5)")
    parser.add_argument("--server", choices=("na", "kr", "euw"), default="na",
                        help="where the --riot-id account plays (default na)")
    parser.add_argument("--fetch", action="store_true", help="download from the Riot API")
    parser.add_argument("--data-dir", type=Path, help="the data/ folder of lol-match-pipeline")
    parser.add_argument("--servers", nargs="+", default=["na", "kr"], help="to read in --data-dir")
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--lang", choices=("en", "ko"), default="en")
    parser.add_argument("--out", type=Path, default=Path("report.html"))
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)
    online = args.fetch or args.riot_id
    if bool(online) == bool(args.data_dir):
        parser.error("choose --riot-id or --fetch (Riot API), or --data-dir (collected games)")
    if not args.match_ids and not args.riot_id:
        parser.error("give match IDs, or --riot-id")

    model = WinModel.read(args.model)
    if online:
        try:
            games = fetched_reports(args, model)
        except ModuleNotFoundError as e:
            sys.exit(f'{e.name} is missing. Run: pip install -e ".[fetch]"')
        except (RuntimeError, LookupError, ValueError) as e:  # bad key, unknown player or ID
            sys.exit(f"{type(e).__name__}: {e}")
    else:
        tables = load(args.data_dir, args.servers)
        games = [game_data(m, tables, model) for m in args.match_ids]
    if not games:
        sys.exit("No game to report on.")
    args.out.write_text(render(games, args.lang), encoding="utf-8")
    print(f"Wrote {args.out} ({len(games)} game{'s' if len(games) > 1 else ''})")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())


if __name__ == "__main__":
    main()
