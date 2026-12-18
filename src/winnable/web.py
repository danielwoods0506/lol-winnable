"""winnable-web: search a player in the browser and compare their latest ranked games.

    winnable-web                                  # opens http://localhost:8765
    winnable-web --riot-id "Name#NA1" --lang ko   # opens on that player's games

Runs on this computer only, with the Riot API key from .env. The key never reaches the page. It is
read again for every search, so a new key works without a restart.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from collections.abc import Callable
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from winnable.fetch import env_file, fetch_game, recent_games, riot_client, server_of
from winnable.model import WinModel
from winnable.report import default_model, game_data, render

PORT = 8765
SERVERS = ("na", "kr", "euw")
COUNTS = (5, 10, 20)
LANGS = ("en", "ko")


class Games:
    """Searches players. Finished games don't change, so each is downloaded once per run."""

    def __init__(self, model: WinModel, client_for: Callable = riot_client):
        self.model, self.client_for = model, client_for
        self.clients: dict = {}
        self.known: dict[tuple[str, str], dict | None] = {}
        self.lock = threading.Lock()  # the client and its rate limiter serve one search at a time

    def client(self, server: str):
        if path := env_file():
            from dotenv import load_dotenv

            load_dotenv(path, override=True)
        use = (server, os.getenv("RIOT_API_KEY"))
        if use not in self.clients:
            self.clients[use] = self.client_for(server)
        return self.clients[use]

    def search(self, riot_id: str, server: str, count: int) -> tuple[list[dict], int]:
        """(games from the player's side, newest first; how many could not be reported)."""
        from lolpipe.ingest.riot_client import RiotNotFound

        with self.lock:
            client = self.client(server)
            puuid, ids = recent_games(client, riot_id, count)
            for match_id in ids:
                if (puuid, match_id) in self.known:
                    continue
                try:
                    tables, you = fetch_game(client, match_id, server_of(match_id), puuid)
                    game = game_data(match_id, tables, self.model, you)
                except (ValueError, LookupError, RiotNotFound):  # a remake, too short, or removed
                    game = None
                self.known[puuid, match_id] = game
            found = [self.known[puuid, match_id] for match_id in ids]
        return [g for g in found if g], sum(g is None for g in found)


def problem(error: Exception) -> str:
    """Which message the page shows."""
    from lolpipe.ingest.riot_client import RiotAuthError, RiotNotFound
    from requests import RequestException

    if isinstance(error, RiotNotFound):
        return "unknown"
    if isinstance(error, RiotAuthError) or "RIOT_API_KEY" in str(error):
        return "key"
    if isinstance(error, RequestException):
        return "network"
    return "format" if isinstance(error, ValueError) else "other"


def page(games: Games, query: dict[str, str], lang: str) -> str:
    riot_id = query.get("riot_id", "").strip()
    server = query.get("server") if query.get("server") in SERVERS else SERVERS[0]
    count = int(query["count"]) if query.get("count") in map(str, COUNTS) else COUNTS[0]
    search = {"riot_id": riot_id, "server": server, "count": count,
              "servers": SERVERS, "counts": COUNTS, "skipped": 0, "problem": None, "env": None}
    found: list[dict] = []
    if riot_id:
        try:
            found, search["skipped"] = games.search(riot_id, server, count)
            search["problem"] = None if found else "empty"
        except Exception as error:  # a failed search must not stop the server
            search["problem"] = problem(error)
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
            if search["problem"] == "key":
                search["env"] = str(env_file() or "")
    return render(found, lang, search)


class Handler(BaseHTTPRequestHandler):
    games: Games
    lang: str | None = None

    def do_GET(self) -> None:
        # only this computer's own address: another site can't point its name here and read pages
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("localhost", "127.0.0.1"):
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path != "/":
            return self.send_error(404)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = page(self.games, query, self.language(query)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")  # the address holds the player's name
        if query.get("lang") in LANGS:
            self.send_header("Set-Cookie", f"lang={query['lang']}; Max-Age=31536000; SameSite=Lax")
        self.end_headers()
        self.wfile.write(body)

    def language(self, query: dict[str, str]) -> str:
        """The page's own choice, then --lang, then what the browser asks for."""
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get("lang")
        wanted = self.headers.get("Accept-Language", "")[:2].lower()
        choices = (query.get("lang"), cookie and cookie.value, self.lang, wanted)
        return next((c for c in choices if c in LANGS), "en")

    def log_message(self, *args) -> None:
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share the port
    daemon_threads = True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--riot-id", help='"Name#TAG" to open with')
    parser.add_argument("--server", choices=SERVERS, default=SERVERS[0])
    parser.add_argument("--lang", choices=LANGS, help="default: the browser's language")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = parser.parse_args(argv)
    try:
        import lolpipe  # noqa: F401
    except ModuleNotFoundError as e:
        sys.exit(f'{e.name} is missing. Run: pip install -e ".[fetch]"')

    query = {"riot_id": args.riot_id, "server": args.server} if args.riot_id else {}
    if args.lang:
        query["lang"] = args.lang
    address = f"http://localhost:{args.port}/" + (f"?{urlencode(query)}" if query else "")
    handler = type("Handler", (Handler,), {"games": Games(WinModel.read(args.model)),
                                           "lang": args.lang})
    try:
        server = Server(("127.0.0.1", args.port), handler)
    except OSError:
        print(f"Port {args.port} is in use, probably by winnable-web itself. Opening {address}")
        if not args.no_open:
            webbrowser.open(address)
        return
    print(f"Ready at {address}\nKeep this window open. Ctrl+C stops it.")
    if not args.no_open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
