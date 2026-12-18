import http.client
import json
import threading

import pytest
from test_fetch import FakeClient

pytest.importorskip("lolpipe")

from lolpipe.ingest.riot_client import RiotAuthError, RiotNotFound  # noqa: E402

from winnable.model import WinModel  # noqa: E402
from winnable.report import default_model  # noqa: E402
from winnable.web import Games, Handler, Server, page  # noqa: E402


@pytest.fixture
def model():
    return WinModel.read(default_model())


@pytest.fixture(autouse=True)
def no_key_file(monkeypatch):
    monkeypatch.setattr("winnable.web.env_file", lambda: None)
    monkeypatch.setenv("RIOT_API_KEY", "one")


def data_of(html: str) -> dict:
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


def test_search_shows_the_players_games_and_counts_the_rest(model):
    games = Games(model, lambda server: FakeClient(queue={"NA1_2": 450}))
    data = data_of(page(games, {"riot_id": "Name#NA1", "server": "na", "count": "5"}, "ko"))
    assert [g["id"] for g in data["games"]] == ["NA1_3", "NA1_1"]
    assert data["games"][0]["you"]["champion"] == "Zed"
    assert data["search"]["skipped"] == 1 and data["search"]["problem"] is None


def test_a_game_is_downloaded_once(model):
    client, asked = FakeClient(), []
    download = client.match
    client.match = lambda match_id: asked.append(match_id) or download(match_id)
    games = Games(model, lambda server: client)
    assert games.search("Name#NA1", "na", 3) == games.search("Name#NA1", "na", 3)
    assert asked == ["NA1_3", "NA1_2", "NA1_1"]


def test_a_new_key_is_used_without_a_restart(model, monkeypatch, tmp_path):
    env = tmp_path / ".env"
    monkeypatch.setattr("winnable.web.env_file", lambda: env)
    made = []
    games = Games(model, lambda server: made.append(server) or FakeClient())
    for key in ("old", "old", "new"):
        env.write_text(f"RIOT_API_KEY={key}")
        games.search("Name#NA1", "na", 1)
    assert len(made) == 2


@pytest.mark.parametrize("error, shown", [
    (RiotAuthError("expired"), "key"), (RuntimeError("RIOT_API_KEY is not set."), "key"),
    (RiotNotFound("/x"), "unknown"), (KeyError("puuid"), "other"),
])
def test_a_failed_search_is_explained_on_the_page(model, error, shown):
    def fail(server):
        raise error

    data = data_of(page(Games(model, fail), {"riot_id": "Name#NA1"}, "en"))
    assert data["search"]["problem"] == shown and data["games"] == []


def test_a_name_without_a_tag_and_odd_options_are_handled(model):
    data = data_of(page(Games(model, lambda server: FakeClient()),
                        {"riot_id": "Name", "server": "x", "count": "999"}, "en"))
    assert data["search"]["problem"] == "format"
    assert (data["search"]["server"], data["search"]["count"]) == ("na", 5)


def test_server_answers_only_to_its_own_address(model):
    handler = type("H", (Handler,), {"games": Games(model, lambda server: FakeClient())})
    server = Server(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", path, headers=headers)
        answer = connection.getresponse()
        return answer, answer.read().decode()

    try:
        answer, html = get("/?riot_id=Name%23NA1&lang=ko")
        assert answer.status == 200 and len(data_of(html)["games"]) == 3
        assert "lang=ko" in answer.headers["Set-Cookie"]
        assert data_of(get("/", Cookie="lang=ko")[1])["lang"] == "ko"
        assert data_of(get("/", **{"Accept-Language": "ko-KR,ko"})[1])["lang"] == "ko"
        assert get("/.env")[0].status == 404
        assert get("/", Host="evil.example:8765")[0].status == 403
    finally:
        server.shutdown()
        server.server_close()
