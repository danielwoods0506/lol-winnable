import pytest

from winnable.features import LANES
from winnable.fetch import env_file, recent_games
from winnable.report import main

ME = "puuid-me"


class FakeClient:
    region_host = "https://region"

    def __init__(self, queue=None):
        self.queue, self.paths = queue or {}, []

    def _get(self, host, path):
        self.paths.append(host + path)
        return {"puuid": ME}

    def match_ids(self, puuid, count):
        assert puuid == ME
        return ["NA1_3", "NA1_2", "NA1_1"][:count]

    def match(self, match_id):
        champions = ["Ahri"] * 5 + ["Zed"] * 5
        players = [{"participantId": i, "teamId": 100 if i < 6 else 200, "win": i < 6,
                    "championName": champions[i - 1], "puuid": ME if i == 7 else f"p{i}",
                    "teamPosition": LANES[(i - 1) % 5]}
                   for i in range(1, 11)]
        return {"metadata": {"matchId": match_id},
                "info": {"participants": players, "gameDuration": 1500,
                         "queueId": self.queue.get(match_id, 420), "gameVersion": "16.24.1",
                         "teams": [{"teamId": 100, "win": True}, {"teamId": 200, "win": False}]}}

    def timeline(self, match_id):
        frames = [{"timestamp": m * 60000, "events": [], "participantFrames": {
            str(i): {"totalGold": 400 * m, "xp": 300 * m} for i in range(1, 11)}}
            for m in range(26)]
        return {"metadata": {"matchId": match_id}, "info": {"frames": frames}}


def test_riot_id_is_split_at_the_last_hash_and_escaped():
    client = FakeClient()
    puuid, ids = recent_games(client, "이름 a/b#NA1", 2)
    assert (puuid, ids) == (ME, ["NA1_3", "NA1_2"])
    assert client.paths[0].endswith("/by-riot-id/%EC%9D%B4%EB%A6%84%20a%2Fb/NA1")


def test_invisible_marks_from_the_league_client_are_dropped():
    client = FakeClient()
    recent_games(client, "\u2066Name\u2069 #NA1\u2069", 1)
    assert client.paths[0].endswith("/by-riot-id/Name/NA1")


@pytest.mark.parametrize("bad", ["Name", "#NA1", "Name#"])
def test_riot_id_without_both_parts_is_refused(bad):
    with pytest.raises(ValueError, match="Name#TAG"):
        recent_games(FakeClient(), bad, 5)


def test_key_file_is_found_here_or_in_the_pipeline_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    here, pipeline = tmp_path / "lol-winnable", tmp_path / "lol-match-pipeline"
    here.mkdir()
    pipeline.mkdir()
    (pipeline / ".env").write_text("RIOT_API_KEY=x")
    assert env_file(here) == pipeline / ".env"
    (here / ".env").write_text("RIOT_API_KEY=y")
    assert env_file(here) == here / ".env"


def test_recent_games_are_reported_from_the_players_side():
    pytest.importorskip("lolpipe")
    from winnable.fetch import fetch_games

    client = FakeClient(queue={"NA1_2": 450})  # one ARAM among them
    games, skipped = fetch_games([], "Name#NA1", count=3, client_for=lambda server: client)
    assert [g[0] for g in games] == ["NA1_3", "NA1_1"]
    assert all((g[2]["team"], g[2]["champion"]) == (200, "Zed") for g in games)
    assert skipped == ["NA1_2: not Ranked Solo/Duo, the only queue the model knows"]


def test_command_writes_the_page(tmp_path, monkeypatch, capsys):
    pytest.importorskip("lolpipe")
    monkeypatch.setattr("winnable.fetch.fetch_games.__defaults__",
                        (None, "na", 5, lambda server: FakeClient()))
    out = tmp_path / "r.html"
    main(["--riot-id", "Name#NA1", "--lang", "ko", "--out", str(out)])
    assert "(3 games)" in capsys.readouterr().out
    assert '"you":{"team":200,"champion":"Zed",' in out.read_text(encoding="utf-8")


def test_an_expired_key_ends_with_a_message_not_a_traceback(monkeypatch):
    pytest.importorskip("lolpipe")
    from lolpipe.ingest.riot_client import RiotAuthError

    def refuse(server):
        raise RiotAuthError("key expired")

    monkeypatch.setattr("winnable.fetch.fetch_games.__defaults__", (None, "na", 5, refuse))
    with pytest.raises(SystemExit, match="key expired"):
        main(["--riot-id", "Name#NA1"])


@pytest.mark.parametrize("args", [[], ["NA1_1"], ["--fetch"], ["NA1_1", "--fetch",
                                                             "--data-dir", "x"]])
def test_unclear_commands_are_refused(args):
    with pytest.raises(SystemExit):
        main(args)
