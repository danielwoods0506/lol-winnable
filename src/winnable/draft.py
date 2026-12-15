"""winnable-draft: what does the draft alone say?

Two different questions, kept apart because their evidence differs:

* Before the game: which side wins more often with these ten champions? Barely predictable (AUC
  about 0.53), so this model is shrunk hard and stays close to 50%.
* At minute m with everything even: which side is favoured from here on? These are the champion
  values of the report model, and they do improve predictions on unseen games.

Next to them, `power.py` says when each champion is strong.

AD/AP split, durability, crowd control and healing come from what champions actually did in the
collected games. They did not improve either prediction, so they are shown but not scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from winnable.features import LANES
from winnable.logit import fit_sparse, sigmoid
from winnable.model import WinModel, centre, draft_penalty

TEMPLATE = Path(__file__).with_name("draft.html")
PROFILES = Path(__file__).with_name("champion_profiles.csv")
MINUTES = tuple(range(5, 36))
MIN_LANE_GAMES = 20
PENALTY = (200.0, 600.0)  # champion, champion in a lane


def fit_draft_only(wins: pd.Series, champions: pd.DataFrame) -> pd.Series:
    """Log-odds weight of every draft column (and the blue side), from the result alone.

    `wins` is 1 / 0 for blue, indexed by match.
    """
    X = sp.hstack([np.ones((len(wins), 1)),
                   sp.csr_matrix(champions.reindex(wins.index).to_numpy())]).tocsr()
    b = fit_sparse(X, wins.to_numpy(dtype=float),
                   np.r_[1e-4, draft_penalty(list(champions.columns), *PENALTY)])
    return pd.Series(np.r_[b[0], centre(b[1:], champions)], ["intercept", *champions.columns])


def read_profiles(path: Path = PROFILES) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False).set_index(["champion", "role"])


def profile_of(profiles: pd.DataFrame, champion: str, lane: str) -> pd.Series | None:
    for key in ((champion, lane), (champion, "")):
        if key in profiles.index:
            return profiles.loc[key]
    return None


def composition(profiles: pd.DataFrame, team: list[tuple[str, str]]) -> dict[str, float]:
    """AP share of the team's expected damage, and the sums of the other measures."""
    rows = pd.DataFrame([p for c, lane in team
                         if (p := profile_of(profiles, c, lane)) is not None])
    return {"ap_share": float((rows.ap_share * rows.damage).sum() / rows.damage.sum()),
            **{c: float(rows[c].sum()) for c in ("damage", "durability", "cc", "healing")}}


def compositions(tables: dict[str, pd.DataFrame], profiles: pd.DataFrame) -> pd.DataFrame:
    """composition() for every team in the data, vectorised, with the result."""
    p = tables["fact_participant"]
    exact = pd.MultiIndex.from_arrays([p.champion_name, p.team_position])
    anywhere = pd.MultiIndex.from_arrays([p.champion_name, [""] * len(p)])
    rows = profiles.reindex(exact).reset_index(drop=True).fillna(
        profiles.reindex(anywhere).reset_index(drop=True))
    rows["ap"] = rows.ap_share * rows.damage
    keys = [p.match_id.to_numpy(), p.team_id.to_numpy()]
    out = rows.drop(columns="ap_share").groupby(keys).sum()
    out.index.names = ["match_id", "team_id"]
    out["ap_share"] = out.pop("ap") / out.damage
    winner = tables["fact_match"].set_index("match_id").winning_team_id
    out = out.reset_index()
    out["won"] = (out.match_id.map(winner) == out.team_id).astype(int)
    return out


def composition_table(teams: pd.DataFrame) -> pd.DataFrame:
    """Plain win rate of teams by AP share."""
    bins = [0, .25, .35, .45, .55, .65, .75, 1]
    g = teams.groupby(pd.cut(teams.ap_share, bins, include_lowest=True), observed=False).won
    out = g.agg(win_rate="mean", teams="size").reset_index(drop=True)
    half = 1.96 * np.sqrt(out.win_rate * (1 - out.win_rate) / out.teams)
    out = out.assign(ap_from=bins[:-1], ap_to=bins[1:], ci_low=out.win_rate - half,
                     ci_high=out.win_rate + half)
    return out[out.teams > 0]


def page_data(model: WinModel, alone: pd.Series, champions: pd.DataFrame,
              power: pd.DataFrame, teams: pd.DataFrame, profiles: pd.DataFrame) -> dict:
    """Everything the page needs to score any ten champions in the browser."""
    at = [model.at(m)[0] for m in MINUTES]
    picks = champions.abs().sum()
    names = sorted(c for c in champions.columns if "|" not in c)

    def curve(column):
        return [round(float(w[column]), 4) for w in at]

    out = {}
    for name in names:
        lanes = {}
        for lane in LANES:
            column = f"{name}|{lane}"
            games = int(picks.get(column, 0))
            if games >= MIN_LANE_GAMES:
                lanes[lane] = {"games": games, "curve": curve(column),
                               "alone": round(float(alone[column]), 4),
                               "power": power[column].round(3).tolist()}
            p = profile_of(profiles, name, lane)
            if p is not None and (name, lane) in profiles.index:
                lanes.setdefault(lane, {"games": games})["profile"] = p.round(2).tolist()
        base = profile_of(profiles, name, "")
        out[name] = {"games": int(picks[name]), "curve": curve(name),
                     "alone": round(float(alone[name]), 4), "lanes": lanes,
                     "power": power[name].round(3).tolist(),
                     "profile": None if base is None else base.round(2).tolist()}
    average = teams[["damage", "durability", "cc", "healing"]].mean().round(1)
    return {"minutes": list(MINUTES), "power_minutes": list(power.index),
            "gold": [round(float(w["gold"]), 4) for w in at],
            "blue": round(float(alone["intercept"]), 4), "champions": out,
            "average": average.to_dict(), "matches": len(champions),
            "ap_table": composition_table(teams).round(4).to_dict("records")}


def even_game_chance(data: dict, blue: dict[str, str], red: dict[str, str]) -> np.ndarray:
    """Blue's chance at each minute when gold, XP and objectives are even. (Same as the page.)"""
    z = np.zeros(len(data["minutes"]))
    for team, sign in ((blue, 1), (red, -1)):
        for lane, name in team.items():
            c = data["champions"][name]
            z += sign * np.array(c["curve"])
            z += sign * np.array(c["lanes"].get(lane, {}).get("curve", 0))
    return sigmoid(z)


def render(data: dict, lang: str, start: dict | None = None) -> str:
    text = json.dumps({"lang": lang, "start": start, **data}, separators=(",", ":"),
                      allow_nan=False)
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text.replace("<", "\\u003c"))


def parse_team(text: str, champions: dict) -> dict[str, str]:
    names = [n.strip() for n in text.split(",")]
    if len(names) != 5:
        raise ValueError(f"give 5 champions, top to support, not {len(names)}: {text}")
    known = {"".join(filter(str.isalnum, n)).lower(): n for n in champions}
    known |= {"wukong": "MonkeyKing"}
    out = {}
    for lane, name in zip(LANES, names, strict=True):
        key = "".join(filter(str.isalnum, name)).lower()
        if key not in known:
            raise ValueError(f"unknown champion: {name}")
        out[lane] = known[key]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Draft page: pick ten champions, see the odds and the power curves.")
    parser.add_argument("--blue", help='"Top,Jungle,Mid,Bot,Support" to start with')
    parser.add_argument("--red", help="the same for the red side")
    default = Path(__file__).resolve().parents[2] / "results" / "draft.json"
    parser.add_argument("--data", type=Path, default=default)
    parser.add_argument("--lang", choices=("en", "ko"), default="en")
    parser.add_argument("--out", type=Path, default=Path("draft.html"))
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)
    if bool(args.blue) != bool(args.red):
        parser.error("give both --blue and --red, or neither")
    data = json.loads(args.data.read_text())
    start = None
    if args.blue:
        try:
            start = {"blue": parse_team(args.blue, data["champions"]),
                     "red": parse_team(args.red, data["champions"])}
        except ValueError as e:
            parser.error(str(e))
    args.out.write_text(render(data, args.lang, start), encoding="utf-8")
    print(f"Wrote {args.out}")
    if args.open:
        import webbrowser

        webbrowser.open(args.out.resolve().as_uri())


if __name__ == "__main__":
    main()
