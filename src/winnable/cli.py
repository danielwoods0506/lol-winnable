"""winnable-analyze: build the gold exchange table and check it out of sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from winnable.data import load
from winnable.draft import (
    PENALTY,
    composition_table,
    compositions,
    fit_draft_only,
    page_data,
    read_profiles,
)
from winnable.draft_tests import draft_only_tests, even_game_calibration, in_game_tests
from winnable.evaluate import champion_values, evaluate_layers, transfer
from winnable.exchange import exchange_table, robustness_table
from winnable.features import champion_matrix, draft_matrix, game_states
from winnable.model import fit_model, report_calibration, term_tests
from winnable.power import curve_table, gains, power_curves, power_tests, server_agreement
from winnable.surrender import hazard_calibration, winnability_table
from winnable.taking import add_takes, taking_table


def run(data_dir: Path, out: Path, servers: list[str], charts: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tables = load(data_dir, servers)
    states, champions = game_states(tables), champion_matrix(tables)
    match = tables["fact_match"]
    manifest = {"servers": servers, "matches": len(match),
                "patches_api": match.patch.value_counts().to_dict(),
                "matches_per_server": match.server.value_counts().to_dict()}
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    results = {"exchange": exchange_table(states), "robustness": robustness_table(states)}
    results["layers"], results["calibration"] = evaluate_layers(states, champions)
    results["champions"], results["draft_gap"] = champion_values(states, champions)
    results["winnability"] = winnability_table(states)
    results["surrender_hazard"] = hazard_calibration(states)
    results["taking"] = taking_table(add_takes(states, tables))
    shown = states[states.minute.between(5, 40)].reset_index(drop=True)
    drafts = draft_matrix(tables)
    results["term_tests"] = term_tests(shown, drafts)
    results["report_calibration"] = report_calibration(shown, drafts)
    model = fit_model(states, drafts)
    model.save(out / "model.json")

    profiles = read_profiles()
    teams = compositions(tables, profiles)
    wins = (match.set_index("match_id").winning_team_id == 100).astype(int).loc[drafts.index]
    results["ap_share"] = composition_table(teams)
    results["draft_tests"] = pd.concat([in_game_tests(states, tables, drafts),
                                        draft_only_tests(wins, drafts, teams, PENALTY)])

    results["draft_calibration"] = even_game_calibration(shown, drafts)
    moved = gains(states, model)
    power = power_curves(moved, drafts)
    results["power_curves"] = curve_table(power, drafts)
    results["power_tests"] = power_tests(moved, drafts)
    if len(servers) > 1:
        results["power_agreement"] = server_agreement(moved, drafts)
    page = page_data(model, fit_draft_only(wins, drafts), drafts, power, teams, profiles)
    (out / "draft.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
    if len(servers) > 1:
        results["transfer"] = transfer(states, champions)
    for name, table in results.items():
        table.round(4).to_csv(out / f"{name}.csv", index=False)
    if charts:
        from winnable.charts import exchange_chart

        exchange_chart(results["exchange"], out / "exchange.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="the data/ folder of lol-match-pipeline")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--servers", nargs="+", default=["na", "kr"])
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out, args.servers, charts=not args.no_charts)


if __name__ == "__main__":
    main()
