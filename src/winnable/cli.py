"""winnable-analyze: build the gold exchange table and check it out of sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from winnable.data import load
from winnable.evaluate import champion_values, evaluate_layers, transfer
from winnable.exchange import exchange_table, robustness_table
from winnable.features import champion_matrix, game_states
from winnable.model import fit_model, report_calibration, term_tests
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
    results["term_tests"] = term_tests(shown, champions)
    results["report_calibration"] = report_calibration(shown, champions)
    fit_model(states, champions).save(out / "model.json")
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
