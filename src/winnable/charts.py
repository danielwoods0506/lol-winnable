"""Static charts for the README (matplotlib, imported lazily so tests don't need it)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TEXT, TEXT_SECONDARY, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# same validated categorical order as lol-match-pipeline; markers and labels back up the color
SERIES = {"2 dragons": ("#257de0", "o"), "3 grubs": ("#f47230", "s")}


def exchange_chart(table: pd.DataFrame, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows = list(dict.fromkeys(table[table.item == "2 dragons"].window))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    x = range(len(windows))
    for item, (color, marker) in SERIES.items():
        g = table[table.item == item].set_index("window").reindex(windows)
        ax.fill_between(x, g.ci_low, g.ci_high, color=color, alpha=0.12, lw=0)
        ax.plot(x, g.gold_k, color=color, lw=2, marker=marker, ms=8, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.annotate(item, (x[-1], g.gold_k.iloc[-1]), xytext=(10, 0), color=TEXT,
                    textcoords="offset points", va="center", fontsize=10)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xticks(list(x), [w.replace("-", "–") for w in windows])
    ax.set_xlim(-0.2, len(windows) - 0.35)
    ax.set_xlabel("Minute of the game", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylabel("Worth in gold, beyond gold already paid (k)", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_title("Two dragons are worth over 1k gold; three grubs, close to nothing extra",
                 loc="left", fontsize=13, color=TEXT, pad=22, fontweight="bold")
    ax.text(0, 1.02, "Gold lead with the same effect on winning, with 95% intervals.",
            transform=ax.transAxes, fontsize=9.5, color=TEXT_SECONDARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
