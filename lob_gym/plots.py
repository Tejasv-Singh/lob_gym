"""README figures, each in a light and a dark version."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6",
        "blue": "#257de0", "orange": "#f47230",
    },
    "dark": {
        "surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2a2f37",
        "blue": "#338ced", "orange": "#e76624",
    },
}  # fmt: skip
SHORT_NAMES = {"pulse": "700.HK, simulated", "fi2010": "Helsinki stocks, real"}


def draw_all(report: dict, folder: Path) -> None:
    out = folder / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for theme, colours in THEMES.items():
        with plt.rc_context(_style(colours)):
            cost_vs_move(report, colours, out / f"cost_vs_move_{theme}.png")
            costs_switched_on(report, folder, colours, out / f"switch_{theme}.png")


def _style(c: dict[str, str]) -> dict:
    return {
        "figure.facecolor": c["surface"], "axes.facecolor": c["surface"],
        "savefig.facecolor": c["surface"], "text.color": c["ink"],
        "axes.labelcolor": c["muted"], "xtick.color": c["muted"], "ytick.color": c["muted"],
        "axes.edgecolor": c["grid"], "grid.color": c["grid"], "grid.linewidth": 1,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "font.size": 11,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False,
    }  # fmt: skip


def cost_vs_move(report: dict, c: dict[str, str], path: Path) -> None:
    """How far the price moves, what the signals catch, and what a round trip costs."""
    fig, axes = plt.subplots(1, len(report), figsize=(11, 4.6), sharey=True, squeeze=False)
    for ax, (name, r) in zip(axes[0], report.items(), strict=True):
        eco = r["economics"]
        moves = [m for m in eco["moves"] if m["horizon"] <= 1000]
        x, y = [m["horizon"] for m in moves], [m["move_bps"] for m in moves]
        ax.plot(x, y, color=c["blue"], label="Average price move, any moment")
        x, y = zip(*((s["horizon"], s["edge_bps"]) for s in eco["signals"]), strict=True)
        label = "Caught by the signals in their most confident 10 % of moments"
        ax.plot(x, y, color=c["orange"], label=label)

        levels = {"spread": eco["spread_bps"]}
        if eco["fees_bps"]:
            levels["spread + fees"] = eco["round_trip_bps"]
        for label, y in levels.items():
            ax.axhline(y, color=c["muted"], lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.text(1, y + 0.8, f"Round trip, {label}: {y:.1f}", color=c["muted"], fontsize=10)
        ax.set(xscale="log", title=SHORT_NAMES.get(name, name), xlabel="Holding period (book rows)")
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.minorticks_off()
        ax.set_ylim(-14, 48)
        ax.axhline(0, color=c["muted"], lw=1, zorder=1)
    axes[0][0].set_ylabel("Basis points")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncols=2, bbox_to_anchor=(0.045, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def costs_switched_on(report: dict, folder: Path, c: dict[str, str], path: Path) -> None:
    """Trades per episode of agents that learn for free and then have to pay."""
    fig, axes = plt.subplots(1, len(report), figsize=(11, 3.9), squeeze=False)
    for ax, name in zip(axes[0], report, strict=True):
        curves = pd.read_csv(folder / name / "curve_switch.csv")
        trades = curves.pivot(index="step", columns="seed", values="trades")
        free = curves.loc[curves["scenario"] == "free", "step"].max()
        ax.fill_between(
            trades.index, trades.min(axis=1), trades.max(axis=1), color=c["blue"], alpha=0.15, lw=0
        )
        ax.plot(trades.index, trades.mean(axis=1), color=c["blue"])
        ax.axvline(free, color=c["muted"], lw=1.5, ls=(0, (6, 4)), zorder=1)
        top = trades.max().max() * 1.12
        ax.text(free * 1.03, top, "costs switched on", color=c["muted"], va="top", fontsize=10)
        ax.set(title=SHORT_NAMES.get(name, name), xlabel="Training steps", ylim=(-2, top))
        ax.set_xlim(trades.index.min(), trades.index.max())
        ax.set_xticks(range(20_000, 80_001, 20_000), ["20,000", "40,000", "60,000", "80,000"])
    axes[0][0].set_ylabel("Trades per episode")
    fig.tight_layout(rect=(0, 0, 0.99, 1), w_pad=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
