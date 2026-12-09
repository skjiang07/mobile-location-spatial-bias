"""Draw Fig. 2 (sampling rate against spatial representativeness across census tracts).

    python -B make_fig2.py

Reads   ../results/main/fig2_panel_a.csv   mean spatial representativeness by decile of the sampling rate
        ../results/main/fig2_panel_b.csv   share of residents by the two criteria
Writes  output/fig2.pdf (vector) and output/fig2.png (600 dpi)

Panel A: mean census-tract spatial representativeness by decile of the sampling rate (each decile holds about one
         tenth of residents), drawn at the median sampling rate of the decile divided by the statewide rate; bands are
         95% county-cluster bootstrap intervals. Means and medians are resident-weighted.
Panel B: residents of census tracts with a defined spatial representativeness, by the two criteria
         (near-proportional sampling rate; spatial representativeness of 0.8 or higher).
Every mark is a summary over census tracts. The figure uses Arial; without it matplotlib falls back to another
sans-serif font and the text is set slightly differently.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "main"
OUTPUT = HERE / "output"

DATASETS = ["Gravy", "Undisclosed", "Unacast"]
COLOR = {"Gravy": "#4682CC", "Undisclosed": "#5BC4A3", "Unacast": "#E0843E"}
MARKER_OF_STATE = {"FL": "o", "CA": "^"}                              # circles Florida, triangles California
INK, GRID, RULE = "#2F3437", "#E6E9EC", "#8C9196"
NEAR = "#F3F0E7"                                                      # band of near-proportional sampling rates
OUTCOMES = [("near_proportional_only", "Near-proportional only", "#D7B584"),
            ("both", "Both", "#4E6A8A"),
            ("representative_only", "Representative only", "#9FBBD6"),
            ("neither", "Neither", "#E9ECEE")]
CM = 1 / 2.54
W, H = 17.8, 6.9                                                      # figure size in centimeters

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "legend.frameon": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def read(name: str) -> list:
    with open(RESULTS / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    # ---- data
    state = {}
    panel_a = {p: dict(x=[], mean=[], low=[], high=[]) for p in DATASETS}
    for r in sorted(read("fig2_panel_a.csv"), key=lambda r: int(r["decile"])):
        state[r["dataset"]] = r["state"]
        v = panel_a[r["dataset"]]
        v["x"].append(float(r["relative_sampling_rate"]))
        v["mean"].append(float(r["mean_spatial_representativeness"]))
        v["low"].append(float(r["ci_low"]))
        v["high"].append(float(r["ci_high"]))
    panel_b = {(r["dataset"], r["outcome"]): float(r["residents_pct"]) for r in read("fig2_panel_b.csv")}
    for p in DATASETS:
        assert len(panel_a[p]["x"]) == 10, p
        assert abs(sum(panel_b[(p, k)] for k, _, _ in OUTCOMES) - 100) < 1e-9, p
    marker = {p: MARKER_OF_STATE[state[p]] for p in DATASETS}

    # ---- figure
    fig = plt.figure(figsize=(W * CM, H * CM))

    def axes(x, y_top, w, h):
        """Axes placed in centimeters from the upper left corner of the figure."""
        return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])

    # A: means by decile of the sampling rate
    ax_a = axes(1.45, 0.75, 7.55, 4.85)
    ax_a.axvspan(0.8, 1.25, color=NEAR, lw=0, zorder=0)
    ax_a.axhline(0.8, color=RULE, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for p in DATASETS:
        v = panel_a[p]
        ax_a.fill_between(v["x"], v["low"], v["high"], color=COLOR[p], alpha=0.18, lw=0, zorder=2)
        ax_a.plot(v["x"], v["mean"], color=COLOR[p], lw=1.3, marker=marker[p], ms=4.6, mec="white", mew=0.5, zorder=3)
    ax_a.set_xlim(0, 2.4)
    ax_a.set_ylim(0, 1.0)
    ax_a.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Sampling rate relative to the statewide rate")
    ax_a.set_ylabel("Mean spatial representativeness")
    ax_a.grid(axis="y", color=GRID, lw=0.6)
    ax_a.set_axisbelow(True)
    ax_a.tick_params(length=3, width=0.8)
    ax_a.legend(handles=[Line2D([], [], color=COLOR[p], lw=1.3, marker=marker[p], ms=4.6, mec="white", mew=0.5,
                                label=f"{p}, {state[p]}") for p in DATASETS],
                loc="lower left", bbox_to_anchor=(0.02, 0.03), handlelength=2.0, borderaxespad=0, labelspacing=0.35)
    fig.text(0.12 / W, 1 - 0.12 / H, "A", fontsize=12, fontweight="bold", va="top", ha="left")

    # B: residents by the two criteria
    ax_b = axes(11.75, 1.85, 5.75, 3.75)
    row = {p: i for i, p in enumerate(reversed(DATASETS))}
    for p in DATASETS:
        left = 0.0
        for k, _, color in OUTCOMES:
            width = panel_b[(p, k)]
            ax_b.barh(row[p], width, left=left, height=0.56, color=color, edgecolor="white", lw=0.8, zorder=2)
            left += width
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.55, 2.55)
    ax_b.set_yticks([row[p] for p in DATASETS])
    ax_b.set_yticklabels([f"{p}, {state[p]}" for p in DATASETS])
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Residents of census tracts (%)")
    ax_b.grid(axis="x", color=GRID, lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.tick_params(length=3, width=0.8)
    ax_b.tick_params(axis="y", length=0)
    ax_b.spines["left"].set_visible(False)
    fig.legend(handles=[Patch(facecolor=color, edgecolor="#C5CCD3", lw=0.5, label=label) for _, label, color in OUTCOMES],
               loc="upper left", bbox_to_anchor=(10.45 / W, 1 - 0.62 / H), ncol=2, handlelength=1.2, handleheight=0.9,
               columnspacing=1.2, labelspacing=0.4, borderaxespad=0)
    fig.text(9.75 / W, 1 - 0.12 / H, "B", fontsize=12, fontweight="bold", va="top", ha="left")

    # ---- output (no creation date or software name in the files, so a rerun gives the same bytes)
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / "fig2.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(OUTPUT / "fig2.png", dpi=600, metadata={"Software": None})
    plt.close(fig)
    print("written: output/fig2.pdf, output/fig2.png")


if __name__ == "__main__":
    main()
