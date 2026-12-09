"""Three-model forest plot for the cross-family replication.

Supersedes fig_forest() in make_figures.py, which draws the two-Qwen version.
Both are kept: the two-model figure is the one the original runs support, and
this one adds the InternVL3.5-8B replication. Data comes from
results/figure_data/fig2_forest_3models.csv.

Three markers per contrast row means the vertical offsets have to shrink from
±0.17 to ±0.24 spacing at three positions, and the row pitch has to grow, or the
markers collide. Both are set below and verified visually.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figure_data" / "fig2_forest_3models.csv"
FIG = ROOT / "manuscript" / "figures"

C_INT = "#3d6b8f"   # InternVL3.5-8B
C_8B = "#b5523f"    # Qwen3-VL-8B
C_3B = "#6a8f5a"    # Qwen2.5-VL-3B
BAND = "#eef1f5"
GREY = "#5a6675"

MODELS = [("InternVL3.5-8B", 0.26, C_INT, "^"),
          ("Qwen3-VL-8B", 0.0, C_8B, "s"),
          ("Qwen2.5-VL-3B", -0.26, C_3B, "o")]


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main():
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3), sharex=True,
                             gridspec_kw=dict(width_ratios=[1.0, 1.18], wspace=0.92))
    fig.subplots_adjust(left=0.165, right=0.985, top=0.855, bottom=0.155)

    for (panel, title), ax in zip([("K0", "(a)  Experiment K0: clinical facts"),
                                   ("K2", "(b)  Experiment K2: textbook rules")], axes):
        d = df[df.panel == panel]
        ORDER = {
            "K0": ["B \u2212 A   raw facts", "B \u2212 D   real vs shuffled", "B \u2212 F   raw vs blank",
                   "C \u2212 F   curated vs blank", "D \u2212 F   shuffled vs blank", "F \u2212 A   blank vs image"],
            "K2": ["C \u2212 A   curated facts", "G \u2212 A   textbook ABCD", "G \u2212 J   ABCD vs negated",
                   "I \u2212 C   ABCD on facts", "H \u2212 A   7-point list", "I \u2212 G   facts+ABCD vs ABCD",
                   "C \u2212 G   facts vs ABCD", "C \u2212 J   facts vs negated"],
        }[panel]
        present = set(d.contrast)
        contrasts = [c for c in ORDER if c in present]
        n = len(contrasts)
        ax.set_ylim(-0.55, n - 0.45)

        prim = {c for c in contrasts if (d[d.contrast == c].kind == "primary").any()}
        for i, c in enumerate(contrasts):
            y = n - 1 - i
            if c in prim:
                ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, linewidth=0)

        ax.axvline(0, color="#33404d", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)

        for i, c in enumerate(contrasts):
            y = n - 1 - i
            for model, off, col, mk in MODELS:
                r = d[(d.contrast == c) & (d.model == model)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.errorbar(r.est, y + off, xerr=[[r.est - r.lo], [r.hi - r.est]],
                            fmt=mk, color=col, ecolor=col, elinewidth=0.75,
                            capsize=1.8, markersize=3.5, markeredgewidth=0.4,
                            markeredgecolor="white", zorder=3)
                s = stars(r.p)
                if s:
                    ax.text(r.hi + 0.014, y + off, s, color=col, fontsize=6.2,
                            va="center", ha="left", zorder=4)

        ax.set_yticks(range(n))
        ax.set_yticklabels([contrasts[n - 1 - i] for i in range(n)], fontsize=6.5)
        ax.set_title(title, fontsize=8, fontweight="bold", loc="left", pad=6)
        ax.set_xlabel("\u0394AUROC  (95% CI, patient-level bootstrap)", fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=6.8)
        ax.grid(axis="x", color="#dfe4ea", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)

    for ax in axes:
        ax.set_xlim(-0.30, 0.47)
        ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])

    h = [plt.Line2D([], [], marker=mk, color=col, linestyle="", markersize=4.2,
                    markeredgecolor="white", markeredgewidth=0.4, label=name)
         for name, _, col, mk in MODELS]
    h.append(plt.Line2D([], [], color=BAND, linewidth=8, label="pre-registered primary"))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.015), fontsize=6.8, handletextpad=0.45,
               columnspacing=1.4)

    fig.text(0.5, 0.937,
             "Positive = the first condition scores higher.    * p<0.05    ** p<0.01    "
             "*** p<0.001    (Holm within family, per model)",
             fontsize=6.3, color=GREY, ha="center", va="bottom")

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_forest.pdf")
    fig.savefig(FIG / "fig2_forest.png", dpi=300)
    plt.close(fig)
    print("->", FIG / "fig2_forest.pdf")


if __name__ == "__main__":
    main()
