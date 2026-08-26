#!/usr/bin/env python3
"""Publication figures for the paper (Variant 1). Minimal style: serif, grayscale + one accent.

Run after paper_stats.py:  .venv/bin/python experiments/exp016_fourclass/paper/paper_figs.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from paths import HERE, DATADIR, FEATURES, LABELS, FRAMES, FIG, EMB, CORPUS, FULLTEXT  # noqa: E402

FIG.mkdir(exist_ok=True)

INK, GRAY, LIGHT = "#1a1a1a", "#8c8c8c", "#d0d0d0"
ACC, ACC2 = "#2b5d8a", "#a1483c"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5,
    "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "legend.frameon": False, "legend.fontsize": 8,
})
S = json.loads((HERE / "paper_stats.json").read_text())


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------- Figure 1
def fig1_method():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                               gridspec_kw={"width_ratios": [1.15, 1]})

    # --- panel A: the temporal semantic neighbourhood -----------------------
    rng = np.random.default_rng(3)
    a.axhline(0, color=GRAY, lw=0.7, zorder=0)
    bx = -1 + rng.random(14) * 0.85
    by = (rng.random(14) - 0.5) * 1.05
    ax_ = 0.15 + rng.random(18) * 0.95
    ay = (rng.random(18) - 0.5) * 0.58          # tighter spread = denser wake
    a.scatter(bx, by, s=18, facecolors="none", edgecolors=GRAY, lw=0.8, zorder=2)
    a.scatter(ax_, ay, s=18, color=ACC, alpha=0.85, zorder=2)
    for x, y in zip(ax_, ay):
        a.plot([0, x], [0, y], color=ACC, lw=0.35, alpha=0.5, zorder=1)
    a.scatter([0], [0], s=95, marker="*", color=INK, zorder=4)
    a.annotate("focal paper $p$", (0, 0), (0, -1.15), ha="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    a.text(-0.62, 1.34, "published BEFORE $p$", ha="center", fontsize=8, color=GRAY)
    a.text(-0.66, 1.12, "prior novelty,\nregion maturity", ha="center", va="top", fontsize=7.2, color=GRAY, style="italic")
    a.text(0.70, 1.34, "published AFTER $p$", ha="center", fontsize=8, color=ACC)
    a.text(0.74, 1.12, "later-neighbourhood density,\nfraction-after, wake lag", ha="center", va="top",
           fontsize=7.2, color=ACC, style="italic")
    a.add_patch(FancyArrowPatch((-1.05, -1.42), (1.15, -1.42), arrowstyle="-|>",
                                mutation_scale=9, color=INK, lw=0.7))
    a.text(1.15, -1.62, "time", ha="right", fontsize=8, style="italic")
    a.set_xlim(-1.25, 1.3)
    a.set_ylim(-1.8, 1.70)
    a.set_yticks([])
    a.set_xticks([])
    a.set_ylabel("semantic distance (1 $-$ cosine)", fontsize=8)
    for s_ in ("left", "bottom"):
        a.spines[s_].set_visible(False)
    a.text(-1.22, 1.60, "(a)", fontsize=9.5, fontweight="bold")

    # --- panel B: the typology (schematic; operational thresholds given in the caption)
    b.add_patch(Rectangle((0.5, 0.5), 0.5, 0.5, color=ACC, alpha=0.13, lw=0))
    b.add_patch(Rectangle((0.5, 0), 0.5, 0.5, color=ACC2, alpha=0.11, lw=0))
    b.axvline(0.5, color=INK, lw=0.8, ls="--")
    b.axhline(0.5, color=INK, lw=0.8, ls="--")
    cells = [(0.75, 0.75, "CONCEPTUAL\nEARTHQUAKE", "originator and\nrecognised"),
             (0.25, 0.75, "POPULAR\nDERIVATIVE", "recognised,\nnot an originator"),
             (0.75, 0.25, "FORGOTTEN\nPIONEER", "originator,\nnot recognised"),
             (0.25, 0.25, "ORDINARY", "neither")]
    for x, y, name, sub in cells:
        b.text(x, y + 0.085, name, ha="center", va="center", fontsize=7.8, fontweight="bold")
        b.text(x, y - 0.085, sub, ha="center", va="center", fontsize=7, color=GRAY)
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_xlabel("originator axis\n(citation-free)", fontsize=8)
    b.set_ylabel("impact axis\n(own citations)", fontsize=8)
    b.set_xticks([0.02, 0.98])
    b.set_xticklabels(["low", "high"], fontsize=7.5)
    b.set_yticks([0.02, 0.98])
    b.set_yticklabels(["low", "high"], fontsize=7.5, rotation=90, va="center")
    b.tick_params(length=0)
    b.text(0.005, 1.03, "(b)", fontsize=9.5, fontweight="bold", transform=b.transAxes)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig1_method.png")


# ----------------------------------------------------------------- Figure 2
def fig2_map():
    from corpus import load_corpus, load_gold
    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    earth, popd, _ = load_gold()
    inc = set(df.index)
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    bg = df.dropna(subset=["r_after_density", "cit"]).sample(4000, random_state=0)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                 gridspec_kw={"width_ratios": [1, 0.92]})
    ax.scatter(bg["r_after_density"], bg["cit"], s=2.0, color=LIGHT, lw=0, zorder=1)
    ax.scatter(df.loc[mp, "r_after_density"], df.loc[mp, "cit"], s=22, marker="s",
               facecolors="none", edgecolors=ACC2, lw=0.85, zorder=3)
    ax.scatter(df.loc[me, "r_after_density"], df.loc[me, "cit"], s=18, marker="o",
               color=ACC, alpha=0.85, lw=0, zorder=4)
    ax.axvline(0.772, color=INK, lw=0.8, ls="--", zorder=2)
    ax.axhline(0.90, color=INK, lw=0.8, ls="--", zorder=2)
    ax.text(0.38, 1.055, "POPULAR DERIVATIVE", ha="center", fontsize=6.6, color=INK, alpha=0.8)
    ax.text(0.89, 1.055, "EARTHQUAKE", ha="center", fontsize=6.6, color=INK, alpha=0.8)
    for x, y, t in [(0.885, 0.45, "FORGOTTEN"), (0.38, 0.45, "ORDINARY")]:
        ax.text(x, y, t, ha="center", fontsize=6.6, color=INK, alpha=0.75)
    ax.set_xlim(0, 1.005)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("originator axis (within-year percentile)", fontsize=8)
    ax.set_ylabel("impact axis (citations, within-year percentile)", fontsize=8)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3, color=LIGHT),
         plt.Line2D([], [], ls="", marker="o", ms=3.4, color=ACC),
         plt.Line2D([], [], ls="", marker="s", ms=3.4, mfc="none", mec=ACC2)]
    ax.legend(h, [f"corpus sample (4,000)", f"nominated: originator ({len(me)})",
                  f"nominated: derivative ({len(mp)})"],
              loc="lower left", fontsize=6.4, handletextpad=0.5, borderpad=0.2)
    ax.text(0, 1.04, "(a)", fontsize=9.5, fontweight="bold", transform=ax.transAxes)

    hi = df[df["cit"] >= 0.90]
    e = hi.loc[[a for a in me if a in hi.index], "r_after_density"].dropna()
    p_ = hi.loc[[a for a in mp if a in hi.index], "r_after_density"].dropna()
    bins = np.linspace(0, 1, 17)
    bx.hist(e, bins=bins, density=True, color=ACC, alpha=0.55, label=f"originator noms. (n={len(e)})")
    bx.hist(p_, bins=bins, density=True, histtype="step", lw=1.4, color=ACC2,
            label=f"derivative noms. (n={len(p_)})")
    bx.axvline(0.772, color=INK, lw=0.9, ls="--")
    bx.text(0.765, bx.get_ylim()[1] * 0.97, "decision threshold 0.77", rotation=90,
            ha="right", va="top", fontsize=6.8, color=INK)
    bx.set_xlabel("originator axis (top-10% cited only)", fontsize=8)
    bx.set_ylabel("density", fontsize=8)
    bx.legend(fontsize=6.8, loc="upper left")
    bx.text(0, 1.04, "(b)", fontsize=9.5, fontweight="bold", transform=bx.transAxes)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig2_map.png")


# ----------------------------------------------------------------- Figure 3


if __name__ == "__main__":
    fig1_method()
    fig2_map()
