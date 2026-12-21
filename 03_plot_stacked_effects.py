#!/usr/bin/env python3
"""Generate the main manuscript figures from the estimated probability contrasts.

Figure 1 presents pooled and topic-specific AMEs; Figure 2 compares election
and non-election AMEs. Publication figures require 1,000 politician-cluster
bootstrap replications and are exported as PNG files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
COLORS = {"likes": "#2979B8", "comments": "#D98A20", "shares": "#209C85"}
MARKERS = {"likes": "o", "comments": "^", "shares": "s"}
LABELS = {"likes": "Likes", "comments": "Comments", "shares": "Shares"}
MEASURES = [
    ("Prior feedback advantage", "feedback_advantage"),
    ("Own recent topic attention", "own_topic_share"),
    ("Wider issue salience", "other_topic_share"),
]
ELECTIONS = [("Outside elections", 0), ("During elections", 1)]
TOPIC_NAMES = [
    "Agriculture, Environment & Food", "Crime & Justice", "Culture",
    "Defence", "Economy & Business", "Education", "Climate & Energy",
    "EU", "Foreign Policy", "Health Care", "Immigration & Religion",
    "Infrastructure", "Labour", "Social Policy & Welfare", "Science & Technology",
]
DPI = 350

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def save(fig, filename: Path):
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {filename}")


def axis_style(ax):
    ax.axvline(0, color="#8D959B", lw=1.0, ls="--", zorder=1)
    ax.grid(axis="x", color="#E3E6EA", alpha=0.7, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("AME for +1 SD (percentage points)")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=3, color="#737F89")


def point(ax, y, value, low, high, feedback, *, marker_size=55):
    if not np.isfinite([value, low, high]).all() or low > high:
        raise ValueError(f"Invalid estimate or confidence interval for {feedback}: {value}, {low}, {high}")
    # Draw confidence interval independently of the point: percentile CIs may
    # occasionally be asymmetric or not contain the original point estimate.
    col = COLORS[feedback]
    ax.hlines(y, low, high, color=col, lw=1.45, zorder=3)
    ax.vlines([low, high], y - .045, y + .045, color=col, lw=1.05, zorder=3)
    ax.scatter([value], [y], marker=MARKERS[feedback], color=col,
               edgecolor="white", linewidth=0.65, s=marker_size, zorder=5)


def legend(fig, y=.99, center=.57):
    handles = [Line2D([], [], ls="-", color=COLORS[f], marker=MARKERS[f],
                      label=LABELS[f], markeredgecolor="white", markersize=7,
                      lw=1.5) for f in COLORS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(center, y),
               ncol=3, frameon=False, fontsize=9.7, handletextpad=.45,
               columnspacing=2.4)


def find_one(frame, **filters):
    sub = frame
    for key, val in filters.items():
        sub = sub.loc[sub[key] == val]
    if len(sub) != 1:
        raise ValueError(f"Expected exactly one row for {filters}, found {len(sub)}")
    return sub.iloc[0]


def p_label(p):
    if not np.isfinite(p) or p < 0 or p > 1:
        raise ValueError(f"Invalid p-value: {p}")
    return "p < .001" if p < .001 else f"p = {p:.3f}"




def require_bootstrap(ames, topic_ames, contrasts):
    for df, models in ((ames, ("A2", "E2")), (topic_ames, ("T1",)), (contrasts, ("E2",))):
        for model in models:
            selected = df.loc[df.model.eq(model)]
            if set(selected.feedback) != set(COLORS) or not selected.ci_method.eq("politician_cluster_bootstrap_percentile").all() or not selected.bootstrap_reps.eq(1000).all():
                raise ValueError(f"{model} requires all feedback types with exactly 1000 bootstrap replications")
    for f in COLORS:
        d = find_one(contrasts, feedback=f, model="E2")
        e0 = find_one(ames, feedback=f, model="E2", term=f"feedback_advantage_{f}", election_period=0)
        e1 = find_one(ames, feedback=f, model="E2", term=f"feedback_advantage_{f}", election_period=1)
        if not np.isclose(e1.AME_pp-e0.AME_pp, d.AME_difference_pp, atol=1e-8, rtol=1e-8):
            raise ValueError(f"Stale E2 contrast for {f}")


def draw_main(ax, ames, *, marker_size=55):
    """Draw pooled A2 estimates on an existing axis."""
    offsets = {"likes": -.21, "comments": 0, "shares": .21}
    for (label, measure), y in zip(MEASURES, [2, 1, 0]):
        for f in COLORS:
            term = f"feedback_advantage_{f}" if measure == "feedback_advantage" else measure
            r = find_one(ames, feedback=f, model="A2", term=term)
            value, low, high = r.AME_pp, r.AME_low_pp, r.AME_high_pp
            point(ax, y + offsets[f], value, low, high, f, marker_size=marker_size)
    ax.set_yticks([2, 1, 0], [label for label, _ in MEASURES])
    ax.set_ylim(-.49, 2.52)
    axis_style(ax)




def topic_order(topic_ames):
    likes = topic_ames.loc[topic_ames.feedback == "likes"].copy()
    if len(likes) != 15 or likes.topic_id.nunique() != 15:
        raise ValueError("Expected 15 likes AMEs for topic ordering")
    # Rank topics by the likes AME in the composite figure.
    likes = likes.sort_values(["AME_pp", "topic_id"], ascending=[False, True])
    return likes.topic_id.astype(int).tolist()


def draw_topics(ax, topic_ames, *, marker_size=55):
    """Draw topic-specific estimates, ordered by the likes AME."""
    order = topic_order(topic_ames)
    offsets = {"likes": -.22, "comments": 0, "shares": .22}
    for i, topic_id in enumerate(order):
        y = len(order) - 1 - i
        for f in COLORS:
            r = find_one(topic_ames, feedback=f, topic_id=topic_id, model="T1")
            value, low, high = r.AME_pp, r.AME_low_pp, r.AME_high_pp
            point(ax, y + offsets[f], value, low, high, f, marker_size=marker_size)
    ax.set_yticks(range(len(order)), [TOPIC_NAMES[i] for i in reversed(order)])
    ax.set_ylim(-.63, len(order) - .37)
    axis_style(ax)




def composite_fig(ames, topic_ames, *, out):
    """Compact, full-text-width composite for the JOP short article."""
    # Design at the actual 6.5-inch manuscript text width. Reserve most
    # vertical space for the 15 topic rows; use independent x-axis scales.
    fig = plt.figure(figsize=(6.5, 4.8))
    ax_main = fig.add_axes([.32, .755, .65, .145])
    ax_topics = fig.add_axes([.32, .105, .65, .535])

    draw_main(ax_main, ames, marker_size=13)
    draw_topics(ax_topics, topic_ames, marker_size=10)

    for ax, title in (
        (ax_main, "A. Predictors of issue attention"),
        (ax_topics, "B. Feedback alignment across political topics"),
    ):
        ax.set_title(title, loc="left", fontsize=9, fontweight="semibold", pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="y", labelsize=7.6, pad=4)
        ax.tick_params(axis="x", labelsize=7.6, pad=2, length=2)
        ax.set_xlabel("")
        # Lighter interval strokes and smaller markers for the dense rows.
        for collection in ax.collections:
            if isinstance(collection, matplotlib.collections.LineCollection):
                collection.set_linewidth(.8)
            elif isinstance(collection, matplotlib.collections.PathCollection):
                collection.set_linewidth(.3)

    # One shared legend and axis label.
    handles = [Line2D([], [], ls="-", color=COLORS[f], marker=MARKERS[f],
                      label=LABELS[f], markeredgecolor="white", markersize=4.5,
                      lw=.9) for f in COLORS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.645, .995),
               ncol=3, frameon=False, fontsize=8, handletextpad=.4,
               columnspacing=1.6, borderaxespad=0)
    ax_topics.set_xlabel("AME for +1 SD (percentage points)", fontsize=8.5, labelpad=3)
    save(fig, out / "stacked_feedback_alignment_composite.png")


def election_fig(ames, differences, *, out):
    fig, ax = plt.subplots(figsize=(9.1, 3.7))
    fig.subplots_adjust(left=.24, right=.71, top=.83, bottom=.22)
    offsets = {"likes": -.20, "comments": 0, "shares": .20}
    for label, e in ELECTIONS:
        y = 1 - e
        for f in COLORS:
            term = f"feedback_advantage_{f}"
            r = find_one(ames, feedback=f, model="E2", term=term, election_period=e)
            value, low, high = r.AME_pp, r.AME_low_pp, r.AME_high_pp
            point(ax, y + offsets[f], value, low, high, f)
    ax.set_yticks([1, 0], ["Outside elections", "During elections"])
    ax.set_ylim(-.49, 1.51)
    axis_style(ax)
    legend(fig, y=.985, center=.50)

    # Annotate election-period AME differences and their centered-bootstrap p-values.
    heading = "AME difference: during − outside"
    lines = []
    for f in COLORS:
        r = find_one(differences, feedback=f, model="E2")
        lines.append((f, f"{r.AME_difference_pp:+.2f} pp; {p_label(r.p_boot)}"))
    fig.text(.74, .80, heading, weight="semibold", fontsize=9.0, color="#3E464D")
    for j, (f, line) in enumerate(lines):
        fig.text(.74, .68 - j * .125, f"{LABELS[f]}: {line}",
                 fontsize=9.2, color=COLORS[f], ha="left")
    save(fig, out / "stacked_election_marginal_effects.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "models_jop")
    ap.add_argument("--out", type=Path, default=ROOT / "plots_jop")
    args = ap.parse_args()
    ames = pd.read_csv(args.results / "stacked_average_comparisons.csv")
    topic_ames = pd.read_csv(args.results / "stacked_topic_average_comparisons.csv")
    contrasts = pd.read_csv(args.results / "stacked_election_ame_differences.csv")
    require_bootstrap(ames, topic_ames, contrasts)
    composite_fig(ames, topic_ames, out=args.out)
    election_fig(ames, contrasts, out=args.out)


if __name__ == "__main__":
    main()
