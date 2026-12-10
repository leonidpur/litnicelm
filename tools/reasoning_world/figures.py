#!/usr/bin/env python3
"""Figures for docs/REASONING_WORLD.md from eval.py results.

Reads <eval>/<dir>/results.json for the checkpoints below and writes PNG and
SVG files to docs/img/reasoning_world/. Needs matplotlib.

  python tools/reasoning_world/figures.py /mnt/ext_ssd/litnicelm/reasoning/eval
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# One colour and marker per model, in every figure.
MODELS = [
    # label, colour, marker, selected dir, {epoch: dir}
    ("scratch", "#257de0", "o", "scratch_e10_rescored_55a2b45",
     {e: f"scratch_e{e}_rescored_55a2b45" for e in (1, 3, 10, 20)}),
    ("scratch_mixed", "#f47230", "s", "scratch_mixed_e3",
     {e: f"scratch_mixed_e{e}" for e in (1, 3, 10, 20)}),
    ("ft_lr1e-4", "#00b894", "^", "ft_lr1e-4_e3",
     {e: f"ft_lr1e-4_e{e}" for e in (1, 3, 10)}),
]
SELECTED_EPOCH = {"scratch": 10, "scratch_mixed": 3, "ft_lr1e-4": 3}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = [("where_object", "Where is the <object>?"),
         ("where_person", "Where is <person>?"),
         ("who_has", "Who has the <object>?")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none",
})


def load(root, d):
    with open(os.path.join(root, d, "results.json")) as f:
        return json.load(f)["sets"]


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def by_hops(root):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, metric, title in ((axes[0], "answer_correct", "Answer accuracy"),
                              (axes[1], "chain_valid_events", "Valid chain (event level)")):
        ax.axvspan(3.5, 6.5, color="#f3f3f3", zorder=0)
        ax.text(5, 55, "deeper than\ntraining", ha="center", color=INK2, fontsize=8.5)
        for label, colour, marker, d, _ in MODELS:
            s = load(root, d)
            ys = [100 * s["test_in"]["summary"]["by_hops"][str(h)][metric] for h in (1, 2, 3)]
            ys += [100 * s["test_deep"]["summary"]["by_hops"][str(h)][metric] for h in (4, 5, 6)]
            ax.plot(range(1, 7), ys, color=colour, marker=marker, lw=2, ms=7, label=label)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("hops (1–3 test_in, 4–6 test_deep)")
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.6, 6.4)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("% of items")
    axes[0].legend(loc="center left")
    save(fig, args.out, "accuracy_by_hops")


def names_by_kind(root):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.26
    for i, (label, colour, _, d, _) in enumerate(MODELS):
        s = load(root, d)["test_names"]["summary"]["by_kind"]
        ys = [100 * s[k]["answer_correct"] for k, _ in KINDS]
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(KINDS))]
        bars = ax.bar(xs, ys, width=w, color=colour, label=label, edgecolor="white", linewidth=1)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.0f}", ha="center",
                    va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(KINDS)))
    ax.set_xticklabels([t for _, t in KINDS])
    ax.set_ylabel("answer accuracy, %")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.set_title("test_names (unseen people and an unseen room), selected checkpoints",
                 loc="left", fontsize=10.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1), ncol=3)
    ax.set_ylim(0, 115)
    save(fig, args.out, "test_names_by_kind")


def learning_curves(root):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, test in ((axes[0], "test_in"), (axes[1], "test_names")):
        for label, colour, marker, _, eps in MODELS:
            xs = sorted(eps)
            ys = [100 * load(root, eps[e])[test]["summary"]["overall"]["answer_correct"] for e in xs]
            ax.plot(xs, ys, color=colour, marker=marker, lw=2, ms=7, label=label)
            e = SELECTED_EPOCH[label]
            y = ys[xs.index(e)]
            ax.plot([e], [y], marker="o", ms=14, mfc="none", mec=colour, mew=1.5)
        ax.set_title(test, loc="left", fontsize=10.5)
        ax.set_xlabel("epoch")
        ax.set_xticks([1, 3, 10, 20])
        ax.set_ylim(0, 103)
    axes[0].set_ylabel("answer accuracy, %")
    axes[1].legend(loc="center right")
    axes[1].text(20, 4, "ring = selected checkpoint", ha="right", color=INK2, fontsize=8.5)
    save(fig, args.out, "learning_curves")


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("eval_root", help="directory holding eval.py output directories")
ap.add_argument("--out", default="docs/img/reasoning_world")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
by_hops(args.eval_root)
names_by_kind(args.eval_root)
learning_curves(args.eval_root)
