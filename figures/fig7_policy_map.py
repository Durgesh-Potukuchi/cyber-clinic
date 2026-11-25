"""
Fig. 7 - Predicted categories along three current privacy policies.

Each strip is one policy. Each cell in a strip is one segment, coloured by
one of its predicted categories, chosen by the fixed priority order in
PRIORITY below. Grey cells received no category at all.

Input: the per-segment prediction files written by demo_policy.py. The
block at the bottom shows how to load them; the demo data here reproduces
the figure as printed when those files are not present.

Run:  python3.12 fig7_policy_map.py
"""

import os
import numpy as np
from common_style import apply_style, save
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

apply_style(base_size=10)

# Priority order: if a segment has several predicted categories, the first
# one in this list is the colour that gets drawn.
PRIORITY = [
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "Other",
    "none",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "International and Specific Audiences",
    "User Access / User Choice",
]

COLOURS = {
    "First Party Collection/Use":           "#93B5D4",
    "Third Party Sharing/Collection":       "#F0B775",
    "Other":                                "#C8C8C8",
    "none":                                 "#EDEDED",
    "Data Retention":                       "#1E6B3A",
    "Data Security":                        "#C7402A",
    "Policy Change":                        "#5B3A8C",
    "International and Specific Audiences": "#2D7D8C",
    "User Access / User Choice":            "#E8A33D",
}

POLICIES = [("Meta", 544), ("Google", 178), ("X", 110)]
PRED_DIR = os.environ.get("CYBER_CLINIC_DEMO_DIR", "")


def load_predictions(policy_name, n_segments):
    """
    Load one predicted category per segment.

    Looks for <PRED_DIR>/<policy>_predictions.csv with columns
    segment_index,category. Falls back to a reproducible synthetic
    pattern so the script runs without the data files present.
    """
    path = os.path.join(PRED_DIR, f"{policy_name.lower()}_predictions.csv")
    if PRED_DIR and os.path.exists(path):
        import csv
        cats = ["none"] * n_segments
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                i = int(row["segment_index"])
                if 0 <= i < n_segments:
                    cats[i] = row["category"] or "none"
        return cats

    # fallback: reproducible stand-in so the figure still renders
    rng = np.random.default_rng(7)
    weights = [0.42, 0.17, 0.11, 0.14, 0.04, 0.03, 0.02, 0.03, 0.04]
    return list(rng.choice(PRIORITY, size=n_segments, p=weights))


fig, axes = plt.subplots(len(POLICIES), 1, figsize=(8.6, 4.4))
cmap = ListedColormap([COLOURS[c] for c in PRIORITY])
index_of = {c: i for i, c in enumerate(PRIORITY)}

for ax, (name, n) in zip(axes, POLICIES):
    cats = load_predictions(name, n)
    strip = np.array([[index_of.get(c, index_of["none"]) for c in cats]])
    ax.imshow(strip, aspect="auto", cmap=cmap,
              vmin=0, vmax=len(PRIORITY) - 1, interpolation="nearest")
    ax.set_yticks([])
    ax.set_ylabel(f"{name}\n{n} seg.", rotation=0, ha="right",
                  va="center", fontsize=9.5, labelpad=18)
    ticks = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)

axes[-1].set_xlabel("Position in the policy (segment number)", fontsize=10)

handles = [Patch(facecolor=COLOURS[c], label=("none" if c == "none" else c))
           for c in PRIORITY]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8,
           frameon=False, bbox_to_anchor=(0.5, -0.17))

save(fig, "fig7_policy_map.png")
