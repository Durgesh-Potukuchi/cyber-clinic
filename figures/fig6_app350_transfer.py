"""
Fig. 6 - Transfer to APP-350 under the performed-practice crosswalk.

Two panels, one per OPP-115 category that the crosswalk covers. Each shows
precision, recall and F1 for the OPP-115 classifier applied to APP-350 with
no retraining, over all 350 policies and over the clean test split. The
dashed line marks the in-domain F1 from Table 2.

Numbers come from test_on_app350.py.
Run:  python3.12 fig6_app350_transfer.py
"""

import numpy as np
from common_style import apply_style, save, BLUE, ORANGE
import matplotlib.pyplot as plt

apply_style(base_size=10)

PANELS = {
    "First Party Collection/Use": {
        "all":      (0.452, 0.736, 0.560),
        "testonly": (0.474, 0.730, 0.575),
        "indomain": 0.813,
    },
    "Third Party Sharing/Collection": {
        "all":      (0.169, 0.639, 0.267),
        "testonly": (0.165, 0.681, 0.266),
        "indomain": 0.808,
    },
}

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
x = np.arange(3)
w = 0.36

for ax, (title, d) in zip(axes, PANELS.items()):
    b1 = ax.bar(x - w/2, d["all"],      w, color=BLUE,   label="All 350 policies")
    b2 = ax.bar(x + w/2, d["testonly"], w, color=ORANGE, label="Test split, non-synthetic")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.02,
                    f"{r.get_height():.2f}", ha="center", fontsize=8.5)

    ax.axhline(d["indomain"], color="#444444", ls="--", lw=0.9)
    ax.text(-0.45, d["indomain"] + 0.02, "in-domain F1 (OPP-115)",
            ha="left", fontsize=7.5, color="#444444")

    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "F1"], fontsize=10)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylim(0, 1.0)

axes[0].set_ylabel("Score", fontsize=10)
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=2, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, -0.09))

save(fig, "fig6_app350_transfer.png")
