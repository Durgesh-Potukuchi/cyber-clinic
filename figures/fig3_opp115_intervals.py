"""
Fig. 3 - Per-category F1 on OPP-115 with 95% bootstrap intervals.

This is the dot-and-whisker chart. Each row is one of the ten OPP-115
categories. The marker is the F1 score; the horizontal line is the 95%
bootstrap interval (1,000 resamples of the 115 policies).

Numbers come from baseline_opp115.py and bootstrap_ci.py.
Run:  python3.12 fig3_opp115_intervals.py
"""

import numpy as np
from common_style import apply_style, save, BLUE, ORANGE
import matplotlib.pyplot as plt

apply_style(base_size=10)

# ----------------------------------------------------------------- data
# category, LR F1, LR low, LR high, SVM F1, SVM low, SVM high
DATA = [
    ("First Party Collection/Use",             0.813, 0.793, 0.831, 0.818, 0.798, 0.836),
    ("Third Party Sharing/Collection",         0.808, 0.783, 0.828, 0.821, 0.800, 0.841),
    ("User Choice/Control",                    0.686, 0.637, 0.727, 0.679, 0.629, 0.722),
    ("User Access, Edit\nand Deletion",        0.735, 0.684, 0.784, 0.736, 0.673, 0.793),
    ("Data Retention",                         0.508, 0.370, 0.637, 0.374, 0.251, 0.508),
    ("Data Security",                          0.766, 0.723, 0.805, 0.760, 0.711, 0.802),
    ("Policy Change",                          0.791, 0.742, 0.836, 0.881, 0.842, 0.919),
    ("Do Not Track",                           0.949, 0.889, 1.000, 0.912, 0.822, 0.979),
    ("International and\nSpecific Audiences",  0.872, 0.843, 0.899, 0.868, 0.833, 0.898),
    ("Other",                                  0.721, 0.701, 0.741, 0.714, 0.691, 0.735),
]

labels = [row[0] for row in DATA]
y = np.arange(len(DATA))
offset = 0.17   # vertical gap between the two models

fig, ax = plt.subplots(figsize=(7.2, 5.0))

for i, (_, lr, lr_lo, lr_hi, sv, sv_lo, sv_hi) in enumerate(DATA):
    # Logistic Regression, plotted slightly above centre
    ax.plot([lr_lo, lr_hi], [y[i] + offset, y[i] + offset], color=BLUE, lw=1.3, zorder=2)
    ax.plot([lr_lo, lr_lo], [y[i] + offset - 0.07, y[i] + offset + 0.07], color=BLUE, lw=1.3)
    ax.plot([lr_hi, lr_hi], [y[i] + offset - 0.07, y[i] + offset + 0.07], color=BLUE, lw=1.3)
    ax.plot(lr, y[i] + offset, "o", color=BLUE, ms=6, zorder=3)

    # Linear SVM, plotted slightly below centre
    ax.plot([sv_lo, sv_hi], [y[i] - offset, y[i] - offset], color=ORANGE, lw=1.3, zorder=2)
    ax.plot([sv_lo, sv_lo], [y[i] - offset - 0.07, y[i] - offset + 0.07], color=ORANGE, lw=1.3)
    ax.plot([sv_hi, sv_hi], [y[i] - offset - 0.07, y[i] - offset + 0.07], color=ORANGE, lw=1.3)
    ax.plot(sv, y[i] - offset, "^", color=ORANGE, ms=6, zorder=3)

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()                    # first category at the top
ax.set_xlim(0.2, 1.03)
ax.set_xlabel("F1 with 95% bootstrap interval (policies resampled)", fontsize=10)
ax.xaxis.grid(True, color="#DDDDDD", lw=0.7)
ax.set_axisbelow(True)

# legend built by hand so the marker shapes match the plot
ax.plot([], [], "o", color=BLUE,   label="Logistic Regression")
ax.plot([], [], "^", color=ORANGE, label="Linear SVM")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2,
          frameon=False, fontsize=10)

save(fig, "fig3_opp115_intervals.png")
