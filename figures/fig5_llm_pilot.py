"""
Fig. 5 - LLM pilot on 50 OPP-115 segments.

Left panel:  micro-averaged precision / recall / F1 for Claude Haiku 4.5
             (zero-shot) against the Logistic Regression baseline.
Right panel: gold labels each model recovered, per category, out of the
             gold labels present in the 50-segment sample.

Numbers come from score_pilot.py.
Run:  python3.12 fig5_llm_pilot.py
"""

import numpy as np
from common_style import apply_style, save, BLUE, ORANGE
import matplotlib.pyplot as plt

apply_style(base_size=10)

# ---- left panel: micro-averaged scores
METRICS = ["Precision", "Recall", "F1"]
LLM      = [0.839, 0.812, 0.825]
BASELINE = [0.807, 0.719, 0.760]

# ---- right panel: gold labels found per category
# category, LLM found, baseline found, gold labels in sample
PER_CAT = [
    ("First Party\nCollection/Use",        11, 10, 14),
    ("Third Party\nSharing/Collection",     7,  6,  8),
    ("User Choice/\nControl",               5,  6,  7),
    ("User Access,\nEdit, Deletion",        7,  5,  8),
    ("Data Retention",                      3,  1,  3),
    ("Data Security",                       4,  3,  4),
    ("Policy Change",                       4,  4,  4),
    ("Do Not Track",                        3,  2,  3),
    ("International and\nSpecific Audiences", 4, 5, 5),
    ("Other",                               4,  4,  8),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2),
                               gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.45})

# ---- left
x = np.arange(len(METRICS))
w = 0.36
b1 = ax1.bar(x - w/2, LLM,      w, color=BLUE,   label="Haiku 4.5, zero-shot")
b2 = ax1.bar(x + w/2, BASELINE, w, color=ORANGE, label="Logistic Regression")
for bars in (b1, b2):
    for r in bars:
        ax1.text(r.get_x() + r.get_width()/2, r.get_height() + 0.015,
                 f"{r.get_height():.3f}", ha="center", fontsize=8)
ax1.set_xticks(x)
ax1.set_xticklabels(METRICS, fontsize=10)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("Micro-averaged, 50 segments", fontsize=9.5)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=8.5, frameon=False)

# ---- right
labels = [p[0] for p in PER_CAT]
y = np.arange(len(PER_CAT))
h = 0.36
ax2.barh(y - h/2, [p[1] for p in PER_CAT], h, color=BLUE)
ax2.barh(y + h/2, [p[2] for p in PER_CAT], h, color=ORANGE)
for i, (_, llm, base, gold) in enumerate(PER_CAT):
    ax2.text(llm + 0.15,  y[i] - h/2, str(llm),  va="center", fontsize=8)
    ax2.text(base + 0.15, y[i] + h/2, str(base), va="center", fontsize=8)
    ax2.text(16.2, y[i], f"of {gold}", va="center", fontsize=8, color="#555555")
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=8)
ax2.invert_yaxis()
ax2.set_xlim(0, 18)
ax2.set_xlabel("Gold labels found (true positives)", fontsize=10)

save(fig, "fig5_llm_pilot.png")
