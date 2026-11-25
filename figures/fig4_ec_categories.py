"""
Fig. 4 - Dark-pattern instances per category in EC, and the share missed.

Left panel:  how many instances of each dark-pattern type EC contains.
Right panel: what percentage of them Logistic Regression misses.

Numbers come from export_errors.py on the stratified EC setup.
Run:  python3.12 fig4_ec_categories.py
"""

import numpy as np
from common_style import apply_style, save, BLUE, RED
import matplotlib.pyplot as plt

apply_style(base_size=10)

# category, total instances, number missed
DATA = [
    ("Scarcity",      418,  5),
    ("Social Proof",  312, 15),
    ("Urgency",       210, 19),
    ("Misdirection",  195, 41),
    ("Obstruction",    27,  4),
    ("Sneaking",       12,  6),
    ("Forced Action",   4,  4),
]

labels  = [d[0] for d in DATA]
totals  = [d[1] for d in DATA]
missed  = [d[2] for d in DATA]
pct     = [100.0 * m / t for _, t, m in DATA]
y = np.arange(len(DATA))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)

# ---- left: how many instances exist
ax1.barh(y, totals, color=BLUE, height=0.6)
for i, v in enumerate(totals):
    ax1.text(v + 8, y[i], str(v), va="center", fontsize=9)
ax1.set_xlabel("Dark-pattern texts", fontsize=10)
ax1.set_xlim(0, 500)
ax1.invert_yaxis()
ax1.set_yticks(y)
ax1.set_yticklabels(labels, fontsize=9.5)

# ---- right: what share of them is missed
ax2.barh(y, pct, color=RED, height=0.6)
for i, (p, m, t) in enumerate(zip(pct, missed, totals)):
    ax2.text(p + 2, y[i], f"{m} of {t}", va="center", fontsize=9)
ax2.set_xlabel("Missed by Logistic Regression (%)", fontsize=10)
ax2.set_xlim(0, 130)

save(fig, "fig4_ec_categories.png")
