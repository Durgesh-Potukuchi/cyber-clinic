"""
Fig. 1 - Overview of the approach.

A box-and-arrow diagram of the four stages, drawn with matplotlib so it
regenerates from code rather than from a drawing tool. Edit the box text
in the calls at the bottom to change the figure.

Run:  python3.12 fig1_overview.py
"""

from common_style import apply_style, save, BLUE, ORANGE, GREY
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

apply_style(base_size=8)
GREEN = "#5B8C5A"

fig, ax = plt.subplots(figsize=(7.4, 3.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, title, lines, facecolour, edgecolour):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.25,rounding_size=0.8",
                 fc=facecolour, ec=edgecolour, lw=1.0))
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="center",
            fontsize=7.6, fontweight="bold")
    ax.text(x + w / 2, y + (h - 3.6) / 2, "\n".join(lines),
            ha="center", va="center", fontsize=6.3, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9))


def line(xs, ys):
    ax.plot(xs, ys, color="#333333", lw=0.9)


box(0.5, 24, 17, 18, "Corpora",
    ["OPP-115", "(115 website policies)", "EC dark-pattern set", "(2,356 texts)"],
    "#EEF3F8", BLUE)
box(0.5, 5, 17, 15, "Transfer corpora",
    ["APP-350", "(350 app policies)", "Mathur et al. crawl", "(1,818 instances)"],
    "#EEF3F8", BLUE)
box(21, 24, 18, 18, "(i) Preparation",
    ["Loading and span checks", "2-of-3 annotator label rule",
     "Policy-grouped 5-fold", "cross-validation"], "#F4F4F4", GREY)
box(43, 24, 18, 18, "(ii) Classification",
    ["TF-IDF + Logistic", "Regression / Linear SVM",
     "Surface-feature", "control classifier"], "#F4F4F4", GREY)
box(43, 5, 18, 15, "(iii) LLM pilot",
    ["Zero-shot prompt", "Category + verbatim", "quotation per label"],
    "#FFF6E5", ORANGE)
box(65, 5, 16, 15, "(iv) Validator",
    ["Exact match", "Normalised match", "Fuzzy match (\u03c4 = 0.85)"],
    "#FFF6E5", ORANGE)
box(85, 1, 14.5, 41, "Evaluation",
    ["Precision, recall, F1", "", "Bootstrap 95% CIs", "(1,000 resamples)", "",
     "Error analysis", "", "Cross-domain", "transfer (APP-350)", "",
     "Provenance audit", "(EC vs. raw crawl)"], "#EAF3E8", GREEN)

arrow(17.8, 33, 20.6, 33)
arrow(39.3, 33, 42.6, 33)
arrow(61.3, 33, 84.6, 33)
line([30, 30], [23.8, 12.5])
arrow(30, 12.5, 42.6, 12.5)
arrow(61.3, 12.5, 64.6, 12.5)
arrow(81.3, 12.5, 84.6, 12.5)
line([9, 9], [4.8, 2.4])
arrow(9, 2.4, 84.6, 2.4)
ax.text(50, 3.0, "classifiers from (ii) applied without retraining",
        fontsize=5.8, ha="center", va="bottom", color="#444444")

save(fig, "fig1_overview.png")
