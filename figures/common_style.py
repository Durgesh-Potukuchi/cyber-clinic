"""
Shared plotting style for all Cyber Clinic paper figures.

Every figure script imports from here so colours, fonts and output
settings stay identical across the paper. Change a value here and
re-run the scripts to update every figure at once.
"""

import matplotlib
matplotlib.use("Agg")          # no display needed; write straight to file
import matplotlib.pyplot as plt

# Colours used throughout the paper
BLUE   = "#2F5D8A"   # Logistic Regression, primary series
ORANGE = "#D98324"   # Linear SVM, secondary series
GREY   = "#8A8A8A"   # surface-feature control, "not assessed"
RED    = "#C7402A"   # misses, warnings
TEAL   = "#2D7D8C"   # third series
SAGE   = "#8FB8A8"   # fourth series

# Output settings for print-quality figures
DPI = 200
FONT_FAMILY = "DejaVu Sans"   # change to "Times New Roman" to match body text


def apply_style(base_size=10):
    """Call once at the top of each figure script."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": base_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    })


def save(fig, filename):
    """Save and report, so you can see what was written."""
    fig.savefig(filename)
    plt.close(fig)
    print("wrote", filename)
