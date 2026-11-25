# Figure scripts

Python code that generates every figure in the Cyber Clinic paper. Each
script writes one PNG into this folder.

## Running them

    cd figure_scripts
    python3.12 fig1_overview.py
    python3.12 fig3_opp115_intervals.py
    python3.12 fig4_ec_categories.py
    python3.12 fig5_llm_pilot.py
    python3.12 fig6_app350_transfer.py
    python3.12 fig7_policy_map.py

Or all at once:

    for f in fig*.py; do python3.12 "$f"; done

Needs matplotlib and numpy, both already in the project environment.

## What each one draws

| Script | Figure | Source of the numbers |
|---|---|---|
| `fig1_overview.py` | Fig. 1, pipeline diagram | none, hand-drawn in code |
| `fig3_opp115_intervals.py` | Fig. 3, per-category F1 with bootstrap intervals | `baseline_opp115.py`, `bootstrap_ci.py` |
| `fig4_ec_categories.py` | Fig. 4, EC instances and miss rates | `export_errors.py` |
| `fig5_llm_pilot.py` | Fig. 5, LLM pilot scores and per-category recovery | `score_pilot.py` |
| `fig6_app350_transfer.py` | Fig. 6, APP-350 transfer | `test_on_app350.py` |
| `fig7_policy_map.py` | Fig. 7, predicted categories across three policies | `demo_policy.py` |

Figure 2 is the prompt box, set as text in the manuscript rather than drawn.

## Changing the look

`common_style.py` holds the colours, font and DPI used by every script.
Edit it there and re-run to change all the figures at once. To match the
manuscript body text, set `FONT_FAMILY = "Times New Roman"`.

## Where the numbers live

Figures 3 to 6 carry their numbers inline, copied from the result files
listed above, so each script runs on its own. When a result changes,
update the data block at the top of the matching script.

`fig7_policy_map.py` is the exception: it reads per-segment predictions
from CSV when they are available. Point it at them with

    export CYBER_CLINIC_DEMO_DIR="D:/Cyber Clinic/Data/demo_policies"

expecting `meta_predictions.csv`, `google_predictions.csv` and
`x_predictions.csv`, each with `segment_index,category` columns. Without
that variable the script falls back to a seeded stand-in pattern so it
still runs; the figure then shows the layout rather than the real
predictions.
