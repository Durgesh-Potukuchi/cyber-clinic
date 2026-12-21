import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from pathlib import Path
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from ec_loader import load_ec

PROCESSED = str(Path(__file__).resolve().parent.parent.parent / "Data" / "processed")
MATHUR_PATH = str(Path(__file__).resolve().parent.parent.parent / "Data" / "raw" / "mathur-dark-patterns" / "data" / "final-dark-patterns" / "dark-patterns.csv")
N_BOOT = 1000
SEED = 7

print("=" * 70)
print("STEP 1: train a final EC classifier on ALL labelled EC data")
print("(this is a generalisation test, not a repeat of the EC cross-validation --")
print(" do not compare this model's score on EC itself to the baseline_ec.py results)")
print("=" * 70)

ec = load_ec()
print("EC rows loaded:", len(ec))

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(ec["text"].values, ec["label"].values)
print("final EC model trained on all", len(ec), "rows")

print()
print("=" * 70)
print("STEP 2: load Mathur et al.'s raw crawl data (known dark-pattern instances only)")
print("=" * 70)

mathur = pd.read_csv(MATHUR_PATH)
mathur = mathur.rename(columns={"Pattern String": "text", "Pattern Category": "category"})
mathur = mathur.dropna(subset=["text"]).reset_index(drop=True)
print("Mathur rows loaded:", len(mathur))
print("category counts:")
print(mathur["category"].value_counts().to_string())

print()
print("=" * 70)
print("STEP 3: check for exact-text overlap with the EC training data")
print("(EC's dataset was built from the same underlying crawl, so some overlap is expected)")
print("=" * 70)

ec_texts = set(t.strip().lower() for t in ec["text"])
mathur["in_ec_training_data"] = mathur["text"].str.strip().str.lower().isin(ec_texts)
overlap_n = int(mathur["in_ec_training_data"].sum())
print("Mathur rows whose exact text also appears in the EC dataset: %d of %d (%.1f%%)" %
      (overlap_n, len(mathur), 100 * overlap_n / len(mathur)))
print("(these rows are excluded from the 'held-out' results below, since the model may have")
print(" seen them during training; they are included in the 'all rows' results for comparison)")

print()
print("=" * 70)
print("STEP 4: apply the EC-trained model and measure recall")
print("(every row here is a known, real dark-pattern instance, so there is no 'not dark pattern'")
print(" class to measure precision against -- this is a recall-only generalisation test)")
print("=" * 70)

mathur["predicted_dark_pattern"] = model.predict(mathur["text"].values)

rng = np.random.default_rng(SEED)


def recall_with_ci(df, label):
    n = len(df)
    if n == 0:
        print("  %-14s n=0, skipped" % label)
        return
    caught = int(df["predicted_dark_pattern"].sum())
    point = caught / n
    boots = []
    idx_pool = df.index.to_numpy()
    preds = df["predicted_dark_pattern"].to_numpy()
    for _ in range(N_BOOT):
        sample = rng.integers(0, n, n)
        boots.append(preds[sample].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print("  %-14s n=%-5d caught=%-5d recall=%.3f  95%% CI [%.3f, %.3f]" % (label, n, caught, point, lo, hi))


print("\nOverall:")
recall_with_ci(mathur, "all rows")
recall_with_ci(mathur[~mathur["in_ec_training_data"]], "held-out only")

print("\nBy pattern category (all rows, matches the EC dataset's own 7 categories):")
for cat, group in mathur.groupby("category"):
    recall_with_ci(group, cat)

print("\nBy pattern category (held-out rows only):")
heldout = mathur[~mathur["in_ec_training_data"]]
for cat, group in heldout.groupby("category"):
    recall_with_ci(group, cat)

out_path = os.path.join(PROCESSED, "mathur_raw_transfer_results.csv")
mathur.to_csv(out_path, index=False, encoding="utf-8")
print("\nsaved per-row results to", out_path)

