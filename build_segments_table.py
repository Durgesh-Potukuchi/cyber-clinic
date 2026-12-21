from pathlib import Path
import os
import csv
import random
from collections import Counter
from opp115_loader import ROOT, get_segments, get_annotations, clean

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
N_FOLDS = 5

CATEGORIES = [
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "User Choice/Control",
    "User Access, Edit and Deletion",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "Do Not Track",
    "International and Specific Audiences",
    "Other",
]

names = os.listdir(os.path.join(ROOT, "annotations"))
policies = sorted(n[:-4] for n in names if n.endswith(".csv"))

table = []
policy_counts = {}
for policy in policies:
    segments = get_segments(policy)
    rows = get_annotations(policy, "raw")

    per_segment = {}
    for r in rows:
        if r["category"] not in CATEGORIES:
            print("unknown category:", r["category"], policy)
        per_segment.setdefault(r["segment"], {}).setdefault(r["category"], set()).add(r["annotator"])

    policy_counts[policy] = Counter()
    for seg_id, seg in enumerate(segments):
        cats = per_segment.get(seg_id, {})
        labels = [1 if len(cats.get(c, ())) >= 2 else 0 for c in CATEGORIES]
        for c, value in zip(CATEGORIES, labels):
            policy_counts[policy][c] += value
        table.append({
            "policy": policy,
            "segment_id": seg_id,
            "labels": labels,
            "clean_text": clean(seg),
            "raw_text": seg,
        })

# policy level folds: try some seeds and keep the one where the smallest
# category count in any fold is as large as possible
best_seed = None
best_score = -1
for seed in range(200):
    order = policies[:]
    random.Random(seed).shuffle(order)
    fold_counts = [Counter() for _ in range(N_FOLDS)]
    for i, policy in enumerate(order):
        fold_counts[i % N_FOLDS].update(policy_counts[policy])
    score = min(fold_counts[f][c] for f in range(N_FOLDS) for c in CATEGORIES)
    if score > best_score:
        best_score = score
        best_seed = seed

order = policies[:]
random.Random(best_seed).shuffle(order)
fold_of = {policy: i % N_FOLDS for i, policy in enumerate(order)}
print("seed:", best_seed, "smallest category count in a fold:", best_score)

os.makedirs(PROCESSED, exist_ok=True)
out_path = os.path.join(PROCESSED, "opp115_segments.csv")
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["policy", "segment_id", "fold", "n_labels"] + CATEGORIES + ["clean_text", "raw_text"])
    for t in table:
        w.writerow([t["policy"], t["segment_id"], fold_of[t["policy"]], sum(t["labels"])]
                   + t["labels"] + [t["clean_text"], t["raw_text"]])
print("saved", out_path, "rows:", len(table))

print()
print("segments per fold:", dict(sorted(Counter(fold_of[t["policy"]] for t in table).items())))
print("policies per fold:", dict(sorted(Counter(fold_of.values()).items())))
print("segments with no agreed label:", sum(1 for t in table if sum(t["labels"]) == 0))
print()
print("positives per category in each fold:")
for j, c in enumerate(CATEGORIES):
    per_fold = [0] * N_FOLDS
    for t in table:
        per_fold[fold_of[t["policy"]]] += t["labels"][j]
    print(" ", c, per_fold)
