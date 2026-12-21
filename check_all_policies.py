from pathlib import Path
import os
import csv
from collections import Counter
from opp115_loader import ROOT, get_segments, get_annotations, check_span, clean

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
def stems(folder, ext):
    names = os.listdir(folder)
    return set(n[:-len(ext)] for n in names if n.endswith(ext))


raw = stems(os.path.join(ROOT, "annotations"), ".csv")
html = stems(os.path.join(ROOT, "sanitized_policies"), ".html")
print("annotations:", len(raw), "sanitized policies:", len(html))
print("in annotations but not sanitized:", sorted(raw - html))
print("in sanitized but not annotations:", sorted(html - raw))
for t in ["0.5", "0.75", "1.0"]:
    folder = os.path.join(ROOT, "consolidation", "threshold-" + t + "-overlap-similarity")
    cons = stems(folder, ".csv")
    print("consolidation", t, ":", len(cons), "files, missing:", sorted(raw - cons))

policies = sorted(raw & html)

summary = []
span_totals = Counter()
problems = []
agreement = Counter()
label_counts = Counter()
annotator_counts = Counter()
total_segments = 0
total_rows = 0
no_annotation = 0
no_agreed = 0
empty_segments = 0
out_of_range = 0
failed = []

for policy in policies:
    try:
        segments = get_segments(policy)
        rows = get_annotations(policy, "raw")
    except Exception as e:
        failed.append(policy)
        print("could not read", policy, "-", e)
        continue

    total_segments += len(segments)
    total_rows += len(rows)
    empty_segments += sum(1 for s in segments if clean(s) == "")
    annotators = set(r["annotator"] for r in rows)
    annotator_counts[len(annotators)] += 1

    per_segment = {}
    policy_spans = Counter()
    for r in rows:
        if r["segment"] >= len(segments):
            out_of_range += 1
            continue
        per_segment.setdefault(r["segment"], {}).setdefault(r["category"], set()).add(r["annotator"])
        for name, info in r["attributes"].items():
            result = check_span(segments[r["segment"]], info)
            policy_spans[result] += 1
            if result in ("mismatch", "found at other place"):
                problems.append((policy, r["id"], name, result))
    span_totals.update(policy_spans)

    for seg_id in range(len(segments)):
        cats = per_segment.get(seg_id, {})
        agreed = [c for c in cats if len(cats[c]) >= 2]
        if len(cats) == 0:
            no_annotation += 1
        elif len(agreed) == 0:
            no_agreed += 1
        for c in cats:
            agreement[len(cats[c])] += 1
        for c in agreed:
            label_counts[c] += 1

    summary.append([policy, len(segments), len(rows), len(annotators),
                    policy_spans["exact"], policy_spans["same after removing tags"],
                    policy_spans["no span"],
                    policy_spans["found at other place"] + policy_spans["mismatch"]])

print()
print("policies read:", len(summary), "failed:", failed)
print("total segments:", total_segments, "empty segments:", empty_segments)
print("total annotation rows:", total_rows)
print("policies by number of annotators:", dict(annotator_counts))
print("segment ids out of range:", out_of_range)

print()
print("span check:", dict(span_totals))
for p in problems[:10]:
    print("problem:", p)
print("number of problems:", len(problems))

print()
pairs = sum(agreement.values())
agreed_pairs = sum(v for k, v in agreement.items() if k >= 2)
print("segment-category pairs:", pairs)
print("by number of annotators:", dict(sorted(agreement.items())))
print("pairs with at least 2 annotators:", agreed_pairs, "(%d%%)" % round(100 * agreed_pairs / pairs))
print("segments with no annotation at all:", no_annotation)
print("segments annotated but no category with 2+ annotators:", no_agreed)

print()
print("segments per category (at least 2 annotators):")
for c, n in label_counts.most_common():
    print(" ", c, n)

os.makedirs(PROCESSED, exist_ok=True)
out_path = os.path.join(PROCESSED, "policy_summary.csv")
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["policy", "segments", "rows", "annotators", "span_exact",
                "span_after_tags", "span_none", "span_problem"])
    w.writerows(summary)
print()
print("saved", out_path)
