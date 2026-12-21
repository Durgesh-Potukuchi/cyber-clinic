from pathlib import Path
import os
import sys
import csv
import json
import re
from collections import Counter

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "opp115" / "OPP-115")
POLICY = "1017_sci-news.com"
SOURCE = "raw"  # raw, 0.5, 0.75 or 1.0

if len(sys.argv) > 1:
    SOURCE = sys.argv[1]
if len(sys.argv) > 2:
    POLICY = sys.argv[2]

if SOURCE not in ("raw", "0.5", "0.75", "1.0"):
    print("source must be raw, 0.5, 0.75 or 1.0")
    sys.exit()


def get_segments(policy):
    path = os.path.join(ROOT, "sanitized_policies", policy + ".html")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return text.split("|||")


def get_annotations(policy, source):
    if source == "raw":
        path = os.path.join(ROOT, "annotations", policy + ".csv")
    else:
        folder = "threshold-" + source + "-overlap-similarity"
        path = os.path.join(ROOT, "consolidation", folder, policy + ".csv")

    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            rows.append({
                "id": row[0],
                "annotator": row[2],
                "segment": int(row[4]),
                "category": row[5],
                "attributes": json.loads(row[6]),
            })
    return rows


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())


def check_span(segment, info):
    selected = info.get("selectedText")
    start = info.get("startIndexInSegment", -1)
    end = info.get("endIndexInSegment", -1)

    if selected in (None, "null", "Not selected") or start < 0 or end <= start:
        return "no span"

    part = segment[start:end]
    if part == selected:
        return "exact"
    if clean(part) == clean(selected):
        return "same after removing tags"
    if selected in segment:
        return "found at other place"
    return "mismatch"


segments = get_segments(POLICY)
rows = get_annotations(POLICY, SOURCE)

print(POLICY, SOURCE)
print("segments:", len(segments))
for i, seg in enumerate(segments):
    print(i, clean(seg)[:70])

print()
print("annotation rows:", len(rows))
print("by annotator:", dict(Counter(r["annotator"] for r in rows)))
print("by category:", dict(Counter(r["category"] for r in rows)))
consolidated = [r for r in rows if r["id"].startswith("C")]
print("consolidated rows:", len(consolidated))

print()
print("categories per segment (number of different annotators):")
per_segment = {}
for r in rows:
    seg = r["segment"]
    cat = r["category"]
    per_segment.setdefault(seg, {}).setdefault(cat, set()).add(r["annotator"])
for seg_id in sorted(per_segment):
    print(seg_id, {cat: len(a) for cat, a in per_segment[seg_id].items()})

print()
results = Counter()
for r in rows:
    if r["segment"] >= len(segments):
        print("segment id out of range:", r["id"])
        continue
    for name, info in r["attributes"].items():
        result = check_span(segments[r["segment"]], info)
        results[result] += 1
        if result in ("mismatch", "found at other place"):
            print("problem:", r["id"], name, result)
print("span check:", dict(results))