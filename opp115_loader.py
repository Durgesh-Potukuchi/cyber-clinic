from pathlib import Path
import os
import csv
import json
import re

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "opp115" / "OPP-115")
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
            if len(row) < 7:
                continue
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
