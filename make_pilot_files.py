from pathlib import Path
import os
import random
import pandas as pd
from opp115_loader import get_segments, get_annotations, check_span

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
PILOT = os.path.join(PROCESSED, "pilot")
N_SEGMENTS = 50
PER_CATEGORY = 3
BATCH = 5
SEED = 42
MAX_LEN = 1500

DEFINITIONS = [
    ("First Party Collection/Use", "how and why the service collects and uses user information"),
    ("Third Party Sharing/Collection", "how user information is shared with, or collected by, third parties"),
    ("User Choice/Control", "the choices and control options available to users"),
    ("User Access, Edit and Deletion", "whether and how users can access, edit or delete their information"),
    ("Data Retention", "how long user information is stored"),
    ("Data Security", "how user information is protected"),
    ("Policy Change", "whether and how users are informed about changes to the privacy policy"),
    ("Do Not Track", "whether and how Do Not Track signals are honoured"),
    ("International and Specific Audiences", "practices that apply only to a specific group of users, such as children or residents of a region"),
    ("Other", "introductory or general text, contact details, and anything not covered by the other categories"),
]

INSTRUCTIONS = """You are labelling paragraphs (segments) of website privacy policies. For each segment, decide which of the categories below apply. A segment can have no category, one category or several.

Categories:
%s

For every category you choose, copy ONE sentence (or part of a sentence) from the segment as evidence. The evidence must be copied exactly, word for word, from the segment. Do not paraphrase, do not shorten the wording and do not add words.

Answer with JSON only, with no other text, in this format:
[{"id": "S01", "categories": [{"category": "Data Retention", "evidence": "words copied exactly from the segment"}]}]

If the evidence contains a double quote character, write it as \\" so that the JSON stays valid. Use exactly the category names above. If no category applies, use an empty list for categories. Return one entry for every segment id.
""" % "\n".join("- %s: %s" % d for d in DEFINITIONS)

os.makedirs(PILOT, exist_ok=True)
seg = pd.read_csv(os.path.join(PROCESSED, "opp115_segments.csv"))
seg = seg[(seg["n_labels"] > 0) & (seg["clean_text"].str.len() <= MAX_LEN)].reset_index(drop=True)
CATEGORIES = list(seg.columns[4:14])

# a few segments for every category, then random ones, then a shuffled order
chosen = []
for c in CATEGORIES:
    pool = seg[(seg[c] == 1) & (~seg.index.isin(chosen))]
    chosen += list(pool.sample(n=min(PER_CATEGORY, len(pool)), random_state=SEED).index)
rest = seg[~seg.index.isin(chosen)]
chosen += list(rest.sample(n=min(len(rest), max(0, N_SEGMENTS - len(chosen))), random_state=SEED).index)
pilot = seg.loc[chosen].sample(frac=1, random_state=SEED).reset_index(drop=True)
pilot["pilot_id"] = ["S%02d" % (i + 1) for i in range(len(pilot))]

pred = pd.read_csv(os.path.join(PROCESSED, "opp115_predictions.csv"))
pred = pred[pred["model"] == "LogReg"]
pilot = pilot.merge(pred[["policy", "segment_id"] + ["pred_" + c for c in CATEGORIES]], on=["policy", "segment_id"], how="left")
pilot["gold_labels"] = pilot.apply(lambda r: "; ".join(c for c in CATEGORIES if r[c] == 1), axis=1)
pilot["baseline_pred"] = pilot.apply(lambda r: "; ".join(c for c in CATEGORIES if r["pred_" + c] == 1), axis=1)

# gold evidence: the text the annotators highlighted for the gold categories of each segment
spans = []
for policy, part in pilot.groupby("policy"):
    try:
        segments = get_segments(policy)
        rows = get_annotations(policy, "raw")
    except FileNotFoundError:
        print("no raw files for", policy, "- gold spans skipped")
        continue
    for _, p in part.iterrows():
        gold = [c for c in CATEGORIES if p[c] == 1]
        seen = set()
        for r in rows:
            if r["segment"] != p["segment_id"] or r["category"] not in gold:
                continue
            for name, info in r["attributes"].items():
                if check_span(segments[r["segment"]], info) in ("exact", "same after removing tags"):
                    key = (r["category"], info["selectedText"])
                    if key not in seen:
                        seen.add(key)
                        spans.append([p["pilot_id"], r["category"], info["selectedText"]])

pilot[["pilot_id", "policy", "segment_id", "gold_labels", "baseline_pred", "clean_text"]].to_csv(
    os.path.join(PILOT, "pilot_segments.csv"), index=False, encoding="utf-8")
pd.DataFrame(spans, columns=["pilot_id", "category", "selected_text"]).to_csv(
    os.path.join(PILOT, "pilot_gold_spans.csv"), index=False, encoding="utf-8")

# the prompts: five segments each
with open(os.path.join(PILOT, "pilot_prompts.txt"), "w", encoding="utf-8") as f:
    n_prompts = (len(pilot) + BATCH - 1) // BATCH
    for b in range(n_prompts):
        part = pilot.iloc[b * BATCH:(b + 1) * BATCH]
        f.write("=== PROMPT %d of %d ===\n" % (b + 1, n_prompts))
        f.write(INSTRUCTIONS + "\nSegments:\n\n")
        for _, p in part.iterrows():
            f.write("[%s]\n%s\n\n" % (p["pilot_id"], p["clean_text"]))
        f.write("\n")

info = os.path.join(PILOT, "pilot_run_info.txt")
if not os.path.exists(info):
    with open(info, "w", encoding="utf-8") as f:
        f.write("Fill this in before you start. It goes into the report.\n\n"
                "Model name and version:\nInterface (app, website or API):\nDate of the run:\n"
                "Settings if known (temperature, search or tools switched on or off):\n"
                "Number of prompts sent and any retries:\nNotes:\n")

print("segments:", len(pilot), " gold spans:", len(spans), " prompts:", n_prompts)
print("gold labels per category:")
for c in CATEGORIES:
    print("   %-38s %d" % (c, int((pilot[c] == 1).sum())))
print("files are in", PILOT)
