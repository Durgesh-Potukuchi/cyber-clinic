import os
import re
import json
import pandas as pd
from evidence_validator import check_quote

PROCESSED = r"D:\Cyber Clinic\Data\processed"
PILOT = os.path.join(PROCESSED, "pilot")
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]

CATEGORIES = ["First Party Collection/Use", "Third Party Sharing/Collection", "User Choice/Control",
              "User Access, Edit and Deletion", "Data Retention", "Data Security", "Policy Change",
              "Do Not Track", "International and Specific Audiences", "Other"]
LOOKUP = {c.lower(): c for c in CATEGORIES}

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def find_json(text):
    text = text.replace("```json", "").replace("```", "")
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "[":
            try:
                obj, end = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict) and "id" in obj[0]:
                return obj
    return None


def loose_parse(text):
    # used when the JSON is broken, for example when a copied quote contains double quotes that were not escaped
    items = []
    chunks = re.split(r'"id"\s*:\s*"(S\d+)"', text)
    for i in range(1, len(chunks), 2):
        cats = []
        for m in re.finditer(r'"category"\s*:\s*"([^"]*)"\s*,\s*"evidence"\s*:\s*"(.*?)"\s*\}', chunks[i + 1], flags=re.S):
            cats.append({"category": m.group(1), "evidence": m.group(2).replace('\\"', '"').replace("\\n", " ")})
        items.append({"id": chunks[i], "categories": cats})
    return items if items else None


def words(text):
    return set(re.findall(r"\w+", text.lower()))


seg = pd.read_csv(os.path.join(PILOT, "pilot_segments.csv"), keep_default_na=False).set_index("pilot_id")
spans_path = os.path.join(PILOT, "pilot_gold_spans.csv")
spans = pd.read_csv(spans_path, keep_default_na=False) if os.path.exists(spans_path) else pd.DataFrame(columns=["pilot_id", "category", "selected_text"])

info_path = os.path.join(PILOT, "pilot_run_info.txt")
if os.path.exists(info_path):
    say("RUN INFORMATION")
    say(open(info_path, encoding="utf-8").read().strip())
    say()

# ---------------------------------------------------------------- read the responses
text = open(os.path.join(PILOT, "pilot_responses.txt"), encoding="utf-8", errors="replace").read()
blocks = re.split(r"=== RESPONSE \d+ ===", text)[1:]
answers = {}
problems = []
loose = []
unknown = []
for number, block in enumerate(blocks, start=1):
    items = find_json(block)
    if items is None:
        items = loose_parse(block)
        if items is not None:
            loose.append(number)
    if items is None:
        problems.append(number)
        continue
    for item in items:
        pid = str(item.get("id", "")).strip().upper()
        found = []
        for entry in item.get("categories", []):
            if isinstance(entry, str):
                entry = {"category": entry, "evidence": ""}
            name = str(entry.get("category", "")).strip()
            if name.lower() in LOOKUP:
                found.append((LOOKUP[name.lower()], str(entry.get("evidence", ""))))
            else:
                unknown.append((pid, name))
        answers[pid] = found

say("RESPONSES")
say("response blocks: %d, could not be read: %s" % (len(blocks), problems if problems else "none"))
if loose:
    say("blocks read with the loose reader because the JSON was broken (quotes inside a quote): %s" % loose)
missing = [p for p in seg.index if p not in answers]
say("segments answered: %d of %d. Missing: %s" % (len(answers), len(seg), missing if missing else "none"))
if unknown:
    say("category names that are not in the list (ignored): %s" % unknown[:10])


# ---------------------------------------------------------------- category scores
def score(predicted):
    tp = fp = fn = 0
    per = {c: [0, 0, 0] for c in CATEGORIES}
    for pid in seg.index:
        gold = set(x for x in seg.loc[pid, "gold_labels"].split("; ") if x)
        pr = predicted.get(pid, set())
        for c in CATEGORIES:
            if c in gold and c in pr: per[c][0] += 1
            if c not in gold and c in pr: per[c][1] += 1
            if c in gold and c not in pr: per[c][2] += 1
    tp, fp, fn = [sum(v[i] for v in per.values()) for i in range(3)]
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f = 2 * p * r / (p + r) if p + r else 0
    return p, r, f, per


llm = {pid: set(c for c, e in answers.get(pid, [])) for pid in seg.index}
base = {pid: set(x for x in seg.loc[pid, "baseline_pred"].split("; ") if x) for pid in seg.index}
lp, lr, lf, lper = score(llm)
bp, br, bf, bper = score(base)
say()
say("CATEGORY SCORES ON THESE %d SEGMENTS (micro-averaged over segment and category pairs)" % len(seg))
say("%-28s %9s %7s %6s" % ("", "precision", "recall", "F1"))
say("%-28s %9.3f %7.3f %6.3f" % ("LLM (zero-shot)", lp, lr, lf))
say("%-28s %9.3f %7.3f %6.3f" % ("TF-IDF Logistic Regression", bp, br, bf))
say("(the baseline predictions are out-of-fold, from the cross-validation)")
say()
say("%-38s %-14s %-14s" % ("per category: true positives / false positives / false negatives", "LLM", "baseline"))
for c in CATEGORIES:
    say("%-38s %-14s %-14s" % (c, "/".join(map(str, lper[c])), "/".join(map(str, bper[c]))))

# ---------------------------------------------------------------- evidence
rows = []
for pid, found in answers.items():
    if pid not in seg.index:
        continue
    gold = set(x for x in seg.loc[pid, "gold_labels"].split("; ") if x)
    for c, evidence in found:
        status, s = check_quote(seg.loc[pid, "clean_text"], evidence)
        rows.append({"pilot_id": pid, "category": c, "correct_category": "yes" if c in gold else "no",
                     "evidence": evidence, "status": status, "score": round(s, 2), "manual_label": "", "note": ""})
ev = pd.DataFrame(rows)

# keep the manual labels from an earlier run
review_path = os.path.join(PILOT, "pilot_evidence_review.csv")
if os.path.exists(review_path) and len(ev):
    old = pd.read_csv(review_path, keep_default_na=False, dtype=str)
    key = lambda d: d["pilot_id"] + "|" + d["category"] + "|" + d["evidence"]
    labels = dict(zip(key(old), zip(old["manual_label"], old["note"])))
    ev["manual_label"] = [labels.get(k, ("", ""))[0] for k in key(ev)]
    ev["note"] = [labels.get(k, ("", ""))[1] for k in key(ev)]

say()
say("EVIDENCE: %d quotes returned for %d segments" % (len(ev), len(answers)))
if len(ev):
    counts = ev["status"].value_counts()
    for s in ["exact", "normalized", "fuzzy", "not found", "empty"]:
        say("   %-12s %3d  (%.0f%%)" % (s, counts.get(s, 0), 100 * counts.get(s, 0) / len(ev)))
    unsupported = int(counts.get("not found", 0) + counts.get("empty", 0))
    say("   unsupported (not found or empty): %d of %d (%.0f%%)" % (unsupported, len(ev), 100 * unsupported / len(ev)))
    right = ev[ev["correct_category"] == "yes"]
    say("   among quotes with the right category: %d, unsupported %d" % (len(right), int(right["status"].isin(["not found", "empty"]).sum())))
    say()
    say("share of quotes accepted at each close-match threshold (current setting is 0.85):")
    for t in THRESHOLDS:
        accepted = ev["status"].isin(["exact", "normalized"]) | (ev["score"] >= t)
        say("   threshold %.2f: %3d of %d accepted (%.0f%%)" % (t, int(accepted.sum()), len(ev), 100 * accepted.mean()))

    # does the quote overlap the text the annotators highlighted?
    hits = tot = 0
    for _, r in right.iterrows():
        if r["status"] in ("not found", "empty"):
            continue
        gold_spans = spans[(spans["pilot_id"] == r["pilot_id"]) & (spans["category"] == r["category"])]["selected_text"].tolist()
        if not gold_spans:
            continue
        tot += 1
        ev_words = words(r["evidence"])
        found = False
        for g in gold_spans:
            gold_words = words(g)
            shared = len(ev_words & gold_words)
            if len(ev_words) and len(gold_words) and (shared >= 0.5 * len(ev_words) or shared >= 0.5 * len(gold_words)):
                found = True
        if found:
            hits += 1
    say()
    say("quotes (right category, found in the segment) that overlap an annotator highlight (half of the quote is inside the highlight, or half of the highlight is inside the quote): %d of %d" % (hits, tot))
    say("(annotator highlights are partial, so a low number is not proof of a bad quote)")

    # after manual labelling
    labelled = ev[ev["manual_label"].str.strip() != ""]
    if len(labelled):
        say()
        say("MANUAL LABELS: faithful / paraphrase / fabricated")
        for t in THRESHOLDS:
            acc = ev["status"].isin(["exact", "normalized"]) | (ev["score"] >= t)
            cells = []
            for lab in ["faithful", "paraphrase", "fabricated"]:
                part = labelled["manual_label"].str.strip().str.lower() == lab
                n = int(part.sum())
                cells.append("%s %d/%d accepted" % (lab, int(acc[labelled.index[part]].sum()) if n else 0, n))
            say("   threshold %.2f:  %s" % (t, "   ".join(cells)))
        say("choose the threshold that accepts the faithful quotes and rejects paraphrased and fabricated ones")
    else:
        say()
        say("Next: open pilot_evidence_review.csv and fill the manual_label column (faithful, paraphrase or fabricated), then run this script again.")

    ev.to_csv(review_path, index=False, encoding="utf-8-sig")

with open(os.path.join(PILOT, "pilot_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
say()
say("saved " + os.path.join(PILOT, "pilot_results.txt"))
