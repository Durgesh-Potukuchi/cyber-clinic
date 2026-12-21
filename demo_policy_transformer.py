from pathlib import Path
import os
import re
import sys
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from policy_splitter import split_policy, clean_page_text

# so that characters such as bullets can be printed to the screen and to a file on Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
MODEL_DIR = os.path.join(PROCESSED, "transformer_full", "final_model")

# the paper reports the plain 0.5 cut-off, so the demo uses it too.
# set to True to use the per-category thresholds saved in settings.json instead.
USE_TUNED_THRESHOLDS = False

SAMPLE = """Privacy Policy

We collect your name, email address and phone number when you register. We also collect information about how you use our site through cookies.

We share your information with advertising partners and analytics providers.

You can opt out of marketing emails by clicking unsubscribe. You may request access to or deletion of your data by contacting privacy@example.com.

We keep your information for as long as your account is active.

We use encryption to protect your data.

We may change this policy from time to time and will post updates on this page."""


with open(os.path.join(MODEL_DIR, "settings.json"), encoding="utf-8") as f:
    settings = json.load(f)
categories = settings["categories"]
max_len = settings["max_len"]
if USE_TUNED_THRESHOLDS:
    thresholds = settings["thresholds"]
else:
    thresholds = [0.5] * len(categories)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
print("model:", settings["base_model"], "| categories:", len(categories))


def predict(texts):
    out = []
    for i in range(0, len(texts), 16):
        enc = tokenizer(texts[i:i + 16], truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        out.extend(torch.sigmoid(logits).tolist())
    return out


if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
else:
    text = SAMPLE
    print("(no file given, using the built-in sample policy)")

segments = split_policy(clean_page_text(text))
probs = predict(segments)
print("segments found:", len(segments))
print()

found = {c: 0 for c in categories}
for i, seg in enumerate(segments):
    print("Segment %d: %s%s" % (i + 1, seg[:110], "..." if len(seg) > 110 else ""))
    hits = [j for j in range(len(categories)) if probs[i][j] >= thresholds[j]]
    if not hits:
        j = max(range(len(categories)), key=lambda k: probs[i][k])
        print("    no category predicted (closest: %s, %.2f)" % (categories[j], probs[i][j]))
    if hits:
        sentences = re.split(r"(?<=[.!?])\s+", seg)
        sentence_probs = predict(sentences) if len(sentences) > 1 else None
    for j in hits:
        found[categories[j]] += 1
        print("    %-38s %.2f" % (categories[j], probs[i][j]))
        if sentence_probs:
            best = max(range(len(sentences)), key=lambda k: sentence_probs[k][j])
            print("        most likely sentence: " + sentences[best][:140])
    print()

print("Categories found in this policy:")
for c in categories:
    if found[c]:
        print("    %-38s in %d segment(s)" % (c, found[c]))
missing = [c for c in categories if found[c] == 0]
print()
print("Categories not found:", ", ".join(missing) if missing else "none")
print("These are model predictions. A category that is not found may still be present.")
