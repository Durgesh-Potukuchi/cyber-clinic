from pathlib import Path
import os
import re
import sys
import joblib
from policy_splitter import split_policy, clean_page_text

# so that characters such as bullets can be printed to the screen and to a file on Windows
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
MODEL_PATH = os.path.join(PROCESSED, "final_model_opp115.joblib")

SAMPLE = """Privacy Policy

We collect your name, email address and phone number when you register. We also collect information about how you use our site through cookies.

We share your information with advertising partners and analytics providers.

You can opt out of marketing emails by clicking unsubscribe. You may request access to or deletion of your data by contacting privacy@example.com.

We keep your information for as long as your account is active.

We use encryption to protect your data.

We may change this policy from time to time and will post updates on this page."""


saved = joblib.load(MODEL_PATH)
model = saved["model"]
categories = saved["categories"]

if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
else:
    text = SAMPLE
    print("(no file given, using the built-in sample policy)")

segments = split_policy(clean_page_text(text))
probs = model.predict_proba(segments)
pred = model.predict(segments)
print("segments found:", len(segments))
print()

found = {c: 0 for c in categories}
for i, seg in enumerate(segments):
    print("Segment %d: %s%s" % (i + 1, seg[:110], "..." if len(seg) > 110 else ""))
    hits = [j for j in range(len(categories)) if pred[i][j] == 1]
    if not hits:
        j = probs[i].argmax()
        print("    no category predicted (closest: %s, %.2f)" % (categories[j], probs[i][j]))
    for j in hits:
        found[categories[j]] += 1
        print("    %-38s %.2f" % (categories[j], probs[i][j]))
        sentences = re.split(r"(?<=[.!?])\s+", seg)
        if len(sentences) > 1:
            scores = model.predict_proba(sentences)[:, j]
            print("        most likely sentence: " + sentences[scores.argmax()][:140])
    print()

print("Categories found in this policy:")
for c in categories:
    if found[c]:
        print("    %-38s in %d segment(s)" % (c, found[c]))
missing = [c for c in categories if found[c] == 0]
print()
print("Categories not found:", ", ".join(missing) if missing else "none")
print("These are guesses from word patterns. A category that is not found may still be present.")
