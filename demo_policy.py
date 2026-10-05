import os
import re
import sys
import joblib

PROCESSED = r"D:\Cyber Clinic\Data\processed"
MODEL_PATH = os.path.join(PROCESSED, "final_model_opp115.joblib")
MIN_LEN = 40
MAX_LEN = 1200

SAMPLE = """Privacy Policy

We collect your name, email address and phone number when you register. We also collect information about how you use our site through cookies.

We share your information with advertising partners and analytics providers.

You can opt out of marketing emails by clicking unsubscribe. You may request access to or deletion of your data by contacting privacy@example.com.

We keep your information for as long as your account is active.

We use encryption to protect your data.

We may change this policy from time to time and will post updates on this page."""


def clean(text):
    return " ".join(text.split())


def split_policy(text):
    paragraphs = [clean(p) for p in re.split(r"\n\s*\n", text) if p.strip()]

    # short pieces such as headings are joined to the next paragraph
    segments = []
    carry = ""
    for p in paragraphs:
        if len(p) < MIN_LEN:
            carry = (carry + " " + p).strip()
            continue
        segments.append((carry + " " + p).strip())
        carry = ""
    if carry:
        if segments:
            segments[-1] += " " + carry
        else:
            segments.append(carry)

    # very long paragraphs are cut at sentence ends
    result = []
    for seg in segments:
        if len(seg) <= MAX_LEN:
            result.append(seg)
            continue
        piece = ""
        for s in re.split(r"(?<=[.!?])\s+", seg):
            if piece and len(piece) + len(s) > MAX_LEN:
                result.append(piece)
                piece = s
            else:
                piece = (piece + " " + s).strip()
        if piece:
            result.append(piece)
    return result


saved = joblib.load(MODEL_PATH)
model = saved["model"]
categories = saved["categories"]

if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
else:
    text = SAMPLE
    print("(no file given, using the built-in sample policy)")

segments = split_policy(text)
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
