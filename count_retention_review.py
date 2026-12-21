from pathlib import Path
import os
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
NAMES = {
    "A": "a retention clause inside a segment about another practice",
    "B": "an ambiguous or doubtful label (no clear retention statement)",
    "C": "a clear retention statement that the model missed",
    "D": "other (explain in the note column)",
}

df = pd.read_csv(os.path.join(PROCESSED, "retention_review.csv"), encoding="utf-8-sig",
                 dtype={"group": str, "note": str, "suggested_group": str})
df["group"] = df["group"].fillna("").astype(str).str.strip().str.upper()

done = df[df["group"] != ""]
print("segments:", len(df), " reviewed:", len(done), " still to do:", len(df) - len(done))
bad = done[~done["group"].isin(NAMES)]
if len(bad):
    print("rows with a group that is not A, B, C or D:", list(bad["review_id"]))

lines = []
print()
for g, name in NAMES.items():
    n = int((done["group"] == g).sum())
    pct = 100 * n / len(done) if len(done) else 0
    line = "%s  %-62s %3d  (%.0f%%)" % (g, name, n, pct)
    print(line)
    lines.append(line)

if len(done):
    same = (done["group"] == done["suggested_group"]).mean() * 100
    print()
    print("your group equals the suggested group in %.0f%% of rows" % same)
    print()
    print("average length by group (characters):")
    print(done.groupby("group")["length"].mean().round(0).to_string())

path = os.path.join(PROCESSED, "retention_review_summary.txt")
with open(path, "w", encoding="utf-8") as f:
    f.write("Data Retention misses (Logistic Regression), reviewed by hand\n")
    f.write("segments: %d, reviewed: %d\n\n" % (len(df), len(done)))
    f.write("\n".join(lines) + "\n")
print()
print("saved", path)
