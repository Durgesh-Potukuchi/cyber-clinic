import pandas as pd
from collections import Counter
from ec_loader import load_ec, PATH

with open(PATH, encoding="utf-8") as f:
    n_lines = sum(1 for line in f)
print("lines in file (with header):", n_lines)

df = load_ec()
print("records read:", len(df))
print("columns:", list(df.columns))

print()
counts = df["label"].value_counts()
print("label counts:", {int(k): int(v) for k, v in counts.items()})
print()
print("pattern categories:")
for name, n in df["Pattern Category"].value_counts().items():
    print(" ", name, n)

mismatch = ((df["label"] == 0) != (df["Pattern Category"] == "Not Dark Pattern")).sum()
print("rows where label and category disagree:", mismatch)

print()
print("unique page_ids:", df["page_id"].nunique())
print("rows per page_id: min", df["page_id"].value_counts().min(),
      "median", df["page_id"].value_counts().median(),
      "max", df["page_id"].value_counts().max())
both = df.groupby("page_id")["label"].nunique()
print("page_ids with both dark and non-dark rows:", (both == 2).sum())

print()
dup = df[df.duplicated("text", keep=False)]
print("rows whose text appears more than once:", len(dup))
conflict = df.groupby("text")["label"].nunique()
print("texts with both labels:", (conflict > 1).sum())
pages = df.groupby("text")["page_id"].nunique()
print("texts shared by different page_ids:", (pages > 1).sum())

print()
df["template"] = df["text"].str.lower().str.replace(r"\d+", "0", regex=True)
print("unique texts:", df["text"].nunique(), " unique templates (numbers replaced):", df["template"].nunique())
sizes = df.groupby("template")["label"].agg(["size", "nunique"])
print("rows that share a template with another row:", int(sizes[sizes["size"] > 1]["size"].sum()))
print("templates with both labels:", int((sizes["nunique"] > 1).sum()))
for label in (0, 1):
    part = df[df["label"] == label]
    shared = part["template"].map(sizes["size"]) > 1
    print("  label", label, ": share of rows in a repeated template: %.1f%%" % (100 * shared.mean()))
print("largest templates:")
for name, n in df["template"].value_counts().head(8).items():
    print("  ", n, "|", name[:70])

print()
df["words"] = df["text"].str.split().str.len()
df["chars"] = df["text"].str.len()
print("text length by class (0 = not dark pattern, 1 = dark pattern):")
print(df.groupby("label")[["words", "chars"]].describe().T.round(1).to_string())

print()
for label in (0, 1):
    words = Counter()
    for t in df[df["label"] == label]["text"]:
        words.update(t.lower().split())
    print("most common words, label", label, ":", [w for w, n in words.most_common(15)])

print()
for label in (0, 1):
    print("examples, label", label)
    for t in df[df["label"] == label]["text"].head(5):
        print("   ", t[:100])
