from pathlib import Path
import os

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "mathur-dark-patterns")
print("=== README.md (full) ===")
with open(os.path.join(ROOT, "README.md"), encoding="utf-8", errors="replace") as f:
    print(f.read())

print("\n\n=== every CSV/JSON/TSV file anywhere in the repo, with size ===")
hits = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    if ".git" in dirpath:
        continue
    for fn in filenames:
        if fn.lower().endswith((".csv", ".tsv", ".json", ".jsonl")):
            full = os.path.join(dirpath, fn)
            hits.append((full, os.path.getsize(full)))

hits.sort(key=lambda x: -x[1])
for full, size in hits:
    print("%10d bytes  %s" % (size, full))

print("\nTotal data files found:", len(hits))
print("\nLook especially for anything with 'dark_pattern', 'label', 'annotat' or 'classifier' in the name above.")
