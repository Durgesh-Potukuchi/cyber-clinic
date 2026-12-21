from pathlib import Path
import os
import sys
import csv

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "mathur-dark-patterns")
print("Looking in:", ROOT)
if not os.path.isdir(ROOT):
    print("FOLDER NOT FOUND. Open /Users/durgeshpotukuchi/college/cyber clinic/Data/raw and tell me the exact folder name for the Mathur dataset.")
    sys.exit()

print("\n--- top-level contents ---")
for name in sorted(os.listdir(ROOT)):
    full = os.path.join(ROOT, name)
    if os.path.isdir(full):
        n = len(os.listdir(full))
        print("  [folder] %-40s (%d items)" % (name, n))
    else:
        print("  [file]   %-40s %d bytes" % (name, os.path.getsize(full)))


def peek_csv(path, n=3):
    print("\n--- peeking at", path, "---")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            sniffer = csv.Sniffer()
            sample = f.read(4096)
            f.seek(0)
            try:
                dialect = sniffer.sniff(sample)
                delim = dialect.delimiter
            except Exception:
                delim = ","
            reader = csv.reader(f, delimiter=delim)
            rows = list(reader)
        print("delimiter guessed as:", repr(delim))
        print("total rows (incl header):", len(rows))
        print("header:", rows[0] if rows else "(empty)")
        for r in rows[1:1 + n]:
            print("row:", r)
    except Exception as e:
        print("could not read as CSV/TSV:", e)


# look for any csv/tsv/json files anywhere under ROOT, up to 2 levels deep
found = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 2:
        dirnames[:] = []
        continue
    for fn in filenames:
        if fn.lower().endswith((".csv", ".tsv", ".json", ".jsonl", ".xlsx")):
            found.append(os.path.join(dirpath, fn))

print("\n--- data files found (csv/tsv/json/xlsx), up to 10 shown ---")
for p in found[:10]:
    print(" ", p)

for p in found[:3]:
    if p.lower().endswith((".csv", ".tsv")):
        peek_csv(p)
    elif p.lower().endswith((".json", ".jsonl")):
        print("\n--- peeking at", p, "---")
        with open(p, encoding="utf-8", errors="replace") as f:
            print(f.read(1500))

