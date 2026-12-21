from pathlib import Path
import os
import csv

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "mathur-dark-patterns" / "data" / "final-dark-patterns")
for name in ["dark-patterns.csv", "dark-patterns-ranked.csv"]:
    path = os.path.join(ROOT, name)
    if not os.path.exists(path):
        print(name, "-- NOT FOUND at", path)
        continue
    print("\n" + "=" * 70)
    print(name, "(%d bytes)" % os.path.getsize(path))
    with open(path, encoding="utf-8", errors="replace") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            delim = csv.Sniffer().sniff(sample).delimiter
        except Exception:
            delim = ","
        reader = csv.reader(f, delimiter=delim)
        rows = list(reader)
    print("delimiter:", repr(delim), "| total rows (incl header):", len(rows))
    print("header:", rows[0])
    for r in rows[1:6]:
        print("row:", r)

    # if there's an obvious category/type/label-looking column, show its value counts
    if len(rows) > 1:
        header = rows[0]
        for col_name in header:
            lower = col_name.lower()
            if any(k in lower for k in ["categ", "type", "pattern", "label", "deceptive"]):
                idx = header.index(col_name)
                from collections import Counter
                counts = Counter(r[idx] for r in rows[1:] if len(r) > idx)
                print("\nvalue counts for column '%s':" % col_name)
                for val, n in counts.most_common(20):
                    print("   %-45s %5d" % (val[:45], n))
