from pathlib import Path
import os
import sys

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "app350" / "APP-350_v1.1")
print("Looking in:", ROOT)
if not os.path.isdir(ROOT):
    print("FOLDER NOT FOUND. Open /Users/durgeshpotukuchi/college/cyber clinic/Data/raw/app350 and tell me the exact folder name and structure.")
    sys.exit()

print("\n--- top-level contents ---")
for name in sorted(os.listdir(ROOT)):
    full = os.path.join(ROOT, name)
    if os.path.isdir(full):
        items = os.listdir(full)
        print("  [folder] %-40s (%d items)" % (name, len(items)))
        for sub in sorted(items)[:5]:
            print("      -", sub)
        if len(items) > 5:
            print("      ... and %d more" % (len(items) - 5))
    else:
        print("  [file]   %-40s %d bytes" % (name, os.path.getsize(full)))

# look one level deeper for csv/json/xml/html samples
print("\n--- sample files found one level down ---")
count = 0
for dirpath, dirnames, filenames in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 2:
        dirnames[:] = []
        continue
    for fn in filenames[:3]:
        print(" ", os.path.join(dirpath, fn))
        count += 1
        if count >= 15:
            break
    if count >= 15:
        break

# try to peek at the first csv/json/xml file we see
import glob
candidates = []
for ext in ("*.csv", "*.json", "*.xml", "*.html", "*.txt"):
    candidates += glob.glob(os.path.join(ROOT, "**", ext), recursive=True)[:2]

print("\n--- peeking at up to 3 sample files ---")
for p in candidates[:3]:
    print("\nFile:", p, "(%d bytes)" % os.path.getsize(p))
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            print(f.read(1200))
    except Exception as e:
        print("could not read:", e)


