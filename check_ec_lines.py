from pathlib import Path
import re
from collections import Counter

PATH = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "ec-darkpattern" / "dataset" / "dataset.tsv")
pattern = re.compile(r"^([^\t]+)\t(.*)\t([01])\t([^\t]*)$")

with open(PATH, encoding="utf-8", newline="") as f:
    content = f.read()

lines = content.split("\n")
print("lines (split on newline only):", len(lines))
print("carriage returns in file:", content.count("\r"))
print("header:", repr(lines[0]))

bad = []
good = 0
for i, line in enumerate(lines[1:], start=2):
    line = line.rstrip("\r")
    if line == "":
        bad.append((i, "(empty line)"))
    elif pattern.match(line):
        good += 1
    else:
        bad.append((i, line))

print("lines that look like a full record:", good)
print("lines that do not:", len(bad))
for i, line in bad[:15]:
    print(i, repr(line[:150]))

tabs = Counter(line.count("\t") for line in lines[1:] if line.strip() != "")
print("tabs per line:", dict(sorted(tabs.items())))
