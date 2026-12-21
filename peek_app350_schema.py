from pathlib import Path
import os

ROOT = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "app350" / "APP-350_v1.1")
print("=== features.yml (first 2000 chars) ===")
with open(os.path.join(ROOT, "features.yml"), encoding="utf-8", errors="replace") as f:
    print(f.read(2000))

print("\n\n=== annotations\\policy_1.yml (full file) ===")
with open(os.path.join(ROOT, "annotations", "policy_1.yml"), encoding="utf-8", errors="replace") as f:
    print(f.read())

print("\n\n=== documentation\\README.md (first 2000 chars) ===")
with open(os.path.join(ROOT, "documentation", "README.md"), encoding="utf-8", errors="replace") as f:
    print(f.read(2000))
