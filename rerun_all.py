from pathlib import Path
import os
import sys
import time
import shutil
import subprocess
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
LOGS = os.path.join(PROCESSED, "logs")

STEPS = [
    "check_all_policies.py",
    "build_segments_table.py",
    "baseline_opp115.py",
    "inspect_ec.py",
    "baseline_ec.py",
    "bootstrap_ci.py",
    "export_errors.py",
    "test_validator.py",
    "train_final_model.py",
    "test_pipeline.py",
]

OUTPUTS = [
    "policy_summary.csv", "opp115_segments.csv", "baseline_opp115_results.csv", "opp115_predictions.csv",
    "baseline_ec_results.csv", "ec_predictions.csv", "bootstrap_opp115.csv", "bootstrap_ec.csv",
    "errors_opp115_Data_Retention.csv", "errors_ec.csv", "validator_test_results.csv", "final_model_opp115.joblib",
]

# 1. move the old outputs away (nothing is deleted)
stamp = time.strftime("%Y%m%d_%H%M%S")
old_folder = os.path.join(PROCESSED, "old_" + stamp)
moved = 0
for name in OUTPUTS:
    path = os.path.join(PROCESSED, name)
    if os.path.exists(path):
        os.makedirs(old_folder, exist_ok=True)
        shutil.move(path, os.path.join(old_folder, name))
        moved += 1
print("old outputs moved to", old_folder if moved else "(none found)", "- files:", moved)

# 2. run every step in order
os.makedirs(LOGS, exist_ok=True)
env = dict(os.environ)
env["PYTHONIOENCODING"] = "utf-8"
env["PYTHONUTF8"] = "1"

report = []
print()
for step in STEPS:
    start = time.time()
    result = subprocess.run([sys.executable, step], cwd=CODE, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env)
    seconds = time.time() - start
    with open(os.path.join(LOGS, step.replace(".py", ".log")), "w", encoding="utf-8") as f:
        f.write(result.stdout + "\n" + result.stderr)
    status = "ok" if result.returncode == 0 else "FAILED (see logs)"
    print("%-26s %-18s %5.0f s" % (step, status, seconds))
    report.append("%-26s %-18s %5.0f s" % (step, status, seconds))

# 3. compare key numbers with the ones reported in the findings report
checks = []


def check(name, actual, expected, tol):
    ok = actual is not None and abs(actual - expected) <= tol
    checks.append((name, actual, expected, ok))


def read(name):
    path = os.path.join(PROCESSED, name)
    return pd.read_csv(path) if os.path.exists(path) else None


summary = read("policy_summary.csv")
if summary is not None:
    check("OPP-115 policies", len(summary), 115, 0)
    check("OPP-115 segments", int(summary["segments"].sum()), 3792, 0)
    check("OPP-115 annotation rows", int(summary["rows"].sum()), 23194, 0)
    check("policies with 3 annotators", int((summary["annotators"] == 3).sum()), 115, 0)

table = read("opp115_segments.csv")
if table is not None:
    cats = list(table.columns[4:14])
    check("segment table rows", len(table), 3792, 0)
    check("labels (at least 2 annotators)", int(table[cats].sum().sum()), 4458, 0)
    check("segments with no agreed label", int((table["n_labels"] == 0).sum()), 63, 0)
    sizes = table["fold"].value_counts().sort_index().tolist()
    check("segments in fold 0", sizes[0] if len(sizes) == 5 else None, 876, 0)
    check("segments in fold 4", sizes[4] if len(sizes) == 5 else None, 695, 0)

res = read("baseline_opp115_results.csv")
if res is not None:
    check("OPP-115 LogReg macro F1", res[res["model"] == "LogReg"]["f1"].mean(), 0.765, 0.002)
    check("OPP-115 LinearSVM macro F1", res[res["model"] == "LinearSVM"]["f1"].mean(), 0.756, 0.002)

ec = read("baseline_ec_results.csv")
if ec is not None:
    one = ec[ec["protocol"].str.startswith("1.")]
    for model, expected in [("LogReg", 0.949), ("LinearSVM", 0.954), ("length only", 0.844)]:
        check("EC accuracy, setup 1, " + model, one[one["model"] == model]["accuracy"].iloc[0], expected, 0.002)

boot = read("bootstrap_opp115.csv")
if boot is not None:
    row = boot[(boot["model"] == "LogReg") & (boot["metric"] == "macro F1")]
    check("bootstrap macro F1, LogReg", row["estimate"].iloc[0] if len(row) else None, 0.765, 0.002)
    row = boot[(boot["model"].str.contains(" minus ")) & (boot["metric"] == "Data Retention")]
    check("LR minus SVM, Data Retention", row["estimate"].iloc[0] if len(row) else None, 0.131, 0.005)

val = read("validator_test_results.csv")
if val is not None:
    own = val[val["test"].str.contains("its own segment")]
    other = val[val["test"].str.contains("different segment")]
    check("validator accepts real quotes (%)", own["accepted_percent"].iloc[0] if len(own) else None, 100.0, 0.0)
    check("validator accepts wrong-segment quotes (%)", other["accepted_percent"].iloc[0] if len(other) else None, 0.1, 0.5)

check("final model saved", 1 if os.path.exists(os.path.join(PROCESSED, "final_model_opp115.joblib")) else 0, 1, 0)
failed_steps = [r for r in report if "FAILED" in r]
check("all steps ran without error", 0 if failed_steps else 1, 1, 0)

print()
print("%-46s %10s %10s  %s" % ("check", "found", "expected", ""))
lines = []
for name, actual, expected, ok in checks:
    shown = "missing" if actual is None else ("%.3f" % actual if isinstance(actual, float) else str(actual))
    line = "%-46s %10s %10s  %s" % (name, shown, expected, "PASS" if ok else "FAIL")
    print(line)
    lines.append(line)
passed = sum(1 for c in checks if c[3])
print()
print("%d of %d checks passed" % (passed, len(checks)))

with open(os.path.join(PROCESSED, "reproduction_check.txt"), "w", encoding="utf-8") as f:
    f.write("Reproduction check, run on " + time.strftime("%d-%m-%Y %H:%M") + "\n\n")
    f.write("Steps\n" + "\n".join(report) + "\n\nChecks\n" + "\n".join(lines) + "\n\n%d of %d checks passed\n" % (passed, len(checks)))
print("saved", os.path.join(PROCESSED, "reproduction_check.txt"))
