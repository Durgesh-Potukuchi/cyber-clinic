from pathlib import Path
import os
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
CATEGORY = "Data Retention"
MODEL = "LogReg"
N_SHOW = 20

# ------------------------------------------------------------------ OPP-115
seg = pd.read_csv(os.path.join(PROCESSED, "opp115_segments.csv"))
pred = pd.read_csv(os.path.join(PROCESSED, "opp115_predictions.csv"))
pred = pred[pred["model"] == MODEL]
others = [c[5:] for c in pred.columns if c.startswith("true_") and c[5:] != CATEGORY]

d = pred.merge(seg[["policy", "segment_id", "clean_text"]], on=["policy", "segment_id"])
missed = d[(d["true_" + CATEGORY] == 1) & (d["pred_" + CATEGORY] == 0)]
false_alarm = d[(d["true_" + CATEGORY] == 0) & (d["pred_" + CATEGORY] == 1)]

print("OPP-115, category:", CATEGORY, " model:", MODEL)
print("labelled segments:", int((d["true_" + CATEGORY] == 1).sum()))
print("missed:", len(missed), " false alarms:", len(false_alarm))

print()
print("other categories that the missed segments really carry:")
carried = {c: int(missed["true_" + c].sum()) for c in others}
for c, n in sorted(carried.items(), key=lambda x: -x[1]):
    if n:
        print("  ", c, n)
print("what the model predicted for the missed segments instead:")
predicted = {c: int(missed["pred_" + c].sum()) for c in others}
for c, n in sorted(predicted.items(), key=lambda x: -x[1]):
    if n:
        print("  ", c, n)
print("missed segments with no prediction at all:", int((missed[["pred_" + c for c in others]].sum(axis=1) == 0).sum()))

print()
print("first %d missed segments:" % N_SHOW)
for _, row in missed.head(N_SHOW).iterrows():
    print("  [%s #%d] %s" % (row["policy"], row["segment_id"], row["clean_text"][:220]))

name = CATEGORY.replace(" ", "_").replace("/", "_")
out = pd.concat([missed.assign(error="missed"), false_alarm.assign(error="false alarm")])
out = out[["error", "policy", "segment_id", "fold", "clean_text"]]
out_path = os.path.join(PROCESSED, "errors_opp115_" + name + ".csv")
out.to_csv(out_path, index=False)
print()
print("saved", out_path)

# ------------------------------------------------------------------ EC
PROTOCOL = "1. stratified 5-fold, all rows"
ec = pd.read_csv(os.path.join(PROCESSED, "ec_predictions.csv"))
ec = ec[(ec["protocol"] == PROTOCOL) & (ec["model"] == MODEL)]
missed = ec[(ec["label"] == 1) & (ec["pred"] == 0)]
false_alarm = ec[(ec["label"] == 0) & (ec["pred"] == 1)]

print()
print("EC,", PROTOCOL, " model:", MODEL)
print("dark patterns missed:", len(missed), "of", int((ec["label"] == 1).sum()),
      " false alarms:", len(false_alarm), "of", int((ec["label"] == 0).sum()))
print()
print("miss rate by pattern category:")
for cat, n in ec[ec["label"] == 1]["Pattern Category"].value_counts().items():
    k = int((missed["Pattern Category"] == cat).sum())
    print("  %-15s %3d of %3d missed (%.0f%%)" % (cat, k, n, 100 * k / n))

print()
print("first %d missed dark patterns:" % N_SHOW)
for _, row in missed.head(N_SHOW).iterrows():
    print("  [%s] %s" % (row["Pattern Category"], row["text"][:150]))
print()
print("first %d false alarms:" % N_SHOW)
for _, row in false_alarm.head(N_SHOW).iterrows():
    print("  ", row["text"][:150])

out = pd.concat([missed.assign(error="missed"), false_alarm.assign(error="false alarm")])
out = out[["error", "page_id", "Pattern Category", "text", "score"]]
out_path = os.path.join(PROCESSED, "errors_ec.csv")
out.to_csv(out_path, index=False)
print()
print("saved", out_path)
