import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from pathlib import Path
import os
import glob
import yaml
import joblib
import numpy as np
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent.parent / "Data" / "processed")
MODEL_PATH = os.path.join(PROCESSED, "final_model_opp115.joblib")
APP350_ROOT = str(Path(__file__).resolve().parent.parent.parent / "Data" / "raw" / "app350" / "APP-350_v1.1")
N_BOOT = 1000
SEED = 11
THRESHOLD = 0.5

# ------------------------------------------------------------------
# Only two of OPP-115's ten categories have a clear counterpart in APP-350.
# APP-350's scheme (from the MAPS project, Story/Zimmeck et al. 2019) describes
# WHAT KIND OF DATA is collected (e.g. Contact_E_Mail_Address, Location_GPS,
# Identifier_Device_ID), not the broader themes OPP-115 covers (retention,
# security, policy change, user choice, access/edit/deletion, do-not-track,
# international audiences, "other"). Every APP-350 practice name does, however,
# end in either "_1stParty" or "_3rdParty" (two exceptions: "SSO" and
# "Facebook_SSO", treated as first-party authentication features below).
# This gives a simple, auditable mapping rule rather than a large hand-built
# lookup table:
#     *_1stParty  ->  OPP-115 "First Party Collection/Use"
#     *_3rdParty  ->  OPP-115 "Third Party Sharing/Collection"
#     SSO / Facebook_SSO -> "First Party Collection/Use" (judgment call)
# The other eight OPP-115 categories are not evaluated against APP-350 and are
# explicitly out of scope for this test.
# ------------------------------------------------------------------

FIRST_PARTY = "First Party Collection/Use"
THIRD_PARTY = "Third Party Sharing/Collection"


def map_practice(practice):
    if practice in ("SSO", "Facebook_SSO"):
        return FIRST_PARTY
    if practice.endswith("_1stParty"):
        return FIRST_PARTY
    if practice.endswith("_3rdParty"):
        return THIRD_PARTY
    return None  # no OPP-115 counterpart; excluded from this test


print("=" * 70)
print("STEP 1: load the OPP-115 model already trained on all labelled data")
print("(the same model used by demo_policy.py -- not retrained here)")
print("=" * 70)
saved = joblib.load(MODEL_PATH)
model = saved["model"]
categories = saved["categories"]
fp_idx = categories.index(FIRST_PARTY)
tp_idx = categories.index(THIRD_PARTY)
print("model loaded. Using category indices: First Party=%d, Third Party=%d" % (fp_idx, tp_idx))

print()
print("=" * 70)
print("STEP 2: read every APP-350 policy and build segment-level gold labels")
print("=" * 70)

rows = []
policy_types_seen = {}
files = sorted(glob.glob(os.path.join(APP350_ROOT, "annotations", "*.yml")))
print("policy files found:", len(files))

for path in files:
    with open(path, encoding="utf-8", errors="replace") as f:
        doc = yaml.safe_load(f)
    if not doc:
        continue
    ptype = doc.get("policy_type", "UNKNOWN")
    synthetic = bool(doc.get("contains_synthetic", False))
    policy_types_seen[ptype] = policy_types_seen.get(ptype, 0) + 1
    for seg in doc.get("segments", []) or []:
        text = (seg.get("segment_text") or "").strip()
        if len(text) < 20:
            continue
        gold_fp = 0
        gold_tp = 0
        for ann in seg.get("annotations", []) or []:
            if ann.get("modality") != "PERFORMED":
                continue
            mapped = map_practice(ann.get("practice", ""))
            if mapped == FIRST_PARTY:
                gold_fp = 1
            elif mapped == THIRD_PARTY:
                gold_tp = 1
        rows.append({
            "policy_id": doc.get("policy_id"), "policy_type": ptype, "contains_synthetic": synthetic,
            "segment_text": text, "gold_first_party": gold_fp, "gold_third_party": gold_tp,
        })

df = pd.DataFrame(rows)
print("segments extracted (length >= 20 chars):", len(df))
print("\npolicy_type distribution (by policy, not segment):")
for k, v in policy_types_seen.items():
    print("   %-12s %d policies" % (k, v))
print("\ncontains_synthetic distribution (by segment):")
print(df["contains_synthetic"].value_counts().to_string())
print("\ngold label counts:")
print("   First Party Collection/Use present: %d of %d segments" % (df["gold_first_party"].sum(), len(df)))
print("   Third Party Sharing/Collection present: %d of %d segments" % (df["gold_third_party"].sum(), len(df)))

print()
print("=" * 70)
print("STEP 3: apply the OPP-115 model's First Party and Third Party classifiers")
print("=" * 70)
probs = model.predict_proba(df["segment_text"].values)
df["pred_first_party"] = (probs[:, fp_idx] >= THRESHOLD).astype(int)
df["pred_third_party"] = (probs[:, tp_idx] >= THRESHOLD).astype(int)

rng = np.random.default_rng(SEED)


def prf1(gold, pred):
    tp = int(((gold == 1) & (pred == 1)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, tp, fp, fn


def report(data, label):
    n_policies = data["policy_id"].nunique()
    print("\n--- %s (segments=%d, policies=%d) ---" % (label, len(data), n_policies))
    for cat, gcol, pcol in [(FIRST_PARTY, "gold_first_party", "pred_first_party"),
                            (THIRD_PARTY, "gold_third_party", "pred_third_party")]:
        gold = data[gcol].to_numpy()
        pred = data[pcol].to_numpy()
        p, r, f1, tp, fp, fn = prf1(gold, pred)
        # bootstrap over policies, not segments, to avoid leakage
        policy_ids = data["policy_id"].unique()
        boots = []
        for _ in range(N_BOOT):
            sample_ids = rng.choice(policy_ids, size=len(policy_ids), replace=True)
            sub = pd.concat([data[data["policy_id"] == pid] for pid in sample_ids], ignore_index=True)
            _, _, bf1, *_ = prf1(sub[gcol].to_numpy(), sub[pcol].to_numpy())
            boots.append(bf1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print("  %-32s precision=%.3f recall=%.3f F1=%.3f  95%% CI [%.3f, %.3f]  (tp=%d fp=%d fn=%d)" %
              (cat, p, r, f1, lo, hi, tp, fp, fn))


report(df, "ALL segments, all policy types, synthetic included")

clean = df[(df["policy_type"] == "TEST") & (~df["contains_synthetic"])]
if len(clean) > 0:
    report(clean, "TEST-split only, non-synthetic (cleanest generalisation test)")
else:
    print("\n(no segments matched policy_type == 'TEST' and contains_synthetic == False --")
    print(" check the policy_types_seen distribution above and adjust the filter if needed)")

out_path = os.path.join(PROCESSED, "app350_transfer_results.csv")
df.to_csv(out_path, index=False, encoding="utf-8")
print("\nsaved per-segment results to", out_path)

