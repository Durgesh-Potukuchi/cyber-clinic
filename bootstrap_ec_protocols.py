from pathlib import Path
import os
import glob
import numpy as np
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
TRANS_DIR = os.path.join(PROCESSED, "transformer_ec_protocols")
N_BOOT = 1000
SEED = 42

PROTOCOLS = ["1. stratified 5-fold, all rows",
             "2. 5-fold grouped by page_id",
             "3. 5-fold grouped by text template (numbers replaced)",
             "4. stratified 5-fold, exact duplicate texts removed"]


def f1_from(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def interval(values):
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


def compare(name, diff):
    lo, hi = interval(diff)
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    verdict = "different" if (lo > 0 or hi < 0) else "not distinguishable"
    print("  %-34s %+.3f  [%+.3f, %+.3f]  p~%.3f  %s" % (name, diff.mean(), lo, hi, p, verdict))
    return [name, diff.mean(), lo, hi, p]


def counts_by_page(pages, label, pred, index_of, n):
    out = np.zeros((n, 4))
    for i in range(len(label)):
        j = index_of[pages[i]]
        t, q = label[i], pred[i]
        out[j, 0] += (t == 1) and (q == 1)
        out[j, 1] += (t == 0) and (q == 1)
        out[j, 2] += (t == 1) and (q == 0)
        out[j, 3] += (t == 0) and (q == 0)
    return out


ec_path = os.path.join(PROCESSED, "ec_predictions.csv")
if not os.path.exists(ec_path) or not os.path.isdir(TRANS_DIR):
    print("need ec_predictions.csv and the transformer_ec_protocols folder")
    raise SystemExit

ec = pd.read_csv(ec_path)
rows = []

for pi, protocol in enumerate(PROTOCOLS):
    tag = "p" + str(pi + 1)
    data = ec[ec["protocol"] == protocol]
    if len(data) == 0:
        print("protocol not found in ec_predictions.csv:", protocol)
        continue

    clusters = sorted(data["page_id"].unique())
    n = len(clusters)
    index_of = {c: i for i, c in enumerate(clusters)}

    systems = {}
    for m in data["model"].unique():
        d = data[data["model"] == m]
        systems[m] = [counts_by_page(d["page_id"].values, d["label"].values,
                                     d["pred"].values, index_of, n)]

    for short, nice in [("roberta", "RoBERTa"), ("privbert", "PrivBERT")]:
        files = sorted(glob.glob(os.path.join(TRANS_DIR, "predictions_" + tag + "_" + short + "_seed*.csv")))
        if not files:
            continue
        per_seed = []
        for f in files:
            d = pd.read_csv(f)
            per_seed.append(counts_by_page(d["page_id"].values, d["label"].values,
                                           d["predicted"].values, index_of, n))
        systems[nice] = per_seed

    def score(m, idx):
        acc_runs, f1_runs = [], []
        for counts in systems[m]:
            tp, fp, fn, tn = counts[idx].sum(axis=0)
            acc_runs.append((tp + tn) / max(tp + fp + fn + tn, 1))
            f1_runs.append(f1_from(tp, fp, fn))
        return float(np.mean(acc_runs)), float(np.mean(f1_runs))

    names = list(systems.keys())
    rng = np.random.default_rng(SEED)
    boot = {m: {"acc": [], "f1": []} for m in names}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for m in names:
            a, f = score(m, idx)
            boot[m]["acc"].append(a)
            boot[m]["f1"].append(f)
    for m in names:
        for k in boot[m]:
            boot[m][k] = np.array(boot[m][k])

    print()
    print("=" * 78)
    print(protocol)
    print("%d pages resampled, %d bootstrap samples, transformers averaged over %d seeds"
          % (n, N_BOOT, len(systems.get("PrivBERT", [1]))))
    print("%-14s %-24s %-24s" % ("model", "accuracy [95% CI]", "F1 [95% CI]"))
    for m in names:
        a, f = score(m, np.arange(n))
        a1, a2 = interval(boot[m]["acc"])
        f1, f2 = interval(boot[m]["f1"])
        print("%-14s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (m, a, a1, a2, f, f1, f2))
        rows.append([protocol, m, "accuracy", a, a1, a2])
        rows.append([protocol, m, "F1", f, f1, f2])

    if "PrivBERT" in names:
        print("paired differences in accuracy, PrivBERT minus each other model:")
        for other in names:
            if other == "PrivBERT":
                continue
            r = compare("PrivBERT minus " + other, boot["PrivBERT"]["acc"] - boot[other]["acc"])
            rows.append([protocol, r[0], "accuracy difference", r[1], r[2], r[3]])

out_path = os.path.join(PROCESSED, "bootstrap_ec_protocols.csv")
pd.DataFrame(rows, columns=["protocol", "model", "metric", "estimate", "ci_low", "ci_high"]).to_csv(out_path, index=False)
print()
print("saved", out_path)
