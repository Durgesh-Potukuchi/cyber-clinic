from pathlib import Path
import os
import numpy as np
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
N_BOOT = 1000
SEED = 42


def f1_from(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def interval(values):
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


def compare(name, diff):
    # diff holds one value per bootstrap sample (model A minus model B)
    lo, hi = interval(diff)
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    verdict = "different" if (lo > 0 or hi < 0) else "not distinguishable"
    print("  %-38s %+.3f  [%+.3f, %+.3f]  p~%.3f  %s" % (name, diff.mean(), lo, hi, p, verdict))
    return [name, diff.mean(), lo, hi, p]


rows = []

# ------------------------------------------------------------------ OPP-115
path = os.path.join(PROCESSED, "opp115_predictions.csv")
if os.path.exists(path):
    pred = pd.read_csv(path)
    cats = [c[5:] for c in pred.columns if c.startswith("true_")]
    models = list(pred["model"].unique())
    policies = sorted(pred["policy"].unique())
    n = len(policies)

    # counts per policy, so a bootstrap sample only has to add them up
    counts = {}
    for m in models:
        d = pred[pred["model"] == m]
        tp = np.zeros((n, len(cats)))
        fp = np.zeros((n, len(cats)))
        fn = np.zeros((n, len(cats)))
        for i, p in enumerate(policies):
            part = d[d["policy"] == p]
            t = part[["true_" + c for c in cats]].values
            q = part[["pred_" + c for c in cats]].values
            tp[i] = ((t == 1) & (q == 1)).sum(axis=0)
            fp[i] = ((t == 0) & (q == 1)).sum(axis=0)
            fn[i] = ((t == 1) & (q == 0)).sum(axis=0)
        counts[m] = (tp, fp, fn)

    def score(m, idx):
        tp, fp, fn = [a[idx].sum(axis=0) for a in counts[m]]
        per_cat = f1_from(tp, fp, fn)
        micro = f1_from(tp.sum(), fp.sum(), fn.sum())
        return per_cat, per_cat.mean(), micro

    rng = np.random.default_rng(SEED)
    boot = {m: {"cat": [], "macro": [], "micro": []} for m in models}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)  # same policies for every model, so comparisons are paired
        for m in models:
            per_cat, macro, micro = score(m, idx)
            boot[m]["cat"].append(per_cat)
            boot[m]["macro"].append(macro)
            boot[m]["micro"].append(micro)
    for m in models:
        for k in boot[m]:
            boot[m][k] = np.array(boot[m][k])

    print("OPP-115: %d policies, 95%% intervals from %d bootstrap samples of policies" % (n, N_BOOT))
    print()
    print("%-12s %-22s %-22s" % ("model", "micro F1 [95% CI]", "macro F1 [95% CI]"))
    for m in models:
        per_cat, macro, micro = score(m, np.arange(n))
        a, b = interval(boot[m]["micro"])
        c, d = interval(boot[m]["macro"])
        print("%-12s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (m, micro, a, b, macro, c, d))
        rows.append([m, "micro F1", micro, a, b])
        rows.append([m, "macro F1", macro, c, d])

    print()
    print("F1 per category [95% CI]")
    print("%-38s %-24s %-24s" % ("category", models[0], models[1]))
    for j, c in enumerate(cats):
        cells = []
        for m in models:
            est = score(m, np.arange(n))[0][j]
            lo, hi = interval(boot[m]["cat"][:, j])
            cells.append("%.3f [%.3f, %.3f]" % (est, lo, hi))
            rows.append([m, "F1 " + c, est, lo, hi])
        print("%-38s %-24s %-24s" % (c, cells[0], cells[1]))

    print()
    print("Paired difference, %s minus %s (positive means %s is better)" % (models[0], models[1], models[0]))
    a, b = models[0], models[1]
    out = [compare("macro F1", boot[a]["macro"] - boot[b]["macro"]),
           compare("micro F1", boot[a]["micro"] - boot[b]["micro"])]
    for j, c in enumerate(cats):
        out.append(compare(c, boot[a]["cat"][:, j] - boot[b]["cat"][:, j]))
    for r in out:
        rows.append(["%s minus %s" % (a, b), r[0], r[1], r[2], r[3]])
else:
    print("opp115_predictions.csv not found. Run baseline_opp115.py first.")

out_path = os.path.join(PROCESSED, "bootstrap_opp115.csv")
pd.DataFrame(rows, columns=["model", "metric", "estimate", "ci_low", "ci_high"]).to_csv(out_path, index=False)
print()
print("saved", out_path)

# ------------------------------------------------------------------ EC
rows = []
path = os.path.join(PROCESSED, "ec_predictions.csv")
if os.path.exists(path):
    ec = pd.read_csv(path)
    for proto in ec["protocol"].unique():
        data = ec[ec["protocol"] == proto]
        models = list(data["model"].unique())
        clusters = sorted(data["page_id"].unique())
        n = len(clusters)

        counts = {}
        for m in models:
            d = data[data["model"] == m].copy()
            d["tp"] = ((d["label"] == 1) & (d["pred"] == 1)).astype(int)
            d["fp"] = ((d["label"] == 0) & (d["pred"] == 1)).astype(int)
            d["fn"] = ((d["label"] == 1) & (d["pred"] == 0)).astype(int)
            d["tn"] = ((d["label"] == 0) & (d["pred"] == 0)).astype(int)
            g = d.groupby("page_id")[["tp", "fp", "fn", "tn"]].sum().reindex(clusters).values
            counts[m] = g

        def score(m, idx):
            tp, fp, fn, tn = counts[m][idx].sum(axis=0)
            return (tp + tn) / (tp + fp + fn + tn), f1_from(tp, fp, fn)

        rng = np.random.default_rng(SEED)
        boot = {m: {"acc": [], "f1": []} for m in models}
        for b in range(N_BOOT):
            idx = rng.integers(0, n, n)  # resample pages, so rows from one page stay together
            for m in models:
                a, f = score(m, idx)
                boot[m]["acc"].append(a)
                boot[m]["f1"].append(f)
        for m in models:
            for k in boot[m]:
                boot[m][k] = np.array(boot[m][k])

        print()
        print("EC, " + proto)
        print("%-14s %-24s %-24s" % ("model", "accuracy [95% CI]", "F1 [95% CI]"))
        for m in models:
            a, f = score(m, np.arange(n))
            a1, a2 = interval(boot[m]["acc"])
            f1, f2 = interval(boot[m]["f1"])
            print("%-14s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (m, a, a1, a2, f, f1, f2))
            rows.append([proto, m, "accuracy", a, a1, a2])
            rows.append([proto, m, "F1", f, f1, f2])
        print("paired differences in accuracy:")
        for x, y in [("LogReg", "LinearSVM"), ("LogReg", "length only")]:
            if x in models and y in models:
                r = compare("%s minus %s" % (x, y), boot[x]["acc"] - boot[y]["acc"])
                rows.append([proto, r[0], "accuracy difference", r[1], r[2], r[3]])
else:
    print("ec_predictions.csv not found. Run baseline_ec.py first.")

out_path = os.path.join(PROCESSED, "bootstrap_ec.csv")
pd.DataFrame(rows, columns=["protocol", "model", "metric", "estimate", "ci_low", "ci_high"]).to_csv(out_path, index=False)
print()
print("saved", out_path)
