from pathlib import Path
import os
import glob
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
    lo, hi = interval(diff)
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    verdict = "different" if (lo > 0 or hi < 0) else "not distinguishable"
    print("  %-38s %+.3f  [%+.3f, %+.3f]  p~%.3f  %s" % (name, diff.mean(), lo, hi, p, verdict))
    return [name, diff.mean(), lo, hi, p]


def pretty(name):
    if name == "roberta-base":
        return "RoBERTa"
    if name.endswith("privbert"):
        return "PrivBERT"
    return name


rows = []

# ------------------------------------------------------------------ OPP-115
base_path = os.path.join(PROCESSED, "opp115_predictions.csv")
trans_dir = os.path.join(PROCESSED, "transformer_full")

if os.path.exists(base_path) and os.path.isdir(trans_dir):
    base = pd.read_csv(base_path)
    cats = [c[5:] for c in base.columns if c.startswith("true_")]
    policies = sorted(base["policy"].unique())
    n = len(policies)
    index_of = {p: i for i, p in enumerate(policies)}

    # one set of counts per system; a transformer system has one set per seed
    systems = {}

    for m in base["model"].unique():
        d = base[base["model"] == m]
        tp = np.zeros((n, len(cats)))
        fp = np.zeros((n, len(cats)))
        fn = np.zeros((n, len(cats)))
        for p, part in d.groupby("policy"):
            i = index_of[p]
            t = part[["true_" + c for c in cats]].values
            q = part[["pred_" + c for c in cats]].values
            tp[i] = ((t == 1) & (q == 1)).sum(axis=0)
            fp[i] = ((t == 0) & (q == 1)).sum(axis=0)
            fn[i] = ((t == 1) & (q == 0)).sum(axis=0)
        systems[m] = [(tp, fp, fn)]

    files = sorted(glob.glob(os.path.join(trans_dir, "predictions_*_seed*.csv")))
    by_model = {}
    for f in files:
        name = os.path.basename(f)[len("predictions_"):].rsplit("_seed", 1)[0]
        by_model.setdefault(name.replace("_", "/"), []).append(f)

    for name, paths in by_model.items():
        per_seed = []
        for f in sorted(paths):
            d = pd.read_csv(f)
            tp = np.zeros((n, len(cats)))
            fp = np.zeros((n, len(cats)))
            fn = np.zeros((n, len(cats)))
            for p, part in d.groupby("policy"):
                if p not in index_of:
                    continue
                i = index_of[p]
                t = part[["true_" + c for c in cats]].values
                q = (part[["prob_" + c for c in cats]].values >= 0.5).astype(int)
                tp[i] = ((t == 1) & (q == 1)).sum(axis=0)
                fp[i] = ((t == 0) & (q == 1)).sum(axis=0)
                fn[i] = ((t == 1) & (q == 0)).sum(axis=0)
            per_seed.append((tp, fp, fn))
        systems[pretty(name)] = per_seed
        print("loaded", pretty(name), "with", len(per_seed), "seeds")

    def score(m, idx):
        cat_runs = []
        micro_runs = []
        for tp, fp, fn in systems[m]:
            a, b, c = tp[idx].sum(axis=0), fp[idx].sum(axis=0), fn[idx].sum(axis=0)
            cat_runs.append(f1_from(a, b, c))
            micro_runs.append(f1_from(a.sum(), b.sum(), c.sum()))
        per_cat = np.mean(cat_runs, axis=0)
        return per_cat, per_cat.mean(), float(np.mean(micro_runs))

    names = list(systems.keys())
    rng = np.random.default_rng(SEED)
    boot = {m: {"cat": [], "macro": [], "micro": []} for m in names}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for m in names:
            per_cat, macro, micro = score(m, idx)
            boot[m]["cat"].append(per_cat)
            boot[m]["macro"].append(macro)
            boot[m]["micro"].append(micro)
    for m in names:
        for k in boot[m]:
            boot[m][k] = np.array(boot[m][k])

    print()
    print("OPP-115: %d policies, 95%% intervals from %d bootstrap samples of policies" % (n, N_BOOT))
    print("transformer figures are the mean over seeds, as in the results table")
    print()
    print("%-14s %-24s %-24s" % ("model", "micro F1 [95% CI]", "macro F1 [95% CI]"))
    for m in names:
        per_cat, macro, micro = score(m, np.arange(n))
        a, b = interval(boot[m]["micro"])
        c, d = interval(boot[m]["macro"])
        print("%-14s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (m, micro, a, b, macro, c, d))
        rows.append([m, "micro F1", micro, a, b])
        rows.append([m, "macro F1", macro, c, d])

    print()
    print("F1 per category [95% CI]")
    header = "%-38s" + " %-24s" * len(names)
    print(header % tuple(["category"] + names))
    for j, c in enumerate(cats):
        cells = []
        for m in names:
            est = score(m, np.arange(n))[0][j]
            lo, hi = interval(boot[m]["cat"][:, j])
            cells.append("%.3f [%.3f, %.3f]" % (est, lo, hi))
            rows.append([m, "F1 " + c, est, lo, hi])
        print(header % tuple([c] + cells))

    best = "PrivBERT" if "PrivBERT" in names else names[-1]
    for other in names:
        if other == best:
            continue
        print()
        print("Paired difference, %s minus %s (positive means %s is better)" % (best, other, best))
        out = [compare("macro F1", boot[best]["macro"] - boot[other]["macro"]),
               compare("micro F1", boot[best]["micro"] - boot[other]["micro"])]
        for j, c in enumerate(cats):
            out.append(compare(c, boot[best]["cat"][:, j] - boot[other]["cat"][:, j]))
        for r in out:
            rows.append(["%s minus %s" % (best, other), r[0], r[1], r[2], r[3]])
else:
    print("need opp115_predictions.csv and the transformer_full folder")

out_path = os.path.join(PROCESSED, "bootstrap_transformer_opp115.csv")
pd.DataFrame(rows, columns=["model", "metric", "estimate", "ci_low", "ci_high"]).to_csv(out_path, index=False)
print()
print("saved", out_path)

# ------------------------------------------------------------------ EC
rows = []
ec_path = os.path.join(PROCESSED, "ec_predictions.csv")
ec_dir = os.path.join(PROCESSED, "transformer_ec")

if os.path.exists(ec_path) and os.path.isdir(ec_dir):
    ec = pd.read_csv(ec_path)
    proto = ec["protocol"].unique()[0]
    data = ec[ec["protocol"] == proto]
    ref = data[data["model"] == data["model"].unique()[0]].reset_index(drop=True)
    clusters = sorted(ref["page_id"].unique())
    n = len(clusters)
    index_of = {c: i for i, c in enumerate(clusters)}
    page_of = ref["page_id"].values
    label_of = ref["label"].values

    systems = {}
    for m in data["model"].unique():
        d = data[data["model"] == m].reset_index(drop=True)
        counts = np.zeros((n, 4))
        for i in range(len(d)):
            j = index_of[d["page_id"][i]]
            t, q = d["label"][i], d["pred"][i]
            counts[j, 0] += (t == 1) and (q == 1)
            counts[j, 1] += (t == 0) and (q == 1)
            counts[j, 2] += (t == 1) and (q == 0)
            counts[j, 3] += (t == 0) and (q == 0)
        systems[m] = [counts]

    files = sorted(glob.glob(os.path.join(ec_dir, "predictions_*_seed*.csv")))
    by_model = {}
    for f in files:
        name = os.path.basename(f)[len("predictions_"):].rsplit("_seed", 1)[0]
        by_model.setdefault(name.replace("_", "/"), []).append(f)

    aligned = True
    for name, paths in by_model.items():
        per_seed = []
        for f in sorted(paths):
            d = pd.read_csv(f)
            if len(d) != len(ref):
                aligned = False
                break
            true_here = (d["true"].astype(str) == "1").astype(int).values
            if not (true_here == label_of).all():
                aligned = False
                break
            pred_here = (d["predicted"].astype(str) == "1").astype(int).values
            counts = np.zeros((n, 4))
            for i in range(len(d)):
                j = index_of[page_of[i]]
                t, q = label_of[i], pred_here[i]
                counts[j, 0] += (t == 1) and (q == 1)
                counts[j, 1] += (t == 0) and (q == 1)
                counts[j, 2] += (t == 1) and (q == 0)
                counts[j, 3] += (t == 0) and (q == 0)
            per_seed.append(counts)
        if not aligned:
            break
        systems[pretty(name)] = per_seed
        print("loaded", pretty(name), "with", len(per_seed), "seeds")

    if not aligned:
        print()
        print("the transformer rows do not line up with ec_predictions.csv, so the EC part is skipped.")
        print("the two files must come from the same dataset.tsv in the same order.")
    else:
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
        print("EC, " + proto)
        print("%d pages resampled, %d bootstrap samples" % (n, N_BOOT))
        print("%-14s %-24s %-24s" % ("model", "accuracy [95% CI]", "F1 [95% CI]"))
        for m in names:
            a, f = score(m, np.arange(n))
            a1, a2 = interval(boot[m]["acc"])
            f1, f2 = interval(boot[m]["f1"])
            print("%-14s %.3f [%.3f, %.3f]    %.3f [%.3f, %.3f]" % (m, a, a1, a2, f, f1, f2))
            rows.append([proto, m, "accuracy", a, a1, a2])
            rows.append([proto, m, "F1", f, f1, f2])

        best = "PrivBERT" if "PrivBERT" in names else names[-1]
        print()
        print("paired differences in accuracy, %s minus each other model:" % best)
        for other in names:
            if other == best:
                continue
            r = compare("%s minus %s" % (best, other), boot[best]["acc"] - boot[other]["acc"])
            rows.append([proto, r[0], "accuracy difference", r[1], r[2], r[3]])
else:
    print()
    print("need ec_predictions.csv and the transformer_ec folder")

out_path = os.path.join(PROCESSED, "bootstrap_transformer_ec.csv")
pd.DataFrame(rows, columns=["protocol", "model", "metric", "estimate", "ci_low", "ci_high"]).to_csv(out_path, index=False)
print()
print("saved", out_path)
