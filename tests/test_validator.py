import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from pathlib import Path
import os
import csv
import random
from collections import Counter
from opp115_loader import ROOT, get_segments, get_annotations, check_span
from evidence_validator import check_quote, is_supported

PROCESSED = str(Path(__file__).resolve().parent.parent.parent / "Data" / "processed")
N_POS = 1000
SEED = 42
random.seed(SEED)

policies = sorted(n[:-4] for n in os.listdir(os.path.join(ROOT, "annotations")) if n.endswith(".csv"))
segments_of = {}
gold = []
for policy in policies:
    segs = get_segments(policy)
    segments_of[policy] = segs
    seen = set()
    for r in get_annotations(policy, "raw"):
        if r["segment"] >= len(segs):
            continue
        for name, info in r["attributes"].items():
            if check_span(segs[r["segment"]], info) in ("exact", "same after removing tags"):
                q = info["selectedText"]
                if len(q.split()) >= 4 and (r["segment"], q) not in seen:
                    seen.add((r["segment"], q))
                    gold.append((policy, r["segment"], q))

print("gold quotes found:", len(gold))
random.shuffle(gold)
gold = gold[:N_POS]
print("quotes used:", len(gold))

rows = []


def report(name, statuses):
    n = len(statuses)
    ok = sum(is_supported(s) for s in statuses)
    counts = dict(Counter(statuses))
    print("%-48s accepted %5.1f%%   %s" % (name, 100 * ok / n, counts))
    rows.append([name, n, round(100 * ok / n, 1), counts])


# 1. the real gold quote against its own segment: should be accepted
statuses = [check_quote(segments_of[p][s], q)[0] for p, s, q in gold]
report("gold quote, its own segment", statuses)

# 2. the same quote against a different segment: should be rejected
statuses = []
for p, s, q in gold:
    if random.random() < 0.5 or len(policies) == 1:
        other_policy = p
        other = random.choice([i for i in range(len(segments_of[p])) if i != s] or [s])
    else:
        other_policy = random.choice([x for x in policies if x != p])
        other = random.randrange(len(segments_of[other_policy]))
    statuses.append(check_quote(segments_of[other_policy][other], q)[0])
report("gold quote, a different segment", statuses)

# 3. first 60 percent of the quote: a shortened quote should still be accepted
statuses = []
for p, s, q in gold:
    words = q.split()
    statuses.append(check_quote(segments_of[p][s], " ".join(words[:max(3, int(len(words) * 0.6))]))[0])
report("shortened quote (first 60% of words)", statuses)

# 4. some words replaced by other words, like a model that paraphrases
for share in (0.1, 0.2, 0.3, 0.5):
    statuses = []
    for p, s, q in gold:
        pool = " ".join(segments_of[p][random.randrange(len(segments_of[p]))] for _ in range(3)).split()
        words = q.split()
        for i in random.sample(range(len(words)), max(1, int(len(words) * share))):
            words[i] = random.choice(pool)
        statuses.append(check_quote(segments_of[p][s], " ".join(words))[0])
    report("%d%% of the words replaced" % int(share * 100), statuses)

out_path = os.path.join(PROCESSED, "validator_test_results.csv")
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["test", "n", "accepted_percent", "status_counts"])
    w.writerows(rows)
print()
print("saved", out_path)
