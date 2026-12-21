from pathlib import Path
import os
import re
import time
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

BASE_DIR = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
EC_FILE = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "ec-darkpattern" / "dataset" / "dataset.tsv")
OUT_DIR = os.path.join(BASE_DIR, "transformer_ec_protocols")

MODELS = ["roberta-base", "mukund/privbert"]
SEEDS = [82, 83, 84]
LRS = [2e-5, 3e-5, 5e-5]
FOLD_SEED = 42
N_FOLDS = 5
MAX_EPOCHS = 8
PATIENCE = 2
BATCH_SIZE = 16
MAX_LEN = 256
VAL_SHARE = 0.15

# stop starting new runs after this many hours, so the session ends in time to save
TIME_BUDGET_HOURS = 8

# set to False for the full run
QUICK_TEST = True

PROTOCOLS = ["1. stratified 5-fold, all rows",
             "2. 5-fold grouped by page_id",
             "3. 5-fold grouped by text template (numbers replaced)",
             "4. stratified 5-fold, exact duplicate texts removed"]

device = "cuda" if torch.cuda.is_available() else "cpu"
START_TIME = time.time()


def out_of_time():
    return (time.time() - START_TIME) / 3600 > TIME_BUDGET_HOURS


def load_ec():
    df = pd.read_csv(EC_FILE, sep="\t", encoding="utf-8", dtype=str, keep_default_na=False)
    df["text"] = df["text"].apply(lambda t: " ".join(t.split()))
    df = df[df["label"].isin(["0", "1"])].copy()
    df["label"] = df["label"].astype(int)
    df = df[df["text"] != ""].reset_index(drop=True)
    df["template"] = df["text"].str.lower().str.replace(r"\d+", "0", regex=True)
    return df


def short(name):
    if name == "roberta-base":
        return "roberta"
    if name.endswith("privbert"):
        return "privbert"
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def predict(model, tok, texts, idx):
    model.eval()
    order = sorted(range(len(idx)), key=lambda i: len(texts[idx[i]]))
    probs = np.zeros((len(idx), 2))
    with torch.no_grad():
        for s in range(0, len(order), 32):
            part = order[s:s + 32]
            enc = tok([texts[idx[i]] for i in part], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            probs[part] = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    return probs


def fit(model_name, tok, seed, lr, texts, y, train_idx, val_idx, label):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    def collate(batch):
        enc = tok([texts[i] for i in batch], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(y[batch], dtype=torch.long)
        return enc

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader([int(i) for i in train_idx], batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate, generator=g)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val = -1
    best_epoch = 0
    best_state = None
    bad = 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        loss_sum = 0
        for batch in loader:
            batch = batch.to(device)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            loss_sum += out.loss.item()
        val = f1_score(y[val_idx], predict(model, tok, texts, val_idx).argmax(axis=1),
                       average="macro", zero_division=0)
        print("   ", label, "epoch", epoch + 1, "loss", round(loss_sum / len(loader), 4),
              "val macro F1", round(val, 4))
        if val > best_val:
            best_val = val
            best_epoch = epoch + 1
            best_state = {}
            for n, v in model.state_dict().items():
                best_state[n] = v.detach().cpu().clone()
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print("    no improvement for", PATIENCE, "epochs, stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_val


def get_run(tag, model_name, tok, seed, k, lr, texts, y, train_idx, val_idx, test_idx):
    name = tag + "_" + short(model_name) + "_seed" + str(seed) + "_fold" + str(k) + "_lr" + str(lr)
    path = os.path.join(RUN_DIR, name + ".npz")
    if os.path.exists(path):
        r = np.load(path)
        return {"test_probs": r["test_probs"], "val_macro": float(r["val_macro"]),
                "best_epoch": int(r["best_epoch"])}
    if out_of_time():
        print()
        print("time budget of", TIME_BUDGET_HOURS, "hours reached. stopping here so the finished runs are saved.")
        print("add this session's output as an input next time and run again to carry on.")
        raise SystemExit
    print("  run:", name)
    t0 = time.time()
    model, best_epoch, best_val = fit(model_name, tok, seed, lr, texts, y, train_idx, val_idx, name)
    test_probs = predict(model, tok, texts, test_idx)
    del model
    np.savez(path, test_probs=test_probs, val_macro=best_val, best_epoch=best_epoch)
    print("  finished in", round((time.time() - t0) / 60), "minutes, best epoch", best_epoch,
          "val macro F1", round(best_val, 4))
    return {"test_probs": test_probs, "val_macro": best_val, "best_epoch": best_epoch}


random.seed(FOLD_SEED)
np.random.seed(FOLD_SEED)

full = load_ec()
print("device:", device)
print("rows:", len(full), " dark patterns:", int(full["label"].sum()),
      " not dark:", int((full["label"] == 0).sum()))
print("unique page_ids:", full["page_id"].nunique())
print("duplicate texts:", int(full.duplicated("text").sum()))
print("unique templates:", full["template"].nunique())

if QUICK_TEST:
    OUT_DIR = OUT_DIR + "_quicktest"
    MODELS = ["distilroberta-base"]
    SEEDS = [82, 83]
    LRS = [3e-5, 5e-5]
    MAX_EPOCHS = 2
    PROTOCOLS = PROTOCOLS[:2]
    full = full.sample(300, random_state=FOLD_SEED).reset_index(drop=True)
    print("QUICK TEST: small model, 300 rows, 2 protocols. Scores from this run mean nothing.")

RUN_DIR = os.path.join(OUT_DIR, "runs")
os.makedirs(RUN_DIR, exist_ok=True)

summary_rows = []

for pi, protocol in enumerate(PROTOCOLS):
    tag = "p" + str(pi + 1)
    if protocol.startswith("4."):
        data = full.drop_duplicates("text").reset_index(drop=True)
    else:
        data = full
    texts = data["text"].tolist()
    y = data["label"].values
    n = len(data)

    if protocol.startswith("2."):
        groups = data["page_id"].values
    elif protocol.startswith("3."):
        groups = data["template"].values
    else:
        groups = None

    if groups is None:
        splits = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                      random_state=FOLD_SEED).split(np.zeros(n), y))
    else:
        splits = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                           random_state=FOLD_SEED).split(np.zeros(n), y, groups))
        for train, test in splits:
            assert not (set(groups[train]) & set(groups[test]))

    train_of, val_of, test_of = {}, {}, {}
    for k, (rest, test) in enumerate(splits):
        test_of[k] = test
        if groups is None:
            inner = StratifiedKFold(n_splits=max(2, int(round(1 / VAL_SHARE))), shuffle=True,
                                    random_state=FOLD_SEED + k + 1)
            tr, va = next(inner.split(np.zeros(len(rest)), y[rest]))
        else:
            inner = StratifiedGroupKFold(n_splits=max(2, int(round(1 / VAL_SHARE))), shuffle=True,
                                         random_state=FOLD_SEED + k + 1)
            tr, va = next(inner.split(np.zeros(len(rest)), y[rest], groups[rest]))
        train_of[k] = rest[tr]
        val_of[k] = rest[va]

    print()
    print("=" * 70)
    print(protocol, "(%d rows)" % n)
    for k in range(N_FOLDS):
        print("  fold", k, "train", len(train_of[k]), "validation", len(val_of[k]), "test", len(test_of[k]))

    for model_name in MODELS:
        print()
        print(" MODEL:", model_name)
        tok = AutoTokenizer.from_pretrained(model_name)
        chosen_lr = {}
        for seed in SEEDS:
            probs = np.zeros((n, 2))
            fold_scores = []
            for k in range(N_FOLDS):
                args = (texts, y, train_of[k], val_of[k], test_of[k])
                if seed == SEEDS[0]:
                    best = None
                    for lr in LRS:
                        r = get_run(tag, model_name, tok, seed, k, lr, *args)
                        if best is None or r["val_macro"] > best["val_macro"]:
                            best = r
                            chosen_lr[k] = lr
                    run = best
                    print("  fold", k, "chosen learning rate:", chosen_lr[k])
                else:
                    run = get_run(tag, model_name, tok, seed, k, chosen_lr[k], *args)
                t = test_of[k]
                probs[t] = run["test_probs"]
                pred = run["test_probs"].argmax(axis=1)
                fold_scores.append({"accuracy": accuracy_score(y[t], pred),
                                    "f1": f1_score(y[t], pred, zero_division=0),
                                    "macro_f1": f1_score(y[t], pred, average="macro", zero_division=0)})
            fs = pd.DataFrame(fold_scores).mean()
            summary_rows.append({"protocol": protocol, "model": model_name, "seed": seed,
                                 "accuracy": round(fs["accuracy"], 4),
                                 "f1": round(fs["f1"], 4),
                                 "macro_f1": round(fs["macro_f1"], 4)})
            print("  seed", seed, "accuracy", round(fs["accuracy"], 3),
                  "F1", round(fs["f1"], 3), "macro F1", round(fs["macro_f1"], 3))

            out = data[["page_id", "text", "label"]].copy()
            out["predicted"] = probs.argmax(axis=1)
            out["prob_dark"] = probs[:, 1].round(4)
            out.to_csv(os.path.join(OUT_DIR, "predictions_" + tag + "_" + short(model_name) +
                                    "_seed" + str(seed) + ".csv"), index=False)

        pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "ec_protocols_by_seed.csv"), index=False)

summary = pd.DataFrame(summary_rows)
cols = ["accuracy", "f1", "macro_f1"]
mean_table = summary.groupby(["protocol", "model"], sort=False)[cols].mean().round(4)
std_table = summary.groupby(["protocol", "model"], sort=False)[cols].std().round(4)
final = mean_table.copy()
for c in cols:
    final[c + "_std"] = std_table[c]
final.to_csv(os.path.join(OUT_DIR, "ec_protocols_mean_over_seeds.csv"))

print()
print("MEAN OVER", len(SEEDS), "SEEDS, BY PROTOCOL")
print(final.to_string())
print()
print("saved in", OUT_DIR)
