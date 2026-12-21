from pathlib import Path
import os
import json
import time
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

BASE_DIR = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
EC_FILE = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "ec-darkpattern" / "dataset" / "dataset.tsv")
OUT_DIR = os.path.join(BASE_DIR, "transformer_ec")

# set these if the columns are not detected correctly
TEXT_COL = None
LABEL_COL = None

MODELS = ["roberta-base", "mukund/privbert"]
SEEDS = [82, 83, 84]
LRS = [2e-5, 3e-5, 5e-5]
FOLD_SEED = 82
N_FOLDS = 5
MAX_EPOCHS = 8
PATIENCE = 2
BATCH_SIZE = 16
MAX_LEN = 256
VAL_SHARE = 0.15

# stop starting new runs after this many hours, so the session ends in time to save
TIME_BUDGET_HOURS = 9

# set to False for the full run
QUICK_TEST = True
TRAIN_FINAL = True

device = "cuda" if torch.cuda.is_available() else "cpu"
START_TIME = time.time()


def out_of_time():
    return (time.time() - START_TIME) / 3600 > TIME_BUDGET_HOURS


def pick_columns(df):
    text = TEXT_COL
    label = LABEL_COL
    if text is None:
        best = -1
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
                continue
            length = df[c].fillna("").astype(str).str.len().mean()
            if length > best:
                best = length
                text = c
    if label is None:
        best = None
        for c in df.columns:
            if c == text:
                continue
            n = df[c].nunique(dropna=True)
            if 2 <= n <= 30:
                if best is None or n < best[1]:
                    best = (c, n)
        if best is not None:
            label = best[0]
    return text, label


def predict(model, tok, idx):
    model.eval()
    order = sorted(range(len(idx)), key=lambda i: len(texts[idx[i]]))
    probs = np.zeros((len(idx), NCLASS))
    with torch.no_grad():
        for s in range(0, len(order), 32):
            part = order[s:s + 32]
            enc = tok([texts[idx[i]] for i in part], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            probs[part] = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    return probs


def fit(model_name, tok, seed, lr, train_idx, val_idx, epochs, label):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=NCLASS)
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
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val = -1
    best_epoch = 0
    best_state = None
    bad = 0
    start = time.time()
    done = 0
    for epoch in range(epochs):
        model.train()
        loss_sum = 0
        for step, batch in enumerate(loader):
            batch = batch.to(device)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            loss_sum += out.loss.item()
            done += 1
            if done == 20:
                per_step = (time.time() - start) / 20
                print("    about", round(per_step * len(loader) / 60, 1), "minutes per epoch")
            if (step + 1) % 50 == 0:
                print("    epoch", epoch + 1, "step", step + 1, "of", len(loader),
                      "loss", round(loss_sum / (step + 1), 4))
        if val_idx is None:
            print("   ", label, "epoch", epoch + 1, "loss", round(loss_sum / len(loader), 4))
            best_epoch = epoch + 1
            continue
        val = f1_score(y[val_idx], predict(model, tok, val_idx).argmax(axis=1),
                       average="macro", zero_division=0)
        print("   ", label, "epoch", epoch + 1, "loss", round(loss_sum / len(loader), 4),
              "val macro F1", round(val, 4))
        if val > best_val:
            best_val = val
            best_epoch = epoch + 1
            best_state = {}
            for name, v in model.state_dict().items():
                best_state[name] = v.detach().cpu().clone()
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print("    no improvement for", PATIENCE, "epochs, stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_val


def get_run(model_name, tok, seed, k, lr):
    name = model_name.replace("/", "_") + "_seed" + str(seed) + "_fold" + str(k) + "_lr" + str(lr)
    path = os.path.join(RUN_DIR, name + ".npz")
    if os.path.exists(path):
        r = np.load(path)
        return {"val_probs": r["val_probs"], "test_probs": r["test_probs"],
                "best_epoch": int(r["best_epoch"]), "val_macro": float(r["val_macro"])}
    if out_of_time():
        print()
        print("time budget of", TIME_BUDGET_HOURS, "hours reached. stopping here so the finished runs are saved.")
        print("add this session's output as an input next time and run again to carry on.")
        raise SystemExit
    print("  run:", name)
    t0 = time.time()
    model, best_epoch, best_val = fit(model_name, tok, seed, lr, train_of[k], val_of[k], MAX_EPOCHS, name)
    val_probs = predict(model, tok, val_of[k])
    test_probs = predict(model, tok, test_of[k])
    del model
    np.savez(path, val_probs=val_probs, test_probs=test_probs, best_epoch=best_epoch, val_macro=best_val)
    print("  finished in", round((time.time() - t0) / 60), "minutes, best epoch", best_epoch,
          "val macro F1", round(best_val, 4))
    return {"val_probs": val_probs, "test_probs": test_probs, "best_epoch": best_epoch, "val_macro": best_val}


random.seed(FOLD_SEED)
np.random.seed(FOLD_SEED)

sep = "\t" if EC_FILE.lower().endswith((".tsv", ".tab")) else ","
df = pd.read_csv(EC_FILE, sep=sep)
print("device:", device)
print("rows in file:", len(df))
print("columns:", list(df.columns))

text_col, label_col = pick_columns(df)
if text_col is None or label_col is None:
    print("Could not work out the text and label columns.")
    print("Set TEXT_COL and LABEL_COL at the top of the script and run again.")
    raise SystemExit
print("text column:", text_col, "| label column:", label_col)

df = df[[text_col, label_col]].dropna()
df[text_col] = df[text_col].astype(str).str.strip()
df = df[df[text_col].str.len() > 0].reset_index(drop=True)

CLASSES = sorted(df[label_col].astype(str).unique())
NCLASS = len(CLASSES)
class_index = {}
for i, c in enumerate(CLASSES):
    class_index[c] = i
y = df[label_col].astype(str).map(class_index).values
texts = df[text_col].tolist()

print("rows kept:", len(df), "| classes:", NCLASS)
for c in CLASSES:
    print("  ", c, int((df[label_col].astype(str) == c).sum()))

small = [c for c in CLASSES if (df[label_col].astype(str) == c).sum() < N_FOLDS]
if small:
    print("These classes have fewer rows than folds, so the split may be uneven:", small)

if QUICK_TEST:
    OUT_DIR = OUT_DIR + "_quicktest"
    MODELS = ["distilroberta-base"]
    SEEDS = [82, 83]
    LRS = [3e-5, 5e-5]
    MAX_EPOCHS = 2
    pick = np.random.RandomState(FOLD_SEED).choice(len(df), min(300, len(df)), replace=False)
    df = df.iloc[pick].reset_index(drop=True)
    y = y[pick]
    texts = [texts[i] for i in pick]
    print("QUICK TEST: small model, 300 rows, 2 epochs. Scores from this run mean nothing.")

RUN_DIR = os.path.join(OUT_DIR, "runs")
os.makedirs(RUN_DIR, exist_ok=True)

# stratified folds, with a validation share held out from the training rows
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
folds = np.zeros(len(df), dtype=int)
for k, (tr, te) in enumerate(skf.split(np.zeros(len(df)), y)):
    folds[te] = k
fold_ids = list(range(N_FOLDS))

train_of = {}
val_of = {}
test_of = {}
for k in fold_ids:
    test_of[k] = np.where(folds == k)[0]
    rest = np.where(folds != k)[0]
    inner = StratifiedKFold(n_splits=max(2, int(round(1 / VAL_SHARE))), shuffle=True,
                            random_state=FOLD_SEED + k + 1)
    tr, va = next(inner.split(np.zeros(len(rest)), y[rest]))
    train_of[k] = rest[tr]
    val_of[k] = rest[va]
    print("fold", k, "train", len(train_of[k]), "validation", len(val_of[k]), "test", len(test_of[k]))

pd.DataFrame({"row": np.arange(len(df)), "fold": folds}).to_csv(
    os.path.join(OUT_DIR, "ec_folds.csv"), index=False)

total_runs = len(MODELS) * len(fold_ids) * (len(LRS) + len(SEEDS) - 1)
print("training runs needed in total:", total_runs, "(finished runs are skipped)")

summary_rows = []
class_rows = []
choice_rows = []
length_rows = []
final_info = {}

for model_name in MODELS:
    print()
    print("MODEL:", model_name)
    tok = AutoTokenizer.from_pretrained(model_name)

    lengths = np.array([len(x) for x in tok(texts, truncation=False)["input_ids"]])
    length_rows.append({"model": model_name, "rows": len(texts),
                        "median_tokens": int(np.median(lengths)), "max_tokens": int(lengths.max()),
                        "over_" + str(MAX_LEN): int((lengths > MAX_LEN).sum())})
    print("rows longer than", MAX_LEN, "tokens (cut off):", int((lengths > MAX_LEN).sum()), "of", len(texts))

    chosen_lr = {}
    all_epochs = []
    seed_scores = []
    for seed in SEEDS:
        probs = np.zeros((len(df), NCLASS))
        fold_scores = []
        for k in fold_ids:
            if seed == SEEDS[0]:
                best = None
                for lr in LRS:
                    r = get_run(model_name, tok, seed, k, lr)
                    choice_rows.append({"model": model_name, "fold": k, "lr": lr,
                                        "val_macro_f1": round(r["val_macro"], 4), "best_epoch": r["best_epoch"]})
                    if best is None or r["val_macro"] > best["val_macro"]:
                        best = r
                        chosen_lr[k] = lr
                run = best
                print("  fold", k, "chosen learning rate:", chosen_lr[k])
            else:
                run = get_run(model_name, tok, seed, k, chosen_lr[k])
            all_epochs.append(run["best_epoch"])
            t = test_of[k]
            probs[t] = run["test_probs"]
            pred = run["test_probs"].argmax(axis=1)
            fold_scores.append({
                "accuracy": accuracy_score(y[t], pred),
                "micro_f1": f1_score(y[t], pred, average="micro", zero_division=0),
                "macro_f1": f1_score(y[t], pred, average="macro", zero_division=0)})
        fs = pd.DataFrame(fold_scores).mean()
        seed_scores.append(fs)
        summary_rows.append({"model": model_name, "seed": seed,
                             "accuracy": round(fs["accuracy"], 4),
                             "micro_f1": round(fs["micro_f1"], 4),
                             "macro_f1": round(fs["macro_f1"], 4)})
        print("  seed", seed, "accuracy", round(fs["accuracy"], 3),
              "micro F1", round(fs["micro_f1"], 3), "macro F1", round(fs["macro_f1"], 3))

        pred_all = probs.argmax(axis=1)
        per_class = f1_score(y, pred_all, average=None, labels=list(range(NCLASS)), zero_division=0)
        for i, c in enumerate(CLASSES):
            class_rows.append({"model": model_name, "seed": seed, "class": c,
                               "rows": int((y == i).sum()), "f1": per_class[i]})

        out = pd.DataFrame({"row": np.arange(len(df)), "fold": folds,
                            "text": texts,
                            "true": [CLASSES[i] for i in y],
                            "predicted": [CLASSES[i] for i in pred_all]})
        for i, c in enumerate(CLASSES):
            out["prob_" + str(c)] = probs[:, i].round(4)
        out.to_csv(os.path.join(OUT_DIR, "predictions_" + model_name.replace("/", "_") + "_seed" + str(seed) + ".csv"),
                   index=False)

    mean_scores = pd.DataFrame(seed_scores).mean()
    lr_list = list(chosen_lr.values())
    final_info[model_name] = {"score": float(mean_scores["macro_f1"]),
                              "lr": max(set(lr_list), key=lr_list.count),
                              "epochs": int(round(np.median(all_epochs)))}

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(OUT_DIR, "ec_results_by_seed.csv"), index=False)
score_cols = ["accuracy", "micro_f1", "macro_f1"]
mean_table = summary.groupby("model", sort=False)[score_cols].mean().round(4)
std_table = summary.groupby("model", sort=False)[score_cols].std().round(4)
final_table = mean_table.copy()
for c in score_cols:
    final_table[c + "_std"] = std_table[c]
final_table.to_csv(os.path.join(OUT_DIR, "ec_results_mean_over_seeds.csv"))

classes_df = pd.DataFrame(class_rows)
class_table = classes_df.groupby(["model", "class"], sort=False)[["rows", "f1"]].mean().round(4)
class_table.to_csv(os.path.join(OUT_DIR, "ec_results_by_class.csv"))
pd.DataFrame(choice_rows).to_csv(os.path.join(OUT_DIR, "ec_learning_rate_search.csv"), index=False)
pd.DataFrame(length_rows).to_csv(os.path.join(OUT_DIR, "ec_text_lengths.csv"), index=False)

print()
print("MEAN OVER", len(SEEDS), "SEEDS (5 stratified folds each)")
print(final_table.to_string())
print()
print("F1 BY CLASS (mean over seeds)")
print(class_table.to_string())
print()
print("saved in", OUT_DIR)

best_model = max(final_info, key=lambda m: final_info[m]["score"])
info = final_info[best_model]
final_dir = os.path.join(OUT_DIR, "final_model")
if TRAIN_FINAL and not os.path.exists(final_dir) and not out_of_time():
    print()
    print("training the final model:", best_model, "| learning rate", info["lr"], "| epochs", info["epochs"])
    tok = AutoTokenizer.from_pretrained(best_model)
    model, e, v = fit(best_model, tok, SEEDS[0], info["lr"], np.arange(len(df)), None, info["epochs"], "final model")
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    settings = {"base_model": best_model, "learning_rate": info["lr"], "epochs": info["epochs"],
                "max_len": MAX_LEN, "classes": CLASSES,
                "text_column": text_col, "label_column": label_col}
    with open(os.path.join(final_dir, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    print("final model saved in", final_dir)
