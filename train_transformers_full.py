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
from sklearn.metrics import f1_score

BASE_DIR = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
DATA_FILE = os.path.join(BASE_DIR, "opp115_segments.csv")
OUT_DIR = os.path.join(BASE_DIR, "transformer_full")

MODELS = ["roberta-base", "mukund/privbert"]
SEEDS = [82, 83, 84]
LRS = [2e-5, 3e-5, 5e-5]
FOLD_SEED = 82
N_FOLDS = 5
MAX_EPOCHS = 8
PATIENCE = 2
BATCH_SIZE = 16
MAX_LEN = 512
VAL_SHARE = 0.15

# stop starting new runs after this many hours, so the session ends in time to save
TIME_BUDGET_HOURS = 9

# set to False for the full run
QUICK_TEST = True
TRAIN_FINAL = True

CATEGORIES = [
    "First Party Collection/Use",
    "Third Party Sharing/Collection",
    "User Choice/Control",
    "User Access, Edit and Deletion",
    "Data Retention",
    "Data Security",
    "Policy Change",
    "Do Not Track",
    "International and Specific Audiences",
    "Other",
]
NCAT = len(CATEGORIES)

device = "cuda" if torch.cuda.is_available() else "cpu"
START_TIME = time.time()


def out_of_time():
    return (time.time() - START_TIME) / 3600 > TIME_BUDGET_HOURS


def find_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def predict(model, tok, idx):
    model.eval()
    order = sorted(range(len(idx)), key=lambda i: len(texts[idx[i]]))
    probs = np.zeros((len(idx), NCAT))
    with torch.no_grad():
        for s in range(0, len(order), 32):
            part = order[s:s + 32]
            enc = tok([texts[idx[i]] for i in part], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            probs[part] = torch.sigmoid(model(**enc).logits).cpu().numpy()
    return probs


def macro_f1(y_true, probs):
    return f1_score(y_true, (probs >= 0.5).astype(int), average="macro", zero_division=0)


def fit(model_name, tok, seed, lr, train_idx, val_idx, epochs, label):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NCAT, problem_type="multi_label_classification")
    model.to(device)

    def collate(batch):
        enc = tok([texts[i] for i in batch], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(Y[batch], dtype=torch.float)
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
        val = macro_f1(Y[val_idx], predict(model, tok, val_idx))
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


def tune_thresholds(y_val, p_val):
    th = np.full(NCAT, 0.5)
    grid = sorted(np.arange(0.1, 0.91, 0.05), key=lambda t: abs(t - 0.5))
    for j in range(NCAT):
        if y_val[:, j].sum() == 0:
            continue
        best = -1
        for t in grid:
            f = f1_score(y_val[:, j], (p_val[:, j] >= t).astype(int), zero_division=0)
            if f > best + 1e-9:
                best = f
                th[j] = t
    return th


df = pd.read_csv(DATA_FILE)
print("device:", device)
print("rows in file:", len(df))
print("columns:", list(df.columns))

text_col = find_col(df, ["segment_text", "text", "segment", "clean_text"])
policy_col = find_col(df, ["policy", "policy_name", "policy_id", "policy_stem", "file_stem", "policy_file"])
if text_col is None or policy_col is None:
    print("Could not find the text column or the policy column.")
    print("Add the right names to the two find_col lines and run again.")
    raise SystemExit

if all(c in df.columns for c in CATEGORIES):
    Y = df[CATEGORIES].astype(int).values
else:
    label_col = find_col(df, ["labels", "categories", "label", "category"])
    if label_col is None:
        print("Could not find the label columns.")
        raise SystemExit
    Y = np.zeros((len(df), NCAT), dtype=int)
    for i, s in enumerate(df[label_col].fillna("").astype(str)):
        for j, c in enumerate(CATEGORIES):
            if c in s:
                Y[i, j] = 1

keep = Y.sum(axis=1) > 0
df = df[keep].reset_index(drop=True)
Y = Y[keep]
df[text_col] = df[text_col].fillna("").astype(str)

print("text column:", text_col, "| policy column:", policy_col)
print("labelled segments:", len(df), "(baseline used 3,729)")
print("policies:", df[policy_col].nunique())
for j, c in enumerate(CATEGORIES):
    print("  ", c, Y[:, j].sum())

if "fold" in df.columns:
    folds = df["fold"].values
    fold_ids = sorted(df["fold"].unique())
    print("using the fold column from the file")
else:
    policies = sorted(df[policy_col].unique())
    random.Random(FOLD_SEED).shuffle(policies)
    fold_of = {}
    for i, p in enumerate(policies):
        fold_of[p] = i % N_FOLDS
    folds = df[policy_col].map(fold_of).values
    fold_ids = list(range(N_FOLDS))

if QUICK_TEST:
    OUT_DIR = OUT_DIR + "_quicktest"
    MODELS = ["distilroberta-base"]
    SEEDS = [82, 83]
    LRS = [3e-5, 5e-5]
    MAX_EPOCHS = 2
    pick = np.random.RandomState(FOLD_SEED).choice(len(df), min(300, len(df)), replace=False)
    df = df.iloc[pick].reset_index(drop=True)
    Y = Y[pick]
    folds = folds[pick]
    print("QUICK TEST: small model, 300 segments, 2 epochs. Scores from this run mean nothing.")

RUN_DIR = os.path.join(OUT_DIR, "runs")
os.makedirs(RUN_DIR, exist_ok=True)
texts = df[text_col].tolist()
policy_values = df[policy_col].values

# within each fold, a share of the training policies is held out for validation
train_of = {}
val_of = {}
test_of = {}
split_rows = []
for k in fold_ids:
    test_of[k] = np.where(folds == k)[0]
    train_policies = sorted(set(policy_values[folds != k]))
    random.Random(FOLD_SEED + int(k) + 1).shuffle(train_policies)
    n_val = max(1, round(VAL_SHARE * len(train_policies)))
    val_policies = set(train_policies[:n_val])
    is_val = np.array([p in val_policies for p in policy_values])
    val_of[k] = np.where((folds != k) & is_val)[0]
    train_of[k] = np.where((folds != k) & ~is_val)[0]
    for p in sorted(set(policy_values)):
        if p in val_policies:
            part = "validation"
        elif p in set(policy_values[folds == k]):
            part = "test"
        else:
            part = "train"
        split_rows.append({"fold": k, "policy": p, "part": part})
    print("fold", k, "train", len(train_of[k]), "validation", len(val_of[k]), "test", len(test_of[k]))
pd.DataFrame(split_rows).to_csv(os.path.join(OUT_DIR, "opp115_splits.csv"), index=False)
fold_table = pd.DataFrame({"policy": policy_values, "fold": folds}).drop_duplicates()
fold_table.sort_values(["fold", "policy"]).to_csv(os.path.join(OUT_DIR, "opp115_folds.csv"), index=False)

total_runs = len(MODELS) * len(fold_ids) * (len(LRS) + len(SEEDS) - 1)
print("training runs needed in total:", total_runs, "(finished runs are skipped)")

summary_rows = []
category_rows = []
choice_rows = []
length_rows = []
final_info = {}

for model_name in MODELS:
    print()
    print("MODEL:", model_name)
    tok = AutoTokenizer.from_pretrained(model_name)

    lengths = np.array([len(x) for x in tok(texts, truncation=False)["input_ids"]])
    length_rows.append({"model": model_name, "segments": len(texts),
                        "median_tokens": int(np.median(lengths)), "max_tokens": int(lengths.max()),
                        "over_256": int((lengths > 256).sum()), "over_" + str(MAX_LEN): int((lengths > MAX_LEN).sum())})
    print("segments longer than", MAX_LEN, "tokens (cut off):", int((lengths > MAX_LEN).sum()), "of", len(texts))

    chosen_lr = {}
    all_thresholds = []
    all_epochs = []
    seed_scores = []
    for seed in SEEDS:
        probs = np.zeros((len(df), NCAT))
        pred_tuned = np.zeros((len(df), NCAT), dtype=int)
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
            th = tune_thresholds(Y[val_of[k]], run["val_probs"])
            all_thresholds.append(th)
            all_epochs.append(run["best_epoch"])
            t = test_of[k]
            probs[t] = run["test_probs"]
            pred_tuned[t] = (run["test_probs"] >= th).astype(int)
            pred_default = (run["test_probs"] >= 0.5).astype(int)
            fold_scores.append({
                "micro_default": f1_score(Y[t], pred_default, average="micro", zero_division=0),
                "macro_default": f1_score(Y[t], pred_default, average="macro", zero_division=0),
                "micro_tuned": f1_score(Y[t], pred_tuned[t], average="micro", zero_division=0),
                "macro_tuned": f1_score(Y[t], pred_tuned[t], average="macro", zero_division=0)})
        fs = pd.DataFrame(fold_scores).mean()
        seed_scores.append(fs)
        summary_rows.append({"model": model_name, "seed": seed,
                             "micro_f1_default": round(fs["micro_default"], 4),
                             "macro_f1_default": round(fs["macro_default"], 4),
                             "micro_f1_tuned": round(fs["micro_tuned"], 4),
                             "macro_f1_tuned": round(fs["macro_tuned"], 4)})
        print("  seed", seed, "micro F1", round(fs["micro_default"], 3), "macro F1", round(fs["macro_default"], 3),
              "| with tuned thresholds: micro", round(fs["micro_tuned"], 3), "macro", round(fs["macro_tuned"], 3))

        pred_default_all = (probs >= 0.5).astype(int)
        f_def = f1_score(Y, pred_default_all, average=None, zero_division=0)
        f_tun = f1_score(Y, pred_tuned, average=None, zero_division=0)
        for j, c in enumerate(CATEGORIES):
            category_rows.append({"model": model_name, "seed": seed, "category": c,
                                  "segments": int(Y[:, j].sum()),
                                  "f1_default": f_def[j], "f1_tuned": f_tun[j]})

        out = pd.DataFrame({"policy": policy_values, "fold": folds})
        for j, c in enumerate(CATEGORIES):
            out["true_" + c] = Y[:, j]
            out["prob_" + c] = probs[:, j].round(4)
            out["pred_tuned_" + c] = pred_tuned[:, j]
        out.to_csv(os.path.join(OUT_DIR, "predictions_" + model_name.replace("/", "_") + "_seed" + str(seed) + ".csv"),
                   index=False)

    mean_scores = pd.DataFrame(seed_scores).mean()
    lr_list = list(chosen_lr.values())
    final_info[model_name] = {"score": float(mean_scores["macro_tuned"] + mean_scores["micro_tuned"]),
                              "lr": max(set(lr_list), key=lr_list.count),
                              "epochs": int(round(np.median(all_epochs))),
                              "thresholds": np.mean(all_thresholds, axis=0)}

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(OUT_DIR, "results_by_seed.csv"), index=False)
score_cols = ["micro_f1_default", "macro_f1_default", "micro_f1_tuned", "macro_f1_tuned"]
mean_table = summary.groupby("model", sort=False)[score_cols].mean().round(4)
std_table = summary.groupby("model", sort=False)[score_cols].std().round(4)
final_table = mean_table.copy()
for c in score_cols:
    final_table[c + "_std"] = std_table[c]
final_table.to_csv(os.path.join(OUT_DIR, "results_mean_over_seeds.csv"))

cats = pd.DataFrame(category_rows)
cat_table = cats.groupby(["model", "category"], sort=False)[["segments", "f1_default", "f1_tuned"]].mean().round(4)
cat_table.to_csv(os.path.join(OUT_DIR, "results_by_category.csv"))
pd.DataFrame(choice_rows).to_csv(os.path.join(OUT_DIR, "learning_rate_search.csv"), index=False)
pd.DataFrame(length_rows).to_csv(os.path.join(OUT_DIR, "segment_lengths.csv"), index=False)

print()
print("MEAN OVER", len(SEEDS), "SEEDS (5 policy-grouped folds each)")
print(final_table.to_string())
print()
print("F1 BY CATEGORY (mean over seeds)")
print(cat_table.to_string())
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
                "max_len": MAX_LEN, "categories": CATEGORIES,
                "thresholds": [round(float(t), 3) for t in info["thresholds"]]}
    with open(os.path.join(final_dir, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    print("final model saved in", final_dir)
