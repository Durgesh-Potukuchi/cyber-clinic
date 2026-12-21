from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from ec_loader import load_ec

OUT = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
SEED = 42
N_FOLDS = 5

df = load_ec()
print("rows:", len(df), " dark patterns:", df["label"].sum(), " not dark:", (df["label"] == 0).sum())
print("unique page_ids:", df["page_id"].nunique())
print("duplicate texts:", df.duplicated("text").sum())

# same text with the numbers replaced, to find near-duplicates such as "Only 2 left" and "Only 3 left"
df["template"] = df["text"].str.lower().str.replace(r"\d+", "0", regex=True)
print("unique templates:", df["template"].nunique())


def text_models():
    return {
        "LogReg": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                LogisticRegression(max_iter=1000)),
        "LinearSVM": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                   LinearSVC()),
    }


def length_features(texts):
    rows = []
    for t in texts:
        words = t.split()
        digits = sum(ch.isdigit() for ch in t)
        upper = sum(ch.isupper() for ch in t)
        rows.append([len(words), len(t), digits, upper / max(len(t), 1)])
    return np.array(rows)


def evaluate(model, X, y, splits):
    acc, auc, f1, prec, rec = [], [], [], [], []
    pred_all = np.zeros(len(y), dtype=int)
    score_all = np.zeros(len(y))
    fold_all = np.zeros(len(y), dtype=int)
    for k, (train, test) in enumerate(splits):
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X[test])[:, 1]
        else:
            score = model.decision_function(X[test])
        pred_all[test] = pred
        score_all[test] = score
        fold_all[test] = k
        acc.append(accuracy_score(y[test], pred))
        auc.append(roc_auc_score(y[test], score))
        f1.append(f1_score(y[test], pred))
        prec.append(precision_score(y[test], pred))
        rec.append(recall_score(y[test], pred))
    metrics = [np.mean(acc), np.mean(auc), np.mean(f1), np.mean(prec), np.mean(rec), np.std(f1)]
    return metrics, pred_all, score_all, fold_all


results = []
pred_frames = []


def keep_predictions(protocol, model_name, data, pred, score, fold):
    frame = data[["page_id", "text", "label", "Pattern Category"]].copy()
    frame.insert(0, "model", model_name)
    frame.insert(0, "protocol", protocol)
    frame["fold"] = fold
    frame["pred"] = pred
    frame["score"] = score
    pred_frames.append(frame)


def run_protocol(name, data, group_col=None):
    X = data["text"].values
    y = data["label"].values

    if group_col:
        groups = data[group_col].values
        splits = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))
        for train, test in splits:
            assert not (set(groups[train]) & set(groups[test]))
    else:
        splits = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, y))

    print()
    print(name, "(%d rows)" % len(data))
    print("%-18s %8s %6s %6s %9s %7s %7s" % ("model", "accuracy", "AUC", "F1", "precision", "recall", "F1 std"))
    for model_name, model in text_models().items():
        r, pred, score, fold = evaluate(model, X, y, splits)
        print("%-18s %8.3f %6.3f %6.3f %9.3f %7.3f %7.3f" % ((model_name,) + tuple(r)))
        results.append([name, model_name] + r)
        keep_predictions(name, model_name, data, pred, score, fold)

    # same split, but only surface features (length, digits, capitals)
    r, pred, score, fold = evaluate(make_pipeline(StandardScaler(), LogisticRegression()), length_features(X), y, splits)
    print("%-18s %8.3f %6.3f %6.3f %9.3f %7.3f %7.3f" % (("length only",) + tuple(r)))
    results.append([name, "length only"] + r)
    keep_predictions(name, "length only", data, pred, score, fold)


run_protocol("1. stratified 5-fold, all rows", df)
run_protocol("2. 5-fold grouped by page_id", df, "page_id")
run_protocol("3. 5-fold grouped by text template (numbers replaced)", df, "template")
run_protocol("4. stratified 5-fold, exact duplicate texts removed", df.drop_duplicates("text").reset_index(drop=True))

print()
print("reported in the dataset README (authors' protocol):")
print("  Logistic Regression  accuracy 0.961  AUC 0.989  F1 0.960  precision 0.981  recall 0.940")
print("  SVM                  accuracy 0.954  AUC 0.987  F1 0.952  precision 0.986  recall 0.922")

# which words does the logistic regression use most (fitted on all rows, for display only)
model = text_models()["LogReg"]
model.fit(df["text"].values, df["label"].values)
words = np.array(model.named_steps["tfidfvectorizer"].get_feature_names_out())
coef = model.named_steps["logisticregression"].coef_[0]
order = np.argsort(coef)
print()
print("words pointing to dark pattern:", list(words[order[-15:][::-1]]))
print("words pointing to not dark pattern:", list(words[order[:15]]))

os.makedirs(OUT, exist_ok=True)
out = pd.DataFrame(results, columns=["protocol", "model", "accuracy", "auc", "f1", "precision", "recall", "f1_std"])
out_path = os.path.join(OUT, "baseline_ec_results.csv")
out.to_csv(out_path, index=False)
pred_path = os.path.join(OUT, "ec_predictions.csv")
pd.concat(pred_frames).to_csv(pred_path, index=False)
print()
print("saved", out_path)
print("saved", pred_path)
