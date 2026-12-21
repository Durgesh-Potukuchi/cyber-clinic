from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support, f1_score

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
PATH = os.path.join(PROCESSED, "opp115_segments.csv")

df = pd.read_csv(PATH)
print("segments in file:", len(df))

# segments where no category had 2 annotators are left out for now
df = df[df["n_labels"] > 0].reset_index(drop=True)
print("segments used:", len(df))

CATEGORIES = list(df.columns[4:14])
X = df["clean_text"].values
Y = df[CATEGORIES].values
folds = df["fold"].values
n_folds = len(set(folds))

models = {
    "LogReg": OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
    "LinearSVM": OneVsRestClassifier(LinearSVC(class_weight="balanced")),
}

results = []
pred_frames = []
for model_name, model in models.items():
    pred = np.zeros_like(Y)
    fold_macro = []

    for f in range(n_folds):
        train = folds != f
        test = folds == f

        # tf-idf is fitted on the training folds only
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_train = vec.fit_transform(X[train])
        X_test = vec.transform(X[test])

        model.fit(X_train, Y[train])
        pred[test] = model.predict(X_test)
        fold_macro.append(f1_score(Y[test], pred[test], average="macro", zero_division=0))

    p, r, f1, support = precision_recall_fscore_support(Y, pred, zero_division=0)

    print()
    print(model_name)
    print("%-38s %7s %6s %6s %6s" % ("category", "support", "P", "R", "F1"))
    for i, c in enumerate(CATEGORIES):
        print("%-38s %7d %6.3f %6.3f %6.3f" % (c, support[i], p[i], r[i], f1[i]))
        results.append([model_name, c, support[i], p[i], r[i], f1[i]])

    frame = df[["policy", "segment_id", "fold"]].copy()
    frame.insert(0, "model", model_name)
    for i, c in enumerate(CATEGORIES):
        frame["true_" + c] = Y[:, i]
        frame["pred_" + c] = pred[:, i]
    pred_frames.append(frame)

    micro = f1_score(Y, pred, average="micro", zero_division=0)
    macro = f1_score(Y, pred, average="macro", zero_division=0)
    print("micro F1: %.3f   macro F1: %.3f" % (micro, macro))
    print("macro F1 per fold:", [round(x, 3) for x in fold_macro],
          " mean %.3f  std %.3f" % (np.mean(fold_macro), np.std(fold_macro)))

out = pd.DataFrame(results, columns=["model", "category", "support", "precision", "recall", "f1"])
out_path = os.path.join(PROCESSED, "baseline_opp115_results.csv")
out.to_csv(out_path, index=False)
pred_path = os.path.join(PROCESSED, "opp115_predictions.csv")
pd.concat(pred_frames).to_csv(pred_path, index=False)
print()
print("saved", out_path)
print("saved", pred_path)
