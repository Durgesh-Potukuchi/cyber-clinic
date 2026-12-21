from pathlib import Path
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
df = pd.read_csv(os.path.join(PROCESSED, "opp115_segments.csv"))
df = df[df["n_labels"] > 0].reset_index(drop=True)
CATEGORIES = list(df.columns[4:14])
print("training segments:", len(df))

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
)
model.fit(df["clean_text"].values, df[CATEGORIES].values)

path = os.path.join(PROCESSED, "final_model_opp115.joblib")
joblib.dump({"model": model, "categories": CATEGORIES}, path)
print("saved", path)
print("This model is trained on all labelled segments. Use it for the demo only, never to measure accuracy.")
