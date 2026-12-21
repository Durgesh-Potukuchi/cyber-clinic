from pathlib import Path
import os
import re
import pandas as pd

PROCESSED = str(Path(__file__).resolve().parent.parent / "Data" / "processed")
MODEL = "LogReg"

errors = pd.read_csv(os.path.join(PROCESSED, "errors_opp115_Data_Retention.csv"))
missed = errors[errors["error"] == "missed"].copy()
pred = pd.read_csv(os.path.join(PROCESSED, "opp115_predictions.csv"))
pred = pred[pred["model"] == MODEL]

true_cols = [c for c in pred.columns if c.startswith("true_") and c != "true_Data Retention"]
pred_cols = [c for c in pred.columns if c.startswith("pred_")]
missed = missed.merge(pred, on=["policy", "segment_id", "fold"], how="left")

CUES = re.compile(r"\b(keep|kept|retain|retains|retained|retention|stor(e|es|ed|age)|delete[ds]?|deletion|erase[ds]?|"
                  r"periods?|days?|months?|years?|as long as|until|indefinitely|archiv\w+|back-?ups?|purge[ds]?)\b", re.I)


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


rows = []
for i, row in enumerate(missed.to_dict("records"), start=1):
    text = row["clean_text"]
    cue_sentences = [s for s in sentences(text) if CUES.search(s)]
    also = [c[5:] for c in true_cols if row[c] == 1]
    guess = [c[5:] for c in pred_cols if row[c] == 1]

    # a first guess to speed up reading. It must be checked by hand.
    if len(cue_sentences) == 0:
        suggested = "B"
    elif len(text) >= 500 and len(cue_sentences) <= 2:
        suggested = "A"
    else:
        suggested = "C"

    rows.append({
        "review_id": i,
        "policy": row["policy"],
        "segment_id": row["segment_id"],
        "length": len(text),
        "also_labelled": "; ".join(also),
        "model_predicted": "; ".join(guess),
        "cue_sentence": cue_sentences[0][:300] if cue_sentences else "",
        "suggested_group": suggested,
        "group": "",
        "note": "",
        "clean_text": text,
    })

out = pd.DataFrame(rows)
path = os.path.join(PROCESSED, "retention_review.csv")
if os.path.exists(path):
    print("retention_review.csv already exists. Not overwritten, so your work is safe.")
    print("Delete or rename it first if you want a fresh file.")
else:
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("saved", path)
    print("missed segments:", len(out))
    print("suggested groups:", dict(out["suggested_group"].value_counts()))
