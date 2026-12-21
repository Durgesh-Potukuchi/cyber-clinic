from pathlib import Path
import pandas as pd

PATH = str(Path(__file__).resolve().parent.parent / "Data" / "raw" / "ec-darkpattern" / "dataset" / "dataset.tsv")
def load_ec():
    # the file has Windows line endings and a few texts with line breaks inside quotes,
    # so it is read with the normal quoting rules
    df = pd.read_csv(PATH, sep="\t", encoding="utf-8", dtype=str, keep_default_na=False)

    breaks = df["text"].str.contains("\n|\r").sum()
    df["text"] = df["text"].apply(lambda t: " ".join(t.split()))
    print("texts with line breaks fixed:", breaks)

    ok = df["label"].isin(["0", "1"])
    if not ok.all():
        print("rows with a label that is not 0 or 1 (dropped):", (~ok).sum())
        print(df[~ok].head(10).to_string())
    df = df[ok].copy()
    df["label"] = df["label"].astype(int)

    empty = df["text"] == ""
    if empty.any():
        print("rows with empty text (dropped):", empty.sum())
    df = df[~empty].reset_index(drop=True)
    return df
