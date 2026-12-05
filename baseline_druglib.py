# I download the Druglib.com drug review dataset and run first aspect-level baselines for side effects and effectiveness
"""
First baselines for the drug-review aspect sentiment study.

What it does
  1. Downloads the UCI "Drug Review Dataset (Druglib.com)" (or uses a copy you already have).
  2. For two aspects, it predicts the patient's 5-level rating from the review text:
       - side effects   (text: sideEffectsReview -> label: sideEffects)
       - effectiveness  (text: benefitsReview    -> label: effectiveness)
  3. Compares a majority-class baseline with TF-IDF + logistic regression,
     on the dataset's own train/test split, and reports macro-F1 with a 95% bootstrap CI.
  4. Saves the numbers to results_druglib.json.

Run:  python baseline_druglib.py            (downloads the data)
      python baseline_druglib.py --data DIR (uses a folder that holds drugLibTrain_raw.tsv and drugLibTest_raw.tsv)
"""
import argparse, glob, io, json, os, sys, urllib.request, zipfile

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

URL = "https://archive.ics.uci.edu/static/public/461/drug+review+dataset+druglib+com.zip"
ASPECTS = {
    "side_effects": ("sideEffectsReview", "sideEffects"),
    "effectiveness": ("benefitsReview", "effectiveness"),
}


def get_data(folder):
    """I return the train and test tables, downloading and unzipping them if needed."""
    os.makedirs(folder, exist_ok=True)
    if not glob.glob(os.path.join(folder, "**", "drugLibTrain_raw.tsv"), recursive=True):
        print(f"Downloading {URL} ...")
        data = urllib.request.urlopen(URL, timeout=120).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
    tr = glob.glob(os.path.join(folder, "**", "drugLibTrain_raw.tsv"), recursive=True)
    te = glob.glob(os.path.join(folder, "**", "drugLibTest_raw.tsv"), recursive=True)
    if not tr or not te:
        sys.exit("Could not find drugLibTrain_raw.tsv / drugLibTest_raw.tsv in " + folder)
    return pd.read_csv(tr[0], sep="\t"), pd.read_csv(te[0], sep="\t")


def bootstrap_f1(y_true, y_pred, n=2000, seed=0):
    """I estimate a 95% CI for macro-F1 by resampling test reviews."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def run(train, test):
    results = {}
    for aspect, (text_col, label_col) in ASPECTS.items():
        tr = train[[text_col, label_col]].dropna()
        te = test[[text_col, label_col]].dropna()
        X_tr, y_tr = tr[text_col].astype(str), tr[label_col].astype(str)
        X_te, y_te = te[text_col].astype(str), te[label_col].astype(str)
        print(f"\n=== Aspect: {aspect}  (train {len(tr)}, test {len(te)}) ===")
        print("Label counts (test):", y_te.value_counts().to_dict())
        models = {
            "majority": DummyClassifier(strategy="most_frequent"),
            "tfidf_logreg": make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            ),
        }
        results[aspect] = {"n_train": len(tr), "n_test": len(te)}
        for name, model in models.items():
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            f1 = f1_score(y_te, pred, average="macro", zero_division=0)
            lo, hi = bootstrap_f1(y_te, pred)
            results[aspect][name] = {"macro_f1": round(f1, 4), "ci95": [round(lo, 4), round(hi, 4)]}
            print(f"{name:14s} macro-F1 = {f1:.3f}  (95% CI {lo:.3f}-{hi:.3f})")
            if name == "tfidf_logreg":
                print(classification_report(y_te, pred, zero_division=0))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="druglib_data", help="folder for the dataset")
    ap.add_argument("--out", default="results_druglib.json")
    args = ap.parse_args()
    train, test = get_data(args.data)
    res = run(train, test)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results to {args.out}")
