# I compare TF-IDF and clinical BERT baselines on Druglib reviews and report macro-F1 plus ordinal metrics (quadratic weighted kappa and mean absolute error)
"""
Second baseline step for the drug-review aspect sentiment study.

Models (same official train/test split as baseline_druglib.py):
  - majority          : always predicts the most common label
  - tfidf_logreg      : TF-IDF word n-grams + logistic regression
  - bert_embed_logreg : frozen clinical BERT sentence embeddings + logistic regression
                        (runs on a normal laptop CPU; no GPU needed)

Metrics, because the 5 labels are ORDERED (e.g. No < Mild < Moderate < Severe < Extremely severe):
  - macro-F1 with 95% bootstrap CI
  - quadratic weighted kappa (QWK): agreement that penalises far-off mistakes more
  - mean absolute error (MAE) in label steps (0 = perfect, 4 = worst)

Run:  python bert_baseline.py
      python bert_baseline.py --model emilyalsentzer/Bio_ClinicalBERT --max-len 128
Needs: pip install pandas scikit-learn torch transformers
Uses the data folder created by baseline_druglib.py (downloads it if missing).
"""
import argparse, json, time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.pipeline import make_pipeline

from baseline_druglib import ASPECTS, bootstrap_f1, get_data

ORDER = {
    "side_effects": ["No Side Effects", "Mild Side Effects", "Moderate Side Effects",
                     "Severe Side Effects", "Extremely Severe Side Effects"],
    "effectiveness": ["Ineffective", "Marginally Effective", "Moderately Effective",
                      "Considerably Effective", "Highly Effective"],
}


def ordinal_scores(aspect, y_true, y_pred):
    """I turn labels into ranks 0-4 and compute QWK and MAE."""
    rank = {lab: i for i, lab in enumerate(ORDER[aspect])}
    t = np.array([rank[y] for y in y_true]); p = np.array([rank[y] for y in y_pred])
    return float(cohen_kappa_score(t, p, weights="quadratic")), float(mean_absolute_error(t, p))


def embed(texts, model_name, max_len, batch_size=32):
    """I encode texts with a frozen BERT model, averaging token vectors (mean pooling)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(list(texts[i:i + batch_size]), padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy())
            if (i // batch_size) % 20 == 0:
                print(f"    embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.vstack(out)


def evaluate(aspect, name, y_te, pred, results):
    f1 = f1_score(y_te, pred, average="macro", zero_division=0)
    lo, hi = bootstrap_f1(y_te, pred)
    qwk, mae = ordinal_scores(aspect, y_te, pred)
    results[aspect][name] = {"macro_f1": round(f1, 4), "ci95": [round(lo, 4), round(hi, 4)],
                             "qwk": round(qwk, 4), "mae": round(mae, 4)}
    print(f"  {name:18s} macro-F1 {f1:.3f} ({lo:.3f}-{hi:.3f})   QWK {qwk:.3f}   MAE {mae:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="druglib_data")
    ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--skip-bert", action="store_true", help="only run the fast models")
    ap.add_argument("--out", default="results_bert.json")
    args = ap.parse_args()

    train, test = get_data(args.data)
    results = {"model": args.model, "max_len": args.max_len}
    for aspect, (text_col, label_col) in ASPECTS.items():
        tr = train[[text_col, label_col]].dropna(); te = test[[text_col, label_col]].dropna()
        X_tr, y_tr = tr[text_col].astype(str).values, tr[label_col].astype(str).values
        X_te, y_te = te[text_col].astype(str).values, te[label_col].astype(str).values
        print(f"\n=== {aspect}: train {len(tr)}, test {len(te)} ===")
        results[aspect] = {}
        for name, model in {
            "majority": DummyClassifier(strategy="most_frequent"),
            "tfidf_logreg": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                          LogisticRegression(max_iter=2000, class_weight="balanced")),
        }.items():
            model.fit(X_tr, y_tr)
            evaluate(aspect, name, y_te, model.predict(X_te), results)
        if not args.skip_bert:
            t0 = time.time()
            print(f"  encoding with {args.model} (first run downloads it, about 400 MB) ...")
            E_tr = embed(X_tr, args.model, args.max_len); E_te = embed(X_te, args.model, args.max_len)
            clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(E_tr, y_tr)
            evaluate(aspect, "bert_embed_logreg", y_te, clf.predict(E_te), results)
            print(f"  (BERT step took {time.time() - t0:.0f} s)")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
