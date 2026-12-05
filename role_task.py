# I classify each CADEC condition mention as adverse reaction, disease, symptom or finding, and report how well baselines do on rare versus frequent SNOMED CT concepts
"""
Concept-role task on CADEC v2 (needs data/cadec_mentions.csv from cadec_reader.py).

Task: for every non-drug mention, predict its role in the review:
      ADR (adverse drug reaction) / Disease / Symptom / Finding.
Input: the mention, marked inside its surrounding text (+/- --window characters).

Evaluation: 5-fold cross-validation grouped by review (no review is in both train and test).
For each test mention we also record how often its SNOMED CT concept appeared in the TRAINING folds:
      unseen (0) / rare (1-4) / frequent (5+)
and report macro-F1 in each group. This is the rare-concept question the knowledge graph should help with.

Models:
  majority        always the most common role
  concept_memory  the most common role of the same SNOMED CT concept in training; falls back to majority if unseen
  tfidf_logreg    TF-IDF on the marked mention + context, logistic regression
  bert_embed      (optional, --bert) frozen clinical BERT embeddings of the marked text + logistic regression

Run:  python role_task.py
      python role_task.py --bert          (slower: about 20-40 minutes on a laptop CPU)
Outputs: results_role.json (scores only, safe to share)
"""
import argparse, collections, json, os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

ROLES = ["ADR", "Disease", "Symptom", "Finding"]
BUCKETS = ["unseen", "rare_1_4", "frequent_5plus"]


def load(mentions_csv, text_dir, window):
    """I load non-drug mentions and wrap each in its context, marking the mention with [M] ... [/M]."""
    df = pd.read_csv(mentions_csv, dtype=str).fillna("")
    df = df[df["type"].isin(ROLES)].reset_index(drop=True)
    texts = {}
    marked = []
    for _, r in df.iterrows():
        if r.doc_id not in texts:
            texts[r.doc_id] = open(os.path.join(text_dir, r.doc_id + ".txt"), encoding="utf-8", errors="replace").read()
        t = texts[r.doc_id]
        nums = [int(x) for part in r.spans.split(";") for x in part.split()]
        s, e = min(nums), max(nums)
        marked.append(t[max(0, s - window):s] + " [M] " + t[s:e] + " [/M] " + t[e:e + window])
    df["marked"] = marked
    df["concept"] = df["sct_codes"].str.split(";").str[0].replace({"CONCEPT_LESS": ""})
    return df


def bucket_for(train_counts, concept):
    n = train_counts.get(concept, 0) if concept else 0
    return "unseen" if n == 0 else ("rare_1_4" if n <= 4 else "frequent_5plus")


def embed_all(texts, model_name, max_len=128, batch_size=32):
    """I embed every marked mention once with a frozen BERT (mean pooling) so all folds can reuse it."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(list(texts[i:i + batch_size]), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy())
            if (i // batch_size) % 40 == 0:
                print(f"    embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mentions", default="data/cadec_mentions.csv")
    ap.add_argument("--text-dir", default="data/cadec/data/v2/cadec/text")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bert", action="store_true")
    ap.add_argument("--model", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--out", default="results_role.json")
    args = ap.parse_args()

    df = load(args.mentions, args.text_dir, args.window)
    print(f"Mentions: {len(df)}  roles: {dict(collections.Counter(df['type']))}")
    y, groups = df["type"].values, df["doc_id"].values
    emb = embed_all(df["marked"].tolist(), args.model) if args.bert else None

    preds = {m: np.empty(len(df), dtype=object) for m in ["majority", "concept_memory", "tfidf_logreg"] + (["bert_embed"] if args.bert else [])}
    bucket = np.empty(len(df), dtype=object)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.folds).split(df, y, groups)):
        majority = collections.Counter(y[tr]).most_common(1)[0][0]
        train_counts = collections.Counter(c for c in df["concept"].values[tr] if c)
        role_by_concept = {}
        for c, r in zip(df["concept"].values[tr], y[tr]):
            if c:
                role_by_concept.setdefault(c, collections.Counter())[r] += 1
        for i in te:
            c = df["concept"].values[i]
            bucket[i] = bucket_for(train_counts, c)
            preds["majority"][i] = majority
            preds["concept_memory"][i] = role_by_concept[c].most_common(1)[0][0] if c in role_by_concept else majority
        tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
        tfidf.fit(df["marked"].values[tr], y[tr])
        preds["tfidf_logreg"][te] = tfidf.predict(df["marked"].values[te])
        if args.bert:
            clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(emb[tr], y[tr])
            preds["bert_embed"][te] = clf.predict(emb[te])
        print(f"  fold {k + 1}/{args.folds} done")

    results = {"n_mentions": len(df), "roles": dict(collections.Counter(y)),
               "test_bucket_sizes": dict(collections.Counter(bucket)), "window": args.window, "models": {}}
    print(f"\nTest mentions by how often their concept was seen in training: {results['test_bucket_sizes']}")
    print(f"{'model':16s} {'overall':>8s} " + " ".join(f"{b:>15s}" for b in BUCKETS) + "   per-role F1 (ADR/Disease/Symptom/Finding)")
    for name, p in preds.items():
        overall = f1_score(y, p, labels=ROLES, average="macro", zero_division=0)
        by_bucket = {b: (f1_score(y[bucket == b], p[bucket == b], labels=ROLES, average="macro", zero_division=0)
                         if (bucket == b).any() else None) for b in BUCKETS}
        per_role = f1_score(y, p, labels=ROLES, average=None, zero_division=0)
        results["models"][name] = {"macro_f1": round(overall, 4),
                                   "macro_f1_by_bucket": {b: (round(v, 4) if v is not None else None) for b, v in by_bucket.items()},
                                   "f1_per_role": {r: round(float(v), 4) for r, v in zip(ROLES, per_role)}}
        print(f"{name:16s} {overall:8.3f} " + " ".join(f"{(v if v is not None else float('nan')):15.3f}" for v in by_bucket.values())
              + "   " + "/".join(f"{v:.2f}" for v in per_role))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
