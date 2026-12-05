# Knowledge-Graph-Enhanced Aspect-Based Sentiment Analysis of Patient Drug Reviews

Research code for studying whether knowledge-graph context from SNOMED CT improves aspect-based sentiment analysis of patient drug reviews.

## Status
Early stage. Current step: baselines on the Drug Review Dataset (Druglib.com).

## Baseline results (Druglib.com, 5-level ratings, official train/test split)

| Aspect | Model | Macro-F1 (95% CI) | QWK | MAE |
|---|---|---|---|---|
| Side effects | Majority | 0.098 | 0.000 | 0.953 |
| Side effects | TF-IDF + logistic regression | 0.538 (0.506-0.570) | 0.709 | 0.556 |
| Side effects | Bio_ClinicalBERT frozen + logistic regression | 0.506 (0.475-0.539) | 0.684 | 0.608 |
| Effectiveness | Majority | 0.114 | 0.000 | 1.127 |
| Effectiveness | TF-IDF + logistic regression | 0.439 (0.404-0.473) | 0.516 | 0.767 |
| Effectiveness | Bio_ClinicalBERT frozen + logistic regression | 0.376 (0.344-0.409) | 0.443 | 0.921 |

QWK = quadratic weighted kappa (higher is better). MAE = mean absolute error in rating levels (lower is better).

## How to run

    python -m venv .venv
    source .venv/Scripts/activate
    pip install pandas scikit-learn torch transformers
    python baseline_druglib.py
    python bert_baseline.py

The script downloads the dataset from the UCI Machine Learning Repository. The data are not included in this repository.

## Data
Drug Review Dataset (Druglib.com), Grasser et al., 2018, UCI Machine Learning Repository.

## Author
Juliet Chinenye Duru (ORCID 0009-0002-0530-8082)

## Licence
MIT
