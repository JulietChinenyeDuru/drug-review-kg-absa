# Knowledge-Graph-Enhanced Aspect-Based Sentiment Analysis of Patient Drug Reviews

Research code for studying whether knowledge-graph context from SNOMED CT improves aspect-based sentiment analysis of patient drug reviews.

## Status
Early stage. Current step: baselines on the Drug Review Dataset (Druglib.com).

## First baseline results (Druglib.com, 5-level ratings, official train/test split)

| Aspect | Train / test | Majority macro-F1 | TF-IDF + logistic regression macro-F1 (95% CI) |
|---|---|---|---|
| Side-effect severity | 3,032 / 1,013 | 0.098 | 0.538 (0.506-0.570) |
| Effectiveness | 3,089 / 1,031 | 0.114 | 0.439 (0.404-0.473) |

## How to run

    python -m venv .venv
    source .venv/Scripts/activate
    pip install pandas scikit-learn
    python baseline_druglib.py

The script downloads the dataset from the UCI Machine Learning Repository. The data are not included in this repository.

## Data
Drug Review Dataset (Druglib.com), Grasser et al., 2018, UCI Machine Learning Repository.

## Author
Juliet Chinenye Duru (ORCID 0009-0002-0530-8082)

## Licence
MIT
