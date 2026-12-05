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

## CADEC corpus statistics (v2)

| | Count |
|---|---|
| Reviews | 1,250 |
| Annotated mentions | 9,111 (ADR 6,318; Drug 1,800; Finding 435; Disease 283; Symptom 275) |
| Mentions linked to SNOMED CT | 8,663 |
| Distinct SNOMED CT concepts | 1,045 (804 in ADRs) |
| Concepts seen once / 2-4 times / 5+ times | 439 (42%) / 319 (31%) / 287 (27%) |

Most concepts are rare, which motivates using the SNOMED CT hierarchy to help with concepts seen few times in training.
CADEC is not redistributed here; download it from the CSIRO Data Access Portal and run cadec_reader.py.

## Concept-role task on CADEC (5-fold CV grouped by review)

Predict whether each condition mention is an adverse drug reaction (ADR), Disease, Symptom or Finding.
Macro-F1 overall and by how often the mention's SNOMED CT concept appeared in training
(test mentions: unseen 819, rare 1-4 times 1,023, frequent 5+ times 5,469).

| Model | Overall | Unseen | Rare (1-4) | Frequent (5+) | F1 ADR / Disease / Symptom / Finding |
|---|---|---|---|---|---|
| Majority | 0.232 | 0.221 | 0.228 | 0.234 | 0.93 / 0.00 / 0.00 / 0.00 |
| Concept memory | 0.436 | 0.221 | 0.492 | 0.463 | 0.94 / 0.41 / 0.08 / 0.31 |
| TF-IDF + context | 0.466 | 0.411 | 0.394 | 0.494 | 0.91 / 0.25 / 0.39 / 0.31 |
| Bio_ClinicalBERT frozen + logistic regression | 0.461 | 0.441 | 0.407 | 0.469 | 0.88 / 0.28 / 0.40 / 0.29 |

No baseline does well on unseen or rare concepts. The next step tests whether SNOMED CT hierarchy (knowledge graph) features close this gap.

## How to run

    python -m venv .venv
    source .venv/Scripts/activate
    pip install pandas scikit-learn torch transformers
    python baseline_druglib.py
    python bert_baseline.py
    python cadec_reader.py
    python role_task.py --bert

The script downloads the dataset from the UCI Machine Learning Repository. The data are not included in this repository.

## Data
Drug Review Dataset (Druglib.com), Grasser et al., 2018, UCI Machine Learning Repository.
- CADEC: Karimi S, Metke Jimenez A, Kemp M, Wang C (2015). CADEC. v3. CSIRO. https://doi.org/10.4225/08/570FB102BDAD2

## Author
Juliet Chinenye Duru (ORCID 0009-0002-0530-8082)

## Licence
MIT
