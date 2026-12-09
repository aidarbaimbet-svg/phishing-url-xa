# Phishing URL detection with explainable machine learning

Diploma project (AITU, 2026-2027): a system that classifies a URL as phishing or legitimate **without opening the site** and explains each decision with SHAP.

Team: Aruzhan Balgabai, Aidana Shertay, Aidar Baimbet. Supervisor: Dinara Akimova.

## How it works
Web interface → URL parsing → the same 26 lexical features as in training → saved model → prediction. The SHAP module explains the decision for this URL, and the interface shows the verdict, probability and a SHAP chart. See `docs/fig_architecture.png`.

## Repository structure
```
src/      features.py, build_combined.py, collect_own.py, train_models.py, app.py
data/     own_urls.csv (our 5,000 URLs), DATA.md (data card)
results/  metrics_all.json, metrics_cross.json, comparison.csv, shap_model_agreement.json, plots
model/    model.joblib (Random Forest used by the demo)
docs/     architecture, pipeline, use case, sequence and IDEF0 diagrams (+ sources)
```

## Quick start (demo)
```
pip install -r requirements.txt
streamlit run src/app.py
```
The app looks for `model/model.joblib`.

## Reproduce the results
1. Download URL-Phish (see `data/DATA.md`) as `Dataset.csv` (columns `url`, `label`; label 1 = phishing).
2. Build the combined set:
```
python src/build_combined.py --new-csv Dataset.csv --new-name urlphish --new-url-col url --new-label-col label --new-phish-value 1 --new-n 12000 --new-balanced --own data/own_urls.csv --out combined.csv
```
3. Train and tune Random Forest, XGBoost and LightGBM, run the cross-source test and SHAP:
```
python src/train_models.py --csv combined.csv --url-col URL --label-col Label --phish-label bad --source-col source --tune
```

## Results (test set: 3,161 URLs, split by domain)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.882 | 0.896 | 0.854 | 0.874 | 0.952 |
| XGBoost | 0.876 | 0.901 | 0.835 | 0.867 | 0.952 |
| LightGBM | 0.867 | 0.881 | 0.838 | 0.859 | 0.943 |

Cross-source test (train on one source, test on the other): F1 0.60 to 0.73. SHAP rankings of the three models agree (Spearman 0.96 to 0.98).
These are first results; planned: more seeds, feature extension, SHAP stability across datasets, comprehension test with users.

## Data and safety
`data/own_urls.csv` contains live phishing URLs: do not open them. The prototype never opens a URL, it analyses only the address string. URL-Phish is CC BY 4.0 (not included here).
