# Phishing URL detection with explainable machine learning

Diploma project (Astana IT University, School of Cybersecurity, 2026-2027): a system that classifies a URL as phishing or legitimate **without opening the site** and explains each decision with SHAP.

**Team:** Aruzhan Balgabai, Aidana Shertay, Aidar Baimbet. **Supervisor:** Dinara Akimova.

**Web version (runs in the browser, links are not sent anywhere):** https://aidaaaana.github.io/phishing-url-check/

## How it works
Web interface → URL parsing module → the same 26 lexical features as in training → saved model → prediction. The SHAP module explains the decision for this URL, and the interface shows the verdict, the probability and a SHAP chart. Only the address string is analysed; the website is never opened.

![Architecture](docs/fig_architecture.png)

## Data
The model is trained on an **integrated dataset of 16,990 URLs** from two sources:

| Source | URLs | Notes |
|---|---|---|
| URL-Phish (Mendeley Data, 2025, CC BY 4.0) | 11,990 | class-balanced sample; not stored here |
| Team-collected set (collected 2026-12-08) | 5,000 | 2,500 phishing (OpenPhish, Phishing.Database) + 2,500 legitimate (links from home pages of Tranco top sites) |

Duplicates and the `http(s)://` prefix are removed; the train/test split is made by domain (13,829 / 3,161). Details, how the legitimate links were checked and known limitations: [`data/DATA.md`](data/DATA.md).

![Pipeline](docs/fig_pipeline.png)

## Repository structure
```
src/      features.py, build_combined.py, collect_own.py, train_models.py
data/     own_urls.csv (team-collected 5,000 URLs), DATA.md (data card)
results/  metrics_all.json, metrics_cross.json, comparison.csv, shap_model_agreement.json, plots
model/    model.joblib (optional: trained Random Forest)
docs/     architecture, pipeline, use case, sequence and IDEF0 diagrams (+ sources)
```

## Demo
Try the web version: https://aidaaaana.github.io/phishing-url-check/ . Enter a URL to get the verdict, the probability of phishing and a SHAP explanation; a batch check of a list of URLs is also available.

## Reproduce the results
Install the dependencies first: `pip install -r requirements.txt`.

1. Download URL-Phish (see `data/DATA.md`) as `Dataset.csv` (columns `url`, `label`; label 1 = phishing).
2. Build the integrated dataset:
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
These are first results from one run with one random seed. The demo model (Random Forest, retrained locally with tuning, 500 trees) reaches F1 0.879.

## Plan
More seeds, feature extension, SHAP stability across datasets, comprehension test with users, final integration of the model into the web version.

## Data and safety
`data/own_urls.csv` contains live phishing URLs: **do not open them**. The prototype never opens a URL, it analyses only the address string. URL-Phish is CC BY 4.0 and is not included here.
