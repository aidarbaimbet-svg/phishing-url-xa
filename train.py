"""Обучение Random Forest на наборе URL с дедупликацией и разбиением по доменам.

Пример (Kaggle "Phishing Site URLs", колонки URL и Label со значениями good/bad):
    python train.py --csv phishing_site_urls.csv --url-col URL --label-col Label --phish-label bad
Пример (PhiUSIIL, колонки URL и label; проверьте в описании набора, какое значение = фишинг):
    python train.py --csv PhiUSIIL_Phishing_URL_Dataset.csv --url-col URL --label-col label --phish-label 0
"""
import argparse
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import GroupShuffleSplit

from features import extract, get_host

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--url-col", default="URL")
ap.add_argument("--label-col", default="Label")
ap.add_argument("--phish-label", required=True, help="значение в колонке меток, означающее ФИШИНГ")
ap.add_argument("--max-rows", type=int, default=0, help="для быстрой пробы: взять N случайных строк")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

df = pd.read_csv(a.csv, usecols=[a.url_col, a.label_col]).dropna()
df.columns = ["url", "label_raw"]
print("Строк в файле:", len(df))
print("Значения меток (проверьте, что phish-label указан верно):")
print(df["label_raw"].astype(str).value_counts().to_string())

df = df.drop_duplicates(subset="url")
print("После удаления точных дубликатов URL:", len(df))
df["y"] = (df["label_raw"].astype(str) == str(a.phish_label)).astype(int)
if a.max_rows and len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=a.seed)

t0 = time.time()
X = pd.DataFrame([extract(u) for u in df["url"]])
y = df["y"].to_numpy()
groups = df["url"].map(get_host).to_numpy()
print(f"Признаков: {X.shape[1]}, время извлечения: {time.time()-t0:.1f} с")

# URL одного домена попадают только в одну часть выборки
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed)
tr, te = next(gss.split(X, y, groups))
print(f"Train: {len(tr)}, test: {len(te)}, общих доменов: {len(set(groups[tr]) & set(groups[te]))}")

model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=a.seed, class_weight="balanced")
model.fit(X.iloc[tr], y[tr])
t0 = time.time()
proba = model.predict_proba(X.iloc[te])[:, 1]
ms = (time.time() - t0) / len(te) * 1000
pred = (proba >= 0.5).astype(int)

metrics = {
    "dataset": a.csv, "n_train": int(len(tr)), "n_test": int(len(te)),
    "accuracy": accuracy_score(y[te], pred),
    "precision": precision_score(y[te], pred, zero_division=0),
    "recall": recall_score(y[te], pred, zero_division=0),
    "f1": f1_score(y[te], pred, zero_division=0),
    "roc_auc": roc_auc_score(y[te], proba),
    "ms_per_url_predict": ms,
}
print(json.dumps(metrics, indent=2, ensure_ascii=False))
json.dump(metrics, open("metrics.json", "w"), indent=2, ensure_ascii=False)

ConfusionMatrixDisplay(confusion_matrix(y[te], pred), display_labels=["легитимный", "фишинг"]).plot(cmap="Blues")
plt.title("Матрица ошибок (тест)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
imp.tail(10).plot.barh(color="#FF5C39")
plt.title("Топ-10 признаков (важность Random Forest)")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()

joblib.dump({"model": model, "columns": list(X.columns), "metrics": metrics}, "model.joblib")
X.iloc[te].sample(min(300, len(te)), random_state=a.seed).to_csv("background_sample.csv", index=False)
print("Сохранено: model.joblib, metrics.json, confusion_matrix.png, feature_importance.png")
try:
    import shap
    sv = shap.TreeExplainer(model).shap_values(X.iloc[te].sample(min(500, len(te)), random_state=a.seed))
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    shap.summary_plot(sv, X.iloc[te].sample(min(500, len(te)), random_state=a.seed), show=False)
    plt.tight_layout(); plt.savefig("shap_summary.png", dpi=150); plt.close()
    print("Сохранено: shap_summary.png")
except ImportError:
    print("shap не установлен: pip install shap — и запустите ещё раз для shap_summary.png")
