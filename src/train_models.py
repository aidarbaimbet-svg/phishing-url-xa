"""Сравнение нескольких моделей (по умолчанию Random Forest, XGBoost, LightGBM) на одном и том же разбиении.

Пример (объединённый набор, с кросс-тестом между источниками):
    python train_models.py --csv combined.csv --url-col URL --label-col Label --phish-label bad --source-col source
Подбор гиперпараметров (дольше, но модели «настроены», а не взяты по умолчанию):
    python train_models.py --csv combined.csv --url-col URL --label-col Label --phish-label bad --source-col source --tune

Результаты в папке results/: comparison.csv, metrics_all.json, roc_curves.png, confusion_matrices.png,
shap_summary_<модель>.png, shap_importance.csv, shap_model_agreement.json, metrics_cross.json,
model.joblib (лучшая по F1, для app.py) и models.joblib (все модели).
"""
import argparse
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV

from features import extract, get_host

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--url-col", default="URL")
ap.add_argument("--label-col", default="Label")
ap.add_argument("--phish-label", required=True)
ap.add_argument("--source-col", default="")
ap.add_argument("--models", default="rf,xgb,lgbm", help="через запятую: rf, xgb, lgbm (а также et, hgb)")
ap.add_argument("--max-rows", type=int, default=0)
ap.add_argument("--tune", action="store_true", help="подбор гиперпараметров (RandomizedSearchCV, GroupKFold по доменам)")
ap.add_argument("--tune-iter", type=int, default=12)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def make_models(seed, pos_weight):
    m = {"rf": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed),
         "et": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed),
         "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)}
    try:
        from xgboost import XGBClassifier
        m["xgb"] = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                 eval_metric="logloss", scale_pos_weight=pos_weight, n_jobs=-1, random_state=seed)
    except ImportError:
        print("xgboost не установлен: !pip install xgboost")
    try:
        from lightgbm import LGBMClassifier
        m["lgbm"] = LGBMClassifier(n_estimators=400, learning_rate=0.1, num_leaves=63, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, class_weight="balanced", n_jobs=-1, random_state=seed, verbose=-1)
    except ImportError:
        print("lightgbm не установлен: !pip install lightgbm")
    return m


PARAMS = {
    "rf": {"n_estimators": [200, 300, 500], "max_depth": [None, 15, 25], "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.5]},
    "et": {"n_estimators": [200, 300, 500], "max_depth": [None, 15, 25], "min_samples_leaf": [1, 2, 4]},
    "hgb": {"learning_rate": [0.05, 0.1, 0.2], "max_leaf_nodes": [31, 63], "max_iter": [100, 200, 300]},
    "xgb": {"n_estimators": [200, 400, 600], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.7, 0.9], "colsample_bytree": [0.7, 0.9]},
    "lgbm": {"n_estimators": [200, 400, 600], "num_leaves": [31, 63, 127], "learning_rate": [0.05, 0.1, 0.2],
             "subsample": [0.7, 0.9], "colsample_bytree": [0.7, 0.9], "min_child_samples": [10, 20, 40]},
}


def score(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0), "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba)}


# ---------- данные ----------
cols = [a.url_col, a.label_col] + ([a.source_col] if a.source_col else [])
df = pd.read_csv(a.csv, usecols=cols).dropna()
df.columns = ["url", "label_raw"] + (["source"] if a.source_col else [])
print("Строк в файле:", len(df))
df = df.drop_duplicates(subset="url")
print("После удаления точных дубликатов:", len(df))
df["y"] = (df["label_raw"].astype(str) == str(a.phish_label)).astype(int)
if a.max_rows and len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=a.seed)
df = df.reset_index(drop=True)
X = pd.DataFrame([extract(u) for u in df["url"]])
y = df["y"].to_numpy()
groups = df["url"].map(get_host).to_numpy()
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed).split(X, y, groups))
print(f"Признаков: {X.shape[1]}; train {len(tr)}, test {len(te)}; общих доменов: {len(set(groups[tr]) & set(groups[te]))}")

# ---------- обучение ----------
pos_weight = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
available = make_models(a.seed, pos_weight)
names = [n.strip() for n in a.models.split(",") if n.strip() in available]
if len(names) < 3:
    print("ВНИМАНИЕ: меньше трёх моделей:", names)
fitted, results, probas = {}, {}, {}
for n in names:
    est = available[n]
    t0 = time.time()
    if a.tune and n in PARAMS:
        rs = RandomizedSearchCV(est, PARAMS[n], n_iter=a.tune_iter, scoring="f1", cv=GroupKFold(n_splits=3),
                                random_state=a.seed, n_jobs=1)
        rs.fit(X.iloc[tr], y[tr], groups=groups[tr])
        est = rs.best_estimator_
        print(f"[{n}] лучшие параметры: {rs.best_params_} (CV F1 {rs.best_score_:.4f})")
        best_params = rs.best_params_
    else:
        est.fit(X.iloc[tr], y[tr])
        best_params = {}
    train_s = time.time() - t0
    t0 = time.time()
    p = est.predict_proba(X.iloc[te])[:, 1]
    ms = (time.time() - t0) / len(te) * 1000
    r = score(y[te], p)
    r.update({"model": n, "train_seconds": round(train_s, 1), "ms_per_url_predict": ms, "tuned_params": {k: str(v) for k, v in best_params.items()},
              "n_train": int(len(tr)), "n_test": int(len(te))})
    fitted[n], results[n], probas[n] = est, r, p
    print(f"[{n}] acc {r['accuracy']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}  F1 {r['f1']:.4f}  AUC {r['roc_auc']:.4f}  ({train_s:.0f} с)")

pd.DataFrame(results.values())[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "train_seconds", "ms_per_url_predict"]].to_csv(
    f"{a.out}/comparison.csv", index=False)
json.dump(results, open(f"{a.out}/metrics_all.json", "w"), indent=2, ensure_ascii=False)

# ---------- графики ----------
plt.figure(figsize=(6, 5))
for n in names:
    fpr, tpr, _ = roc_curve(y[te], probas[n])
    plt.plot(fpr, tpr, label=f"{n} (AUC {results[n]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC-кривые (тест)"); plt.legend()
plt.tight_layout(); plt.savefig(f"{a.out}/roc_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
for ax, n in zip(np.atleast_1d(axes), names):
    ConfusionMatrixDisplay(confusion_matrix(y[te], (probas[n] >= 0.5).astype(int)),
                           display_labels=["легитимный", "фишинг"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(n)
plt.tight_layout(); plt.savefig(f"{a.out}/confusion_matrices.png", dpi=150); plt.close()

# ---------- SHAP и согласованность между моделями ----------
imps = {}
try:
    import shap
    Xs = X.iloc[te].sample(min(300, len(te)), random_state=a.seed)
    for n in names:
        try:
            sv = shap.TreeExplainer(fitted[n]).shap_values(Xs)
            sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
            imps[n] = pd.Series(np.abs(sv).mean(axis=0), index=X.columns)
            shap.summary_plot(sv, Xs, show=False)
            plt.title(f"SHAP: {n}")
            plt.tight_layout(); plt.savefig(f"{a.out}/shap_summary_{n}.png", dpi=150); plt.close()
        except Exception as e:
            print(f"[{n}] SHAP пропущен: {type(e).__name__}: {str(e)[:80]}")
except ImportError:
    print("shap не установлен: !pip install shap")
if imps:
    imp_df = pd.DataFrame(imps)
    imp_df.to_csv(f"{a.out}/shap_importance.csv")
    agree = {}
    ks = list(imps)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            ti, tj = set(imps[ks[i]].nlargest(10).index), set(imps[ks[j]].nlargest(10).index)
            agree[f"{ks[i]} vs {ks[j]}"] = {"spearman": float(imps[ks[i]].corr(imps[ks[j]], method="spearman")),
                                             "top10_overlap": len(ti & tj)}
    json.dump(agree, open(f"{a.out}/shap_model_agreement.json", "w"), indent=2)
    print("Согласованность SHAP между моделями:", json.dumps(agree))

# ---------- кросс-тест между источниками ----------
if a.source_col:
    src = df["source"].astype(str).str.split(":").str[0].to_numpy()
    cross = {}
    for n in names:
        for s_tr in sorted(set(src)):
            for s_te in sorted(set(src)):
                if s_tr == s_te:
                    continue
                m_tr = src == s_tr
                m_te = (src == s_te) & ~pd.Series(groups).isin(set(groups[m_tr])).to_numpy()
                if len(set(y[m_tr])) < 2 or len(set(y[m_te])) < 2:
                    continue
                mdl = clone(fitted[n]).fit(X[m_tr], y[m_tr])
                r = score(y[m_te], mdl.predict_proba(X[m_te])[:, 1])
                r.update({"n_train": int(m_tr.sum()), "n_test": int(m_te.sum())})
                cross[f"{n}: train={s_tr} -> test={s_te}"] = r
    json.dump(cross, open(f"{a.out}/metrics_cross.json", "w"), indent=2, ensure_ascii=False)
    print("Кросс-тест между источниками:")
    for k, v in cross.items():
        print(f"  {k}: F1 {v['f1']:.3f}, AUC {v['roc_auc']:.3f}  (train {v['n_train']}, test {v['n_test']})")

# ---------- сохранение ----------
best = max(results, key=lambda k: results[k]["f1"])
print("Лучшая по F1:", best)
joblib.dump({"model": fitted[best], "columns": list(X.columns), "metrics": results[best]}, f"{a.out}/model.joblib")
joblib.dump({"models": fitted, "columns": list(X.columns), "metrics": results}, f"{a.out}/models.joblib")
X.iloc[te].sample(min(300, len(te)), random_state=a.seed).to_csv(f"{a.out}/background_sample.csv", index=False)
print(f"Готово. Файлы в папке {a.out}/. Для app.py скопируйте {a.out}/model.joblib рядом с app.py.")
