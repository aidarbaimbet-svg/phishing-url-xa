"""Объединяет старый датасет (Kaggle) с более новыми наборами в один файл combined.csv.

Источники (все, кроме --kaggle, необязательные; берите те, что скачали):
  --kaggle     phishing_site_urls.csv  (старый; колонки URL, Label: good/bad)
  --phiusiil   PhiUSIIL_Phishing_URL_Dataset.csv  (UCI, март 2024; колонки URL, label: 1 = легитимный, 0 = фишинг)
  --urlphish   URL-Phish (Mendeley Data, сентябрь 2025; колонки url, label: 0 = легитимный, 1 = фишинг)
  --own        own_urls.csv, собранный collect_own.py (декабрь 2026)

Примеры:
    # свежий датасет с Kaggle (2024+) + собранные нами URL:
    python build_combined.py --new-csv kaggle_new.csv --new-name kaggle2025 --new-url-col url \
        --new-label-col label --new-phish-value 1 --new-n 10000 --own own_urls.csv --out combined.csv
    # старый Kaggle + PhiUSIIL:
    python build_combined.py --kaggle phishing_site_urls.csv --kaggle-n 10000 \
        --phiusiil PhiUSIIL_Phishing_URL_Dataset.csv --phiusiil-n 10000 --out combined.csv

Метки в результате: Label = good / bad. Колонка source нужна для кросс-теста в train.py.
В Kaggle-наборе адреса без "http://", поэтому у остальных схема по умолчанию убирается (сохраняется
в колонке scheme): иначе модель научится различать источники по наличию "https://".
"""
import argparse
import re

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--kaggle", help="старый Kaggle-набор (необязательно, если берёте только новые)")
ap.add_argument("--kaggle-n", type=int, default=10000, help="не меньше 10000")
# любой другой CSV (например, свежий датасет с Kaggle 2024+):
ap.add_argument("--new-csv", action="append", default=[], help="путь к CSV; можно указать несколько раз")
ap.add_argument("--new-name", action="append", default=[], help="имя источника для каждого --new-csv, например kaggle2025")
ap.add_argument("--new-url-col", action="append", default=[], help="колонка с адресом для каждого --new-csv")
ap.add_argument("--new-label-col", action="append", default=[], help="колонка с меткой для каждого --new-csv")
ap.add_argument("--new-phish-value", action="append", default=[], help="значение метки, означающее ФИШИНГ, для каждого --new-csv")
ap.add_argument("--new-n", type=int, default=10000, help="сколько URL брать из каждого --new-csv")
ap.add_argument("--new-balanced", action="store_true", help="брать из --new-csv поровну фишинг/легитимные (если в наборе сильный перекос)")
ap.add_argument("--phiusiil")
ap.add_argument("--phiusiil-n", type=int, default=10000)
ap.add_argument("--urlphish")
ap.add_argument("--urlphish-n", type=int, default=10000, help="берётся поровну фишинг/легитимные (в наборе ~11% фишинга)")
ap.add_argument("--urlphish-url-col", default="url")
ap.add_argument("--urlphish-label-col", default="label")
ap.add_argument("--own")
ap.add_argument("--keep-scheme", action="store_true")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="combined.csv")
a = ap.parse_args()


def load(path, url_col, label_col, phish_value, name):
    d = pd.read_csv(path, usecols=lambda c: c in (url_col, label_col))
    missing = {url_col, label_col} - set(d.columns)
    if missing:
        cols = list(pd.read_csv(path, nrows=0).columns)
        raise SystemExit(f"{name}: нет колонок {sorted(missing)}. В файле есть: {cols}")
    d = d[[url_col, label_col]].dropna()
    d.columns = ["URL", "raw"]
    d["URL"] = d["URL"].astype(str)
    d["Label"] = (d["raw"].astype(str) == str(phish_value)).map({True: "bad", False: "good"})
    d = d.drop_duplicates(subset="URL")
    print(f"{name}: {len(d)} уникальных URL; фишинг {int((d['Label'] == 'bad').sum())}, легитимные {int((d['Label'] == 'good').sum())}")
    return d[["URL", "Label"]]


def sample(d, n, seed, balanced=False):
    if balanced:
        h = n // 2
        parts = [g.sample(min(len(g), h), random_state=seed) for _, g in d.groupby("Label")]
        return pd.concat(parts)
    return d.sample(n, random_state=seed) if len(d) > n else d


def scheme_split(d):  # схема убирается у всех, кроме старого Kaggle (там её нет)
    d = d.copy()
    d["scheme"] = d["URL"].str.extract(r"^(https?)://", flags=re.I)[0].str.lower()
    if not a.keep_scheme:
        d["URL"] = d["URL"].str.replace(r"^https?://", "", regex=True, flags=re.I)
    return d


parts = []
if a.kaggle:
    k = sample(load(a.kaggle, "URL", "Label", "bad", "Kaggle (старый)"), a.kaggle_n, a.seed)
    k["source"], k["scheme"] = "kaggle", ""
    parts.append(k)

n = len(a.new_csv)
if not (len(a.new_name) == len(a.new_url_col) == len(a.new_label_col) == len(a.new_phish_value) == n):
    raise SystemExit("для каждого --new-csv нужны --new-name, --new-url-col, --new-label-col и --new-phish-value")
for path, name, uc, lc, pv in zip(a.new_csv, a.new_name, a.new_url_col, a.new_label_col, a.new_phish_value):
    d = sample(load(path, uc, lc, pv, name), a.new_n, a.seed, balanced=a.new_balanced)
    d = scheme_split(d); d["source"] = name; parts.append(d)

if a.phiusiil:
    p = sample(load(a.phiusiil, "URL", "label", 0, "PhiUSIIL"), a.phiusiil_n, a.seed)
    p = scheme_split(p); p["source"] = "phiusiil"; parts.append(p)

if a.urlphish:
    u = sample(load(a.urlphish, a.urlphish_url_col, a.urlphish_label_col, 1, "URL-Phish"), a.urlphish_n, a.seed, balanced=True)
    u = scheme_split(u); u["source"] = "urlphish"; parts.append(u)

if a.own:
    o = pd.read_csv(a.own).dropna(subset=["URL", "Label"])
    o = scheme_split(o[["URL", "Label"]].assign(src=o["source"].astype(str)))
    o["source"] = "own:" + o.pop("src")
    parts.append(o)

if not parts:
    raise SystemExit("не указан ни один источник")
df = pd.concat(parts, ignore_index=True).drop_duplicates(subset="URL")
df = df[["URL", "Label", "source", "scheme"]]
df.to_csv(a.out, index=False)
print(df.groupby([df["source"].str.split(":").str[0], "Label"]).size().to_string())
print(f"Итого: {len(df)} URL -> {a.out}")
