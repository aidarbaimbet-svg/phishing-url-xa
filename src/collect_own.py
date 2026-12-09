"""Сбор собственного набора URL (по умолчанию 2500 фишинг + 2500 легитимных = 5000).

ВАЖНО: фишинговые страницы НЕ открываются, мы только скачиваем списки адресов.
Открываются только главные страницы популярных легитимных сайтов (чтобы взять ссылки с путями).

Запуск в Google Colab (там есть интернет):
    python collect_own.py --exclude-csv phishing_site_urls.csv --exclude-col URL --out own_urls.csv

Если какой-то источник недоступен, он пропускается. Свои файлы можно подставить:
    --phish-file my_phish.txt   (по одному URL в строке или CSV с колонкой url)
    --legit-file my_legit.txt   (по одному URL в строке; тогда обход сайтов не делается)
"""
import argparse
import datetime
import io
import random
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse, urldefrag

import pandas as pd
import requests
from bs4 import BeautifulSoup

PHISH_SOURCES = {
    "openphish": "https://openphish.com/feed.txt",
    "phishing.database": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt",
}
TRANCO = "https://tranco-list.eu/top-1m.csv.zip"
UA = {"User-Agent": "Mozilla/5.0 (research crawler; AITU diploma project on phishing URL detection)"}
BAD_EXT = re.compile(r"\.(jpg|jpeg|png|gif|svg|webp|ico|css|js|pdf|zip|rar|exe|mp3|mp4|avi|xml|json)(\?|$)", re.I)


def clean_url(u: str):
    """Оставляет только http(s)-адреса нормальной длины, которые разбираются без ошибок."""
    u = u.strip()
    if not re.match(r"^https?://", u, re.I) or len(u) > 2000 or " " in u:
        return None
    try:
        p = urlparse(u)
        if not p.hostname:
            return None
    except ValueError:
        return None
    return u


def read_url_list(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip().split(",")[0].strip('"') if line.count(",") and "http" in line else line.strip()
        c = clean_url(line)
        if c:
            out.append(c)
    return out


def get_phish(files, n_each, seed, excluded):
    pools = {}
    for name, url in PHISH_SOURCES.items():
        try:
            r = requests.get(url, headers=UA, timeout=60)
            r.raise_for_status()
            pools[name] = read_url_list(r.text)
            print(f"[фишинг] {name}: {len(pools[name])} адресов")
        except Exception as e:
            print(f"[фишинг] {name}: пропущен ({type(e).__name__}: {str(e)[:80]})")
    for f in files:
        pools[f"file:{f}"] = read_url_list(open(f, encoding="utf-8", errors="ignore").read())
        print(f"[фишинг] файл {f}: {len(pools[f'file:{f}'])} адресов")
    rng = random.Random(seed)
    seen, rows = set(excluded), []
    names = [n for n in pools if pools[n]]
    if not names:
        sys.exit("Нет ни одного источника фишинговых URL: проверьте интернет или передайте --phish-file")
    for n in names:
        rng.shuffle(pools[n])
    i = 0
    while len(rows) < n_each and any(pools[n] for n in names):  # по кругу берём из разных источников
        n = names[i % len(names)]
        i += 1
        while pools[n]:
            u = pools[n].pop()
            if u not in seen:
                seen.add(u)
                rows.append((u, "bad", n))
                break
    return rows


def same_site(host: str, base: str) -> bool:
    return host == base or host.endswith("." + base)


def links_from_home(domain: str, per_site: int, rng):
    base = "https://" + domain + "/"
    try:
        r = requests.get(base, headers=UA, timeout=8)
        if "text/html" not in r.headers.get("content-type", ""):
            return []
        soup = BeautifulSoup(r.text, "html.parser")
    except Exception:
        return []
    found = set()
    for a in soup.find_all("a", href=True):
        u = urldefrag(urljoin(r.url, a["href"]))[0]
        c = clean_url(u)
        if not c or BAD_EXT.search(c):
            continue
        host = (urlparse(c).hostname or "").lower()
        path = urlparse(c).path
        if same_site(host, domain) and len(path) > 1:  # только адреса с путём
            found.add(c)
    found = sorted(found)
    rng.shuffle(found)
    return found[:per_site]


def get_legit(file, n_each, seed, excluded, top_sites, per_site, workers):
    rng = random.Random(seed)
    if file:
        urls = [u for u in read_url_list(open(file, encoding="utf-8", errors="ignore").read()) if u not in excluded]
        rng.shuffle(urls)
        return [(u, "good", f"file:{file}") for u in urls[:n_each]]
    r = requests.get(TRANCO, headers=UA, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=["rank", "domain"], nrows=top_sites)
    domains = tr["domain"].tolist()
    rng.shuffle(domains)
    print(f"[легитимные] обходим главные страницы до {len(domains)} сайтов Tranco")
    rows, seen = [], set(excluded)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        it = iter(domains)
        for d in it:
            futs[ex.submit(links_from_home, d, per_site, rng)] = d
            if len(futs) >= workers * 4:
                break
        while futs and len(rows) < n_each:
            for f in as_completed(list(futs)):
                d = futs.pop(f)
                for u in f.result():
                    if u not in seen and len(rows) < n_each:
                        seen.add(u)
                        rows.append((u, "good", "tranco-crawl"))
                nxt = next(it, None)
                if nxt:
                    futs[ex.submit(links_from_home, nxt, per_site, rng)] = nxt
                break
    print(f"[легитимные] собрано {len(rows)}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-each", type=int, default=2500, help="сколько фишинговых и сколько легитимных")
    ap.add_argument("--exclude-csv", help="старый датасет: его URL не берём повторно")
    ap.add_argument("--exclude-col", default="URL")
    ap.add_argument("--phish-file", action="append", default=[])
    ap.add_argument("--legit-file")
    ap.add_argument("--top-sites", type=int, default=4000)
    ap.add_argument("--per-site", type=int, default=4)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="own_urls.csv")
    a = ap.parse_args()

    excluded = set()
    if a.exclude_csv:
        ex = pd.read_csv(a.exclude_csv, usecols=[a.exclude_col])[a.exclude_col].dropna().astype(str)
        excluded = set(ex) | {"http://" + x for x in ex} | {"https://" + x for x in ex}
        print("Исключаем из сбора URL старого датасета:", len(ex))

    rows = get_phish(a.phish_file, a.n_each, a.seed, excluded)
    rows += get_legit(a.legit_file, a.n_each, a.seed, excluded, a.top_sites, a.per_site, a.workers)
    df = pd.DataFrame(rows, columns=["URL", "Label", "source"])
    df["collected_at"] = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    df = df.drop_duplicates(subset="URL")
    df.to_csv(a.out, index=False)
    print(df.groupby(["Label", "source"]).size().to_string())
    print(f"Сохранено: {a.out} ({len(df)} URL)")


if __name__ == "__main__":
    main()
