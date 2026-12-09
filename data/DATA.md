# Data card

The project uses two sources. Labels: `bad` = phishing, `good` = legitimate.

## 1. URL-Phish (public)
- Mendeley Data, 2025, licence CC BY 4.0. Not stored in this repository (download it from Mendeley Data).
- Our file had 116,600 rows (115,231 unique URLs): about 100,000 legitimate and 16,600 phishing.
- We use a balanced sample of 11,990 URLs (5,991 phishing, 5,999 legitimate).

## 2. Own set: `own_urls.csv` (5,000 URLs, collected on 2026-12-08)

| Class | Source | URLs |
|---|---|---|
| phishing | OpenPhish public feed | 300 |
| phishing | Phishing.Database, active links | 2,200 |
| legitimate | links from home pages of Tranco top sites | 2,500 |

Columns: `URL`, `Label`, `source`, `collected_at`. No duplicates; 2,347 phishing host names and 836 legitimate host names; no host is shared between the classes.
Collected with `src/collect_own.py`; URLs of URL-Phish were excluded.

**WARNING:** the file contains live phishing URLs. Do not open them in a browser.

### How legitimate links were obtained
1. Random sites from the Tranco top-4,000 list (ranked by traffic).
2. The home page of each site is opened over HTTPS; only HTML pages are used.
3. We keep links that lead to the same site (same domain or subdomain) and have a path. Images, scripts and files are dropped.
4. At most 4 links per site, no duplicates, no URL that is in URL-Phish.

Limitation: a link is treated as legitimate because of where it comes from (a home page of a highly ranked site). Each link was not scanned with a reputation service.

## Combined set
`src/build_combined.py` builds `combined.csv` (16,990 URLs): URL-Phish sample + own set. The `http(s)://` prefix is removed from non-URL-Phish sources, so the scheme cannot reveal the source. The train/test split is made by domain (13,829 train / 3,161 test), so no domain appears in both parts.

## Known limitations
- In URL-Phish, legitimate URLs are mostly home pages of institutions (about 23% have a path), phishing URLs more often use HTTPS (91% vs 35%).
- Our legitimate links all have a path (99% HTTPS). Because of these differences between sources, the cross-source test (F1 0.60 to 0.73) is much lower than the result on the combined test set (F1 0.86 to 0.87).
