"""Лексические признаки URL (только стандартная библиотека, сайт не открывается)."""
import math
import re
from collections import Counter
from urllib.parse import urlparse

KEYWORDS = ["login", "verify", "secure", "account", "update", "bank", "confirm",
            "signin", "password", "paypal", "wallet", "support", "free", "bonus"]
SHORTENERS = ("bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def normalize(url: str) -> str:
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    return url


def safe_parse(url: str):
    """urlparse падает на битых URL (например, с лишней скобкой '[' ); чистим и пробуем снова."""
    u = normalize(url)
    try:
        p = urlparse(u)
        p.hostname  # может вызвать ValueError
        return u, p
    except ValueError:
        u = u.replace("[", "").replace("]", "")
        try:
            return u, urlparse(u)
        except ValueError:
            return "http://invalid", urlparse("http://invalid")


def get_host(url: str) -> str:
    return (safe_parse(url)[1].hostname or "").lower()


def extract(url: str) -> dict:
    u, p = safe_parse(url)
    host = (p.hostname or "").lower()
    labels = [x for x in host.split(".") if x]
    low = u.lower()
    letters = sum(ch.isalpha() for ch in u)
    digits = sum(ch.isdigit() for ch in u)
    return {
        "url_length": len(u),
        "hostname_length": len(host),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "num_dots": u.count("."),
        "num_hyphens": u.count("-"),
        "num_underscores": u.count("_"),
        "num_slashes": u.count("/"),
        "num_at": u.count("@"),
        "num_question": u.count("?"),
        "num_equals": u.count("="),
        "num_ampersand": u.count("&"),
        "num_percent": u.count("%"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(u), 1),
        "letter_ratio": letters / max(len(u), 1),
        "num_subdomains": max(len(labels) - 2, 0),
        "tld_length": len(labels[-1]) if labels else 0,
        "has_ip_host": int(bool(IP_RE.match(host))),
        "uses_https": int(p.scheme == "https"),
        "has_port": int(p.port is not None) if _safe_port(p) else 0,
        "is_shortener": int(host in SHORTENERS),
        "num_keywords": sum(k in low for k in KEYWORDS),
        "host_entropy": _entropy(host),
        "url_entropy": _entropy(u),
        "double_slash_in_path": int("//" in p.path),
    }


def _safe_port(p) -> bool:
    try:
        p.port
        return True
    except ValueError:
        return False
