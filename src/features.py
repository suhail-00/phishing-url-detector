"""Lexical URL feature extraction (no network access needed -> safe + fast)."""
import math, re
from urllib.parse import urlparse
import numpy as np

SUSPICIOUS_WORDS = ["login","signin","sign-in","verify","verification","secure","account","update",
    "banking","confirm","password","paypal","ebay","amazon","apple","microsoft","netflix","wallet",
    "support","webscr","suspend","unlock","billing","invoice","recover","authenticate","alert","free","bonus"]
SHORTENERS = {"bit.ly","tinyurl.com","goo.gl","t.co","ow.ly","is.gd","buff.ly","cutt.ly","rebrand.ly","shorturl.at"}
RISKY_TLDS = {"tk","ml","ga","cf","gq","xyz","top","click","work","info","icu","buzz","live","link","site",
    "online","shop","cyou","rest","cfd","sbs","vip","club","pw","cc","ru","su","zip","mov"}
FREE_HOSTS = ("weebly.com","wixsite.com","blogspot.","firebaseapp.com","web.app","workers.dev","pages.dev",
    "github.io","netlify.app","vercel.app","herokuapp.com","glitch.me","000webhostapp.com","godaddysites.com",
    "webflow.io","ewp.live","r2.dev","myportfolio.com","square.site","mystrikingly.com","framer.website")
IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")

FEATURE_NAMES = [
 "url_len","host_len","path_len","query_len","n_dots","n_hyphens_host","n_hyphens_url","n_underscore","n_at",
 "n_slash","n_qmark","n_eq","n_amp","n_percent","n_digits","digit_ratio","letter_ratio","special_ratio",
 "host_digit_ratio","n_subdomains","path_depth","has_ip_host","has_port","has_punycode","tld_risky",
 "tld_len","is_shortener","is_free_host","n_susp_words_host","n_susp_words_path","entropy_url","entropy_host",
 "longest_token","avg_token_len","has_double_slash_path","host_has_digits_in_label","brand_in_subdomain",
 "has_exe_ext","has_php_ext","has_html_ext","n_params","max_label_len","vowel_ratio_host","host_label_count_digits"]
BRANDS = ["paypal","apple","microsoft","google","amazon","netflix","facebook","instagram","whatsapp","dhl",
          "fedex","ebay","chase","wellsfargo","bankofamerica","hsbc","sbi","icici","hdfc","office365","outlook","dropbox","linkedin"]

def normalize(url: str) -> str:
    u = url.strip()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    u = re.sub(r"^www\d*\.", "", u, flags=re.I)
    return u

def _entropy(s):
    if not s: return 0.0
    p = np.array([s.count(c) for c in set(s)], dtype=float) / len(s)
    return float(-(p * np.log2(p)).sum())

def split_url(norm: str):
    p = urlparse("http://" + norm)
    host = (p.hostname or "").lower()
    return host, p.port, p.path or "", p.query or ""

def registered_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in ("co","com","org","net","gov","ac","edu") and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host

def extract(url: str):
    n = normalize(url)
    try:
        host, port, path, query = split_url(n)
    except ValueError:
        host, port, path, query = n.split("/")[0].lower(), None, "", ""
    low = n.lower()
    labels = [l for l in host.split(".") if l]
    tld = labels[-1] if labels else ""
    reg = registered_domain(host)
    sub = host[: -len(reg)].rstrip(".") if host.endswith(reg) else ""
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", low) if t]
    L = max(len(n), 1)
    digits = sum(c.isdigit() for c in n)
    letters = sum(c.isalpha() for c in n)
    hdig = sum(c.isdigit() for c in host)
    vowels = sum(c in "aeiou" for c in host)
    f = [
        len(n), len(host), len(path), len(query), n.count("."), host.count("-"), n.count("-"), n.count("_"),
        n.count("@"), n.count("/"), n.count("?"), n.count("="), n.count("&"), n.count("%"), digits,
        digits / L, letters / L, (L - digits - letters) / L, hdig / max(len(host), 1), len(sub.split(".")) if sub else 0,
        len([s for s in path.split("/") if s]), int(bool(IP_RE.match(host))), int(port is not None),
        int("xn--" in host), int(tld in RISKY_TLDS), len(tld), int(reg in SHORTENERS),
        int(any(host.endswith(h) or h in host for h in FREE_HOSTS)),
        sum(w in host for w in SUSPICIOUS_WORDS), sum(w in (path + query).lower() for w in SUSPICIOUS_WORDS),
        _entropy(n), _entropy(host), max((len(t) for t in tokens), default=0),
        float(np.mean([len(t) for t in tokens])) if tokens else 0.0, int("//" in path),
        int(any(any(c.isdigit() for c in l) for l in labels)),
        int(any(b in sub for b in BRANDS) or any(b in reg.split(".")[0] and reg.split(".")[0] != b for b in BRANDS)),
        int(bool(re.search(r"\.(exe|apk|scr|zip|rar|msi|bat)(\?|$)", low))), int(".php" in low),
        int(bool(re.search(r"\.html?(\?|$)", low))), len([q for q in query.split("&") if q]),
        max((len(l) for l in labels), default=0), vowels / max(len(host), 1),
        sum(any(c.isdigit() for c in l) for l in labels),
    ]
    return f

def explain(url: str):
    """Human-readable red flags for the UI."""
    f = dict(zip(FEATURE_NAMES, extract(url)))
    flags = []
    if f["has_ip_host"]: flags.append(("Host is a raw IP address", "high"))
    if f["n_at"]: flags.append(("Contains '@' (can hide the real destination)", "high"))
    if f["has_punycode"]: flags.append(("Punycode (xn--) domain, possible look-alike characters", "high"))
    if f["brand_in_subdomain"]: flags.append(("Brand name appears in subdomain / lookalike domain", "high"))
    if f["is_shortener"]: flags.append(("URL shortener hides the destination", "medium"))
    if f["is_free_host"]: flags.append(("Hosted on a free/disposable hosting platform", "medium"))
    if f["tld_risky"]: flags.append(("Top-level domain commonly abused in phishing", "medium"))
    if f["n_susp_words_host"] or f["n_susp_words_path"]: flags.append(("Sensitive keywords (login, verify, account...)", "medium"))
    if f["n_subdomains"] >= 3: flags.append((f"Many subdomains ({int(f['n_subdomains'])})", "medium"))
    if f["n_hyphens_host"] >= 3: flags.append(("Many hyphens in the domain", "low"))
    if f["url_len"] > 75: flags.append((f"Long URL ({int(f['url_len'])} chars)", "low"))
    if f["has_port"]: flags.append(("Non-standard port in URL", "low"))
    if f["has_exe_ext"]: flags.append(("Links directly to an executable/archive", "high"))
    if f["entropy_host"] > 3.6: flags.append(("Random-looking domain name", "low"))
    return flags
