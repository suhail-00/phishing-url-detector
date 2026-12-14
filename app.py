"""Flask API + web UI for phishing URL detection.  Run: python app.py"""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from flask import Flask, jsonify, request, render_template
import joblib, numpy as np
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
M = joblib.load(os.path.join(HERE, "model", "phish_model.joblib"))
METRICS = json.load(open(os.path.join(HERE, "model", "metrics.json")))
TRUSTED = set(open(os.path.join(HERE, "model", "trusted_domains.txt")).read().split())
THRESH = float(os.environ.get("PHISH_THRESHOLD", 0.5))

def score(urls):
    X = np.array([F.extract(u) for u in urls], dtype=np.float32)
    p_gb = M["gb"].predict_proba(X)[:, 1]
    p_lr = M["lr"].predict_proba(M["tfidf"].transform(urls))[:, 1]
    return M["w"] * p_gb + (1 - M["w"]) * p_lr, p_gb, p_lr

def verdict(p):
    if p >= 0.85: return "phishing"
    if p >= THRESH: return "suspicious"
    if p >= 0.25: return "caution"
    return "safe"

def is_trusted(url):
    """Exact registered domain is a top-5k site and not a free-hosting/shortener platform."""
    try: host = F.split_url(F.normalize(url))[0]
    except ValueError: return False
    return F.registered_domain(host) in TRUSTED and not any(h in host for h in F.FREE_HOSTS)

def analyse(url):
    p, gb, lr = score([url])
    trusted = is_trusted(url)
    out = {"url": url, "probability": round(float(p[0]), 4), "verdict": verdict(float(p[0])),
            "is_phishing": bool(p[0] >= THRESH), "model_scores": {"feature_model": round(float(gb[0]), 4), "text_model": round(float(lr[0]), 4)},
            "red_flags": [{"text": t, "severity": s} for t, s in F.explain(url)],
            "parsed": dict(zip(["host", "port", "path", "query"], map(lambda v: v if v is not None else "", F.split_url(F.normalize(url))))),
            "trusted_domain": trusted}
    if trusted:
        out.update(verdict="safe", is_phishing=False)
        out["red_flags"].insert(0, {"text": "Domain is a well-known, highly ranked site (model score overridden)", "severity": "low"})
    return out

@app.get("/")
def index(): return render_template("index.html", m=METRICS["ensemble"])

@app.get("/api/health")
def health(): return jsonify(status="ok", threshold=THRESH)

@app.get("/api/metrics")
def metrics(): return jsonify(METRICS)

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url or len(url) > 2000 or any(c.isspace() for c in url):
        return jsonify(error="Provide a single URL (max 2000 chars, no spaces)."), 400
    return jsonify(analyse(url))

@app.post("/api/batch")
def batch():
    urls = [u.strip() for u in (request.get_json(silent=True) or {}).get("urls", []) if isinstance(u, str) and u.strip()]
    if not urls or len(urls) > 200: return jsonify(error="Send 1-200 URLs in 'urls'."), 400
    p, _, _ = score(urls)
    return jsonify([{"url": u, "probability": round(float(x), 4), "verdict": "safe" if is_trusted(u) else verdict(float(x)),
                     "trusted_domain": is_trusted(u)} for u, x in zip(urls, p)])

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
