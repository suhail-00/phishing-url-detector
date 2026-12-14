import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import app
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); import features as F

c = app.test_client()

def test_health(): assert c.get("/api/health").json["status"] == "ok"
def test_index(): assert b"PhishGuard" in c.get("/").data
def test_phish_flagged():
    r = c.post("/api/predict", json={"url": "http://paypal.com.secure-login.verify-account.xyz/signin.php?id=88213"}).json
    assert r["is_phishing"] and r["probability"] > 0.7 and r["red_flags"]
def test_legit_safe():
    r = c.post("/api/predict", json={"url": "https://en.wikipedia.org/wiki/Phishing"}).json
    assert not r["is_phishing"]
def test_bad_input():
    assert c.post("/api/predict", json={"url": ""}).status_code == 400
    assert c.post("/api/predict", json={"url": "a b"}).status_code == 400
def test_batch():
    r = c.post("/api/batch", json={"urls": ["https://github.com", "http://1.2.3.4/login.php"]}).json
    assert len(r) == 2
def test_features_len(): assert len(F.extract("example.com")) == len(F.FEATURE_NAMES)
