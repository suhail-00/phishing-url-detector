# PhishGuard: Phishing URL Detection

A complete ML project: dataset builder, feature engineering, trained models, evaluation, REST API, and a web UI.
URLs are analysed **as text only**. The tool never visits the site.

## Run it
```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5000
pytest -q tests          # 7 tests
```
The trained model is already in `model/`. To rebuild from scratch:
```bash
bash data/fetch_data.sh && python src/build_dataset.py && python src/train.py
```

## Pipeline
| Stage | File | What it does |
|---|---|---|
| Data | `src/build_dataset.py` | 120k live phishing URLs ([Phishing.Database](https://github.com/Phishing-Database/Phishing.Database)) + 120k benign URLs (PDD legit set + benign half of url_data_mega); scheme and `www.` stripped, deduplicated, balanced |
| Features | `src/features.py` | 44 lexical features (length, entropy, hyphens, subdomains, IP host, punycode, risky TLD, free hosting, shorteners, sensitive keywords, brand-in-subdomain...) |
| Model A | `src/train.py` | HistGradientBoosting on the 44 features |
| Model B | `src/train.py` | TF-IDF character 3-5-grams + logistic regression (SGD) |
| Ensemble | `src/train.py` | 0.4·A + 0.6·B probability blend |
| Serving | `app.py` | Flask: `POST /api/predict`, `POST /api/batch`, `GET /api/metrics`, `GET /api/health` |
| UI | `templates/index.html` | Single-page UI: probability gauge, red-flag explanation, bulk checker |

## Results
Evaluated on a **domain-disjoint** hold-out (42,997 URLs; no website appears in both train and test, which avoids inflated scores).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| Features + GB | 92.58% | 92.77% | 89.98% | 91.36% | 0.9785 | 5.41% |
| Char n-gram LR | 95.74% | 95.61% | 94.57% | 95.09% | 0.9915 | 3.35% |
| **Ensemble** | 96.53% | 96.97% | 94.99% | 95.97% | 0.9944 | 2.29% |

ROC curves: `model/roc.png`. Top permutation-importance features: `model/metrics.json`.

## API
```bash
curl -X POST localhost:5000/api/predict -H 'Content-Type: application/json' \
     -d '{"url":"http://amaz0n-verify.top/update/account.html"}'
```
Verdicts: `safe` (<0.25), `caution`, `suspicious` (≥0.5), `phishing` (≥0.85). Override the threshold with `PHISH_THRESHOLD`.

## Trusted-domain layer
The raw model over-flags legitimate sign-in pages (e.g. `accounts.google.com/signin` scored 0.95). So `model/trusted_domains.txt` holds ~5k top-ranked domains, minus free-hosting/shortener platforms, and a match on the exact registered domain overrides the verdict to `safe`. The raw model score is still shown.

## Limitations (read before citing numbers)
- Dataset-source bias: phishing and benign URLs come from different feeds, so the text model can partly learn source style. Real-world accuracy will be lower than the test numbers.
- Lexical-only: no page content, WHOIS/domain age, TLS or DNS signals. Compromised legitimate sites and new, clean-looking domains can evade it.
- Phishing feeds age quickly, so retrain periodically.
- Top-domain allowlist can be abused through open redirects on those sites.

## Ideas to extend
Add domain-age/WHOIS and DNS features, page-content features (forms, favicon, brand logo), a browser extension calling `/api/predict`, and a drift/retrain job.
