#!/usr/bin/env bash
# Re-download the raw public sources, then run: python src/build_dataset.py
set -e; cd "$(dirname "$0")"
curl -L -o phish_raw.txt https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt
curl -L -o pdd_legit.json https://raw.githubusercontent.com/ebubekirbbr/pdd/master/input/data_legitimate_36400.json
curl -L -o mega.csv https://raw.githubusercontent.com/incertum/cyber-matrix-ai/master/Malicious-URL-Detection-Deep-Learning/data/url_data_mega_deep_learning.csv
