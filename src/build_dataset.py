"""Build a balanced, deduplicated dataset from public sources.
Phishing : Phishing.Database active-links feed (GitHub)
Benign   : PDD legitimate set (ebubekirbbr/pdd) + benign half of url_data_mega (incertum/cyber-matrix-ai)
"""
import json, sys, pandas as pd
sys.path.insert(0, "src")
from features import normalize, split_url, registered_domain
N_PHISH = 120_000
phish = pd.Series(open("data/phish_raw.txt", encoding="utf-8", errors="ignore").read().split("\n"))
phish = phish[phish.str.startswith(("http://", "https://"))].map(normalize)
phish = phish[phish.str.len().between(4, 400)].drop_duplicates()
phish = phish.sample(n=min(N_PHISH, len(phish)), random_state=42)
pdd = pd.Series(json.load(open("data/pdd_legit.json")))
mega = pd.read_csv("data/mega.csv"); mega = mega[mega.isMalicious == 0].url
legit = pd.concat([pdd, mega]).map(normalize)
legit = legit[legit.str.len().between(4, 400)].drop_duplicates()
legit = legit[~legit.isin(set(phish))]
legit = legit.sample(n=min(len(legit), N_PHISH), random_state=42)
df = pd.concat([pd.DataFrame({"url": phish, "label": 1}), pd.DataFrame({"url": legit, "label": 0})])
def dom(u):
    try: return registered_domain(split_url(u)[0])
    except Exception: return u.split("/")[0]
df["domain"] = df.url.map(dom)
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df.to_csv("data/dataset.csv", index=False)
print(df.label.value_counts().to_dict(), "domains:", df.domain.nunique())
