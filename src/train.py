import sys, json, time, numpy as np, pandas as pd, joblib
sys.path.insert(0, "src")
from joblib import Parallel, delayed
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance
import features as F

t0 = time.time()
df = pd.read_csv("data/dataset.csv", keep_default_na=False)
df["label"] = df.label.astype(int)
def feats(chunk): return [F.extract(u) for u in chunk]
chunks = np.array_split(df.url.values, 8)
X = np.array([r for part in Parallel(n_jobs=2)(delayed(feats)(c) for c in chunks) for r in part], dtype=np.float32)
y = df.label.values
print("features", X.shape, f"{time.time()-t0:.0f}s")

# domain-disjoint split => no leakage of the same site across train/test
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7).split(X, y, groups=df.domain))
gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=48, l2_regularization=1.0,
                                    early_stopping=True, validation_fraction=0.1, random_state=0).fit(X[tr], y[tr])
tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=300_000, sublinear_tf=True, lowercase=True, dtype=np.float32)
Xt_tr = tf.fit_transform(df.url.values[tr]); Xt_te = tf.transform(df.url.values[te])
lr = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=1e-4, random_state=0).fit(Xt_tr, y[tr])

p_gb = gb.predict_proba(X[te])[:, 1]; p_lr = lr.predict_proba(Xt_te)[:, 1]
W = 0.4
p_en = W * p_gb + (1 - W) * p_lr
def rep(p, thr=0.5):
    pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y[te], pr).ravel()
    return dict(accuracy=accuracy_score(y[te], pr), precision=precision_score(y[te], pr), recall=recall_score(y[te], pr),
                f1=f1_score(y[te], pr), roc_auc=roc_auc_score(y[te], p), fpr=fp / (fp + tn), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
metrics = {"hist_gradient_boosting(features)": rep(p_gb), "tfidf_char_ngram_logreg": rep(p_lr), "ensemble": rep(p_en),
           "n_train": int(len(tr)), "n_test": int(len(te)), "split": "domain-disjoint 80/20", "ensemble_weight_gb": W}
imp = permutation_importance(gb, X[te][:20000], y[te][:20000], n_repeats=3, random_state=0, scoring="roc_auc", n_jobs=2)
order = np.argsort(-imp.importances_mean)[:15]
metrics["top_features"] = [(F.FEATURE_NAMES[i], round(float(imp.importances_mean[i]), 4)) for i in order]
json.dump(metrics, open("model/metrics.json", "w"), indent=2)
joblib.dump({"gb": gb, "tfidf": tf, "lr": lr, "w": W}, "model/phish_model.joblib", compress=3)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 4))
    for n, p in [("Features GB", p_gb), ("Char n-gram LR", p_lr), ("Ensemble", p_en)]:
        a, b, _ = roc_curve(y[te], p); plt.plot(a, b, label=f"{n} (AUC {roc_auc_score(y[te], p):.4f})")
    plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig("model/roc.png", dpi=130)
except Exception as e: print("plot skipped", e)
for k, v in metrics.items():
    if isinstance(v, dict) and "f1" in v: print(k, {a: round(b, 4) for a, b in v.items()})
print(metrics["top_features"][:8], f"total {time.time()-t0:.0f}s")
