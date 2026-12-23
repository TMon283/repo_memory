import json, sys, time, joblib
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from underthesea import word_tokenize
from prep import load, clean, ASPECTS, SENT

data = {s: load(f"{sys.argv[1]}/{s}.csv") for s in ["Train", "Dev", "Test"]}
for d in data.values():
    d["x"] = [word_tokenize(clean(c), format="text") for c in d.comment]
tr, dv, te = data["Train"], data["Dev"], data["Test"]
vec = CountVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\S+")
X = {"Train": vec.fit_transform(tr.x), "Dev": vec.transform(dv.x), "Test": vec.transform(te.x)}

# EDA
seen = set(map(clean, tr.comment))
out = {"sizes": {s: len(d) for s, d in data.items()},
       "sentiment": {s: d.sentiment.value_counts().to_dict() for s, d in data.items()},
       "no_aspect": {s: int(d.sentiment.isna().sum()) for s, d in data.items()},
       "aspects": {a: {p: int(sum(f.get(a) == p for f in tr.found)) for p in SENT} for a in ASPECTS},
       "words": {q: float(tr.x.str.split().str.len().quantile(v)) for q, v in [("median", .5), ("p95", .95), ("max", 1)]},
       "stars": tr.n_star.value_counts().sort_index().to_dict(),
       "five_star_negative": int(((tr.n_star == 5) & (tr.sentiment == "Negative")).sum()),
       "test_in_train": int(sum(clean(c) in seen for c in te.comment)),
       "vocab": len(vec.vocabulary_)}

fig, ax = plt.subplots(figsize=(7, 3.6))
left = np.zeros(len(ASPECTS))
for p, c in zip(SENT, ["#c0392b", "#b0b0b0", "#2e7d32"]):
    v = [out["aspects"][a][p] for a in ASPECTS]
    ax.barh(ASPECTS, v, left=left, color=c, label=p); left += v
ax.invert_yaxis(); ax.legend(); ax.set_xlabel("Số bình luận (tập train)"); fig.tight_layout(); fig.savefig("aspects.png", dpi=180)

def rows(d):  # rows that have an overall sentiment
    return np.flatnonzero(d.sentiment.notna())
def y(d):
    return d.sentiment.iloc[rows(d)].map(SENT.index).to_numpy()
def Y(d):
    return np.array([[a in f for a in ASPECTS] for f in d.found], int)

def xgb(p, **kw):
    return XGBClassifier(tree_method="hist", learning_rate=0.1, random_state=42, n_jobs=4, **p, **kw)

# hyper-parameters are chosen on Dev only; Test is scored once per model
def search(grid, fit, score):
    best = max(((score(m), i, m, p) for i, p in enumerate(grid) for m in [fit(p)]), key=lambda t: t[:2])
    return best[2], best[3]

grids = {"Naive Bayes": [{"alpha": a} for a in [0.1, 0.3, 1.0]],
         "XGBoost": [{"max_depth": d, "n_estimators": n} for d in [4, 6] for n in [200, 500]]}
saved = {"vectorizer": vec}
for name, grid in grids.items():
    A, yt = X["Train"][rows(tr)], y(tr)
    def fit_s(p):
        m = MultinomialNB(**p) if name == "Naive Bayes" else xgb(p)
        return m.fit(A, yt, sample_weight=compute_sample_weight("balanced", yt))
    def fit_a(p):
        base = MultinomialNB(**p) if name == "Naive Bayes" else xgb(p)
        return OneVsRestClassifier(base).fit(X["Train"], Y(tr))
    r = out[name] = {}
    for task, fit, Xd, yd, Xt, yv in [("sentiment", fit_s, X["Dev"][rows(dv)], y(dv), X["Test"][rows(te)], y(te)),
                                      ("aspect", fit_a, X["Dev"], Y(dv), X["Test"], Y(te))]:
        t0 = time.time()
        model, params = search(grid, fit, lambda m: f1_score(yd, m.predict(Xd), average="macro"))
        secs = time.time() - t0
        pred = model.predict(Xt)
        saved[name, task] = model
        r[task] = {"params": params, "search_seconds": round(secs, 1),
                   "macro_f1": f1_score(yv, pred, average="macro"), "micro_f1": f1_score(yv, pred, average="micro"),
                   "accuracy": accuracy_score(yv, pred),
                   "per_class": classification_report(yv, pred, output_dict=True, zero_division=0,
                                                      target_names=SENT if task == "sentiment" else ASPECTS)}
        if task == "sentiment":
            r[task]["confusion"] = confusion_matrix(yv, pred).tolist()
joblib.dump(saved, "baseline.joblib", compress=3)
json.dump(out, open("results.json", "w"), ensure_ascii=False, indent=1)
