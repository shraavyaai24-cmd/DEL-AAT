"""CPU baselines: essay length only, and TF-IDF + Ridge. Run: python src/baseline.py"""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import confusion_matrix, classification_report
from common import *

df = load()
runs, fair, grp = [], [], []
for seed in SEEDS:
    tr, dev, te = split(df, seed)
    y = tr.holistic_essay_score
    L = lambda d: np.log(d[["essay_word_count"]].to_numpy())
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform(tr.full_text)
    ridge = Ridge(alpha=1.0).fit(X, y)
    tfidf_dev, tfidf = ridge.predict(vec.transform(dev.full_text)), ridge.predict(vec.transform(te.full_text))
    preds = {"Length only": LinearRegression().fit(L(tr), y).predict(L(te)),
             "TF-IDF + Ridge": tfidf,
             "TF-IDF + Ridge + Score Alignment": score_align(tfidf, dev.holistic_essay_score.to_numpy(), tfidf_dev)}
    for name, p in preds.items():
        runs.append(dict(model=name, seed=seed, **evaluate(te, p)))
        f, g = fairness(te, p)
        fair.append(f.assign(model=name)); grp.append(g.assign(model=name))
    if seed == 42:
        yt = te.holistic_essay_score
        pd.DataFrame(confusion_matrix(yt, to_int(tfidf)), index=range(1, 7), columns=range(1, 7)).to_csv("results/confusion_tfidf.csv")
        pd.DataFrame(classification_report(yt, to_int(tfidf), output_dict=True, zero_division=0)).T.to_csv("results/per_class_tfidf.csv")

r = pd.DataFrame(runs); r.to_csv("results/runs.csv", index=False)
s = r.groupby("model")[["QWK", "MAE", "macro_F1"]].agg(["mean", "std"]).round(4)
s.to_csv("results/summary.csv")
pd.concat(fair).groupby(["model", "attribute"])[["OSA", "OSD", "CSD"]].mean().round(4).to_csv("results/fairness.csv")
pd.concat(grp).groupby(["model", "attribute", "group"])[["n", "QWK", "MAE", "mean_error"]].mean().round(3).to_csv("results/groups.csv")
print(s)
