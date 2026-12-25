"""Data loading, splits, metrics and score alignment."""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split

SEEDS = [13, 42, 2026]
ATTRS = ["gender", "ell_status", "race_ethnicity", "economically_disadvantaged", "student_disability_status"]
COLS = ["essay_id_comp", "full_text", "holistic_essay_score", "prompt_name", "essay_word_count"] + ATTRS

def load(path="data/essays.csv"):
    return pd.read_csv(path)

def split(df, seed):
    """70/10/20 train/dev/test, stratified by score."""
    rest, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df.holistic_essay_score)
    train, dev = train_test_split(rest, test_size=0.125, random_state=seed, stratify=rest.holistic_essay_score)
    return train, dev, test

def to_int(p):
    return np.clip(np.rint(p), 1, 6).astype(int)

def qwk(y, p):
    return cohen_kappa_score(y, to_int(p), labels=list(range(1, 7)), weights="quadratic")

def score_align(test_pred, dev_true, dev_pred, p=10):
    """Score Alignment (Choi et al., 2026), Eq. 2, on the 1-6 scale."""
    def gap(top):
        t = lambda v: v[v >= np.percentile(v, 100 - p)] if top else v[v <= np.percentile(v, p)]
        return t(dev_true).mean() - t(dev_pred).mean()
    lo, hi = test_pred.min(), test_pred.max()
    a, b = np.clip(gap(False) + lo, 1, 6), np.clip(gap(True) + hi, 1, 6)
    return (test_pred - lo) / (hi - lo) * (b - a) + a

def _r2(X, y):
    return LinearRegression().fit(X, y).score(X, y)

def fairness(test, pred):
    """OSA, OSD, CSD (as defined in Yang et al., 2024) and per-group results."""
    y = test.holistic_essay_score.to_numpy(float)
    out, groups = [], []
    for attr in ATTRS:
        g = test[attr].fillna("").astype(str).str.strip()
        m = (g != "").to_numpy()
        X = pd.get_dummies(g[m], drop_first=True).to_numpy(float)
        err, H = pred[m] - y[m], y[m][:, None]
        out.append(dict(attribute=attr, n=int(m.sum()), OSA=_r2(X, err**2), OSD=_r2(X, err),
                        CSD=_r2(np.hstack([H, X]), err) - _r2(H, err)))
        for name in sorted(g[m].unique()):
            i = (g == name).to_numpy()
            groups.append(dict(attribute=attr, group=name, n=int(i.sum()), QWK=qwk(y[i], pred[i]),
                               MAE=mean_absolute_error(y[i], pred[i]), mean_error=float((pred[i] - y[i]).mean())))
    return pd.DataFrame(out), pd.DataFrame(groups)

def evaluate(test, pred):
    y = test.holistic_essay_score.to_numpy()
    return dict(QWK=qwk(y, pred), MAE=mean_absolute_error(y, pred),
                macro_F1=f1_score(y, to_int(pred), average="macro"))
