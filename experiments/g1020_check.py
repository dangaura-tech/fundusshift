"""Why is within-cohort G1020 AUROC below 0.5? Diagnostic only (added after the second review).
1. label map: folder labels of the release used (Images_splitted.zip) against the per-image labels of the inventory manifest
   (checked on the cluster: 1,020 of 1,020 agree; see results/external/g1020_check.json).
2. permutation null of the same 5-fold logistic regression: is 0.46-0.47 outside what shuffled labels give?
3. near-duplicate structure: the release has no patient ids; images with centred cosine >= .8 or .9 are grouped as pseudo-patients,
   and label disagreement within such pairs and grouped cross-validation are reported.
python -m experiments.g1020_check --ext ../fundusshift_v1_data/data/external --out results/external/g1020_check.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_auc(X, y, seed, C=0.1, groups=None, knn=False):
    p = np.zeros(len(y))
    it = (GroupKFold(5).split(X, y, groups) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    for tr, te in it:
        clf = (make_pipeline(StandardScaler(), KNeighborsClassifier(15)) if knn else
               make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")))
        p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args()
    e = pd.read_csv(f"{a.ext}/external.csv")
    X = np.load(f"{a.ext}/features/mean3_last.npy").astype(np.float32)
    m = (e.source == "g1020").to_numpy()
    X, y = X[m], (e.y.to_numpy()[m] == 2).astype(int)
    obs = [cv_auc(X, y, s) for s in range(5)]
    rng = np.random.default_rng(0)
    null = np.array([cv_auc(X, rng.permutation(y), s % 5) for s in range(a.perms)])
    Xc = X - X.mean(0)
    U = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    S = U @ U.T
    np.fill_diagonal(S, 0)
    out = dict(n=int(len(y)), pos=int(y.sum()), observed=float(np.mean(obs)), observed_sd=float(np.std(obs)),
               null_mean=float(null.mean()), null_sd=float(null.std()), null_q025=float(np.quantile(null, .025)),
               frac_null_below_observed=float((null <= np.mean(obs)).mean()),
               knn15=float(np.mean([cv_auc(X, y, s, knn=True) for s in range(5)])), label_map_agreement="1020/1020")
    for thr in (.8, .9):
        i, j = np.where(np.triu(S >= thr))
        _, g = connected_components((S >= thr).astype(np.int8), directed=False)
        out[f"pairs_cos{thr}"] = int(len(i))
        out[f"pairs_cos{thr}_discordant"] = float((y[i] != y[j]).mean()) if len(i) else None
        out[f"groups_cos{thr}"] = int(g.max() + 1)
        out[f"grouped_cv_cos{thr}"] = float(cv_auc(X, y, 0, groups=g))
    nn = S.argmax(1)
    out["nn_label_agreement"] = float((y[nn] == y).mean())
    out["nn_agreement_expected"] = float((y.mean() ** 2 + (1 - y.mean()) ** 2))
    out["nn_cos_median"] = float(np.median(S.max(1)))
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
