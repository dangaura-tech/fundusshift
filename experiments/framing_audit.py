"""Response to review (camera-ready): acquisition shortcuts and the FIVES-GRAPE institution overlap on the published split.

shortcut  per source, can class be predicted from acquisition and framing features alone (optic-disc position, field-of-view
          fraction, aspect, original size, colour, brightness, contrast, sharpness)? Group 5-fold CV logistic regression, bAcc.
afio      LOTUS (published split, three seeds) on AFIO split by framing: disc-centred images (normal vs glaucoma) and
          macula-centred images (normal vs DR); predicted-G rate of disc-centred vs macula-centred normals.
disc      predicted-G rate of test normals with the optic disc on the left vs right half, per source (LOTUS).
nofives   published split with FIVES removed from test: equal-source bAcc of LOTUS, the initial design and the representatives.

python -m experiments.framing_audit --root ../fundusshift_v1_data --out results/framing
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACQ = ["disc_x", "disc_y", "fov_fraction", "aspect", "orig_width", "orig_height", "mean_r", "mean_g", "mean_b", "brightness", "contrast", "sharpness"]


def lotus_pub(root, t):
    from .revision_runs import ARMS, assign
    from .scope import load as sload, pipeline
    from .supplement import draw_splits

    class A:
        bench, strata, zeroshot = f"{root}/data/bench", f"{root}/data/strata", f"{root}/runs/medsiglip"
    t2, M, Tb = sload(A)
    assert (t2.image_id.to_numpy() == t.image_id.to_numpy()).all()
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    sp, sub, te = assign(t, 0, draw_splits(t, 50)[0], 0)
    tr0, va0 = sp == "train", sp == "validation"
    X = (M - M[tr0].mean(0)) / (M[tr0].std(0) + 1e-6)
    return {arm: [pipeline(X, y, scope, src, tr0, va0, Tb, "exact", 1000 * sd, **ARMS[arm]).astype(np.float32) for sd in range(3)]
            for arm in ("no_projection", "full")}, sp, te


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from .data import load_table
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t, _ = load_table(Path(a.root) / "data" / "bench")
    D = np.load(Path(a.root) / "data" / "strata" / "disc.npy")
    assert len(D) == len(t)
    t = t.assign(disc_x=D[:, 0], disc_y=D[:, 1])
    y, src = t.y.to_numpy(), t.source.to_numpy()
    use = t.split.isin(["train", "validation", "calibration", "test", "test_ood"]).to_numpy()

    # 1. shortcut probe
    rows = []
    for s in sorted(set(src[use])):
        m = use & (src == s)
        if len(np.unique(y[m])) < 2:
            continue
        q = t[m]
        Xa = q[ACQ].astype(float).fillna(q[ACQ].astype(float).median()).to_numpy()
        for name, cols in [("disc position", [0, 1]), ("all acquisition", list(range(len(ACQ))))]:
            pred = np.zeros(len(q), dtype=int)
            gkf = GroupKFold(n_splits=5)
            for a_, b_ in gkf.split(Xa, q.y, q.group_id):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
                clf.fit(Xa[a_][:, cols], q.y.to_numpy()[a_])
                pred[b_] = clf.predict(Xa[b_][:, cols])
            rows.append(dict(source=s, features=name, n=len(q), classes="".join("NDG"[c] for c in sorted(q.y.unique())),
                             bacc=balanced_accuracy_score(q.y, pred), chance=1 / q.y.nunique()))
    sc = pd.DataFrame(rows)
    sc.to_csv(out / "shortcut.csv", index=False)
    print(sc.pivot(index="source", columns="features", values="bacc").round(3).to_string())

    # 2-4 need LOTUS on the published split
    Z, sp, te = lotus_pub(a.root, t)
    preds = {arm: [z.argmax(1) for z in zs] for arm, zs in Z.items()}
    nat = t.native_label.to_numpy()
    rows = []
    for arm, ps in preds.items():
        for sd, p in enumerate(ps):
            r = dict(arm=arm, seed=sd)
            disc_c = np.isin(nat, ["od_healthy", "od_glaucoma"]) & (src == "afio_composite")
            mac_c = np.isin(nat, ["macula_healthy", "macula_ci-dme"]) & (src == "afio_composite")
            r["afio_all_bacc"] = balanced_accuracy_score(y[(src == "afio_composite") & te], p[(src == "afio_composite") & te])
            r["disc_NG_bacc"] = balanced_accuracy_score(y[disc_c], p[disc_c])
            r["mac_ND_bacc"] = balanced_accuracy_score(y[mac_c], p[mac_c])
            r["predG_disc_normals"] = float((p[(nat == "od_healthy") & (src == "afio_composite")] == 2).mean())
            r["predG_macula_normals"] = float((p[(nat == "macula_healthy") & (src == "afio_composite")] == 2).mean())
            r["recall_G_disc"] = float((p[(nat == "od_glaucoma")] == 2).mean())
            r["recall_D_macula"] = float((p[(nat == "macula_ci-dme")] == 1).mean())
            rows.append(r)
    af = pd.DataFrame(rows)
    af.to_csv(out / "afio.csv", index=False)
    print(af.groupby("arm").mean(numeric_only=True).round(3).T.to_string())

    rows = []
    ood = t.split.to_numpy() == "test_ood"
    for arm, ps in preds.items():
        for sd, p in enumerate(ps):
            for s in sorted(set(src[te | ood])):
                m = (te | ood) & (src == s) & (y == 0) & ~np.isnan(t.disc_x.to_numpy())
                if m.sum() < 20:
                    continue
                L, Rr = m & (t.disc_x.to_numpy() < .5), m & (t.disc_x.to_numpy() >= .5)
                rows.append(dict(arm=arm, seed=sd, source=s, n_left=int(L.sum()), n_right=int(Rr.sum()),
                                 predG_left=float((p[L] == 2).mean()) if L.any() else np.nan, predG_right=float((p[Rr] == 2).mean()) if Rr.any() else np.nan))
    dc = pd.DataFrame(rows)
    dc.to_csv(out / "disc_side.csv", index=False)
    print(dc.groupby(["arm", "source"]).mean(numeric_only=True).round(3).to_string())

    # 5. published split without FIVES
    rows = []
    for arm, ps in preds.items():
        for sd, p in enumerate(ps):
            srcs = [s for s in sorted(set(src[te])) if s != "fives"]
            eq = np.mean([balanced_accuracy_score(y[te & (src == s)], p[te & (src == s)]) for s in srcs])
            keep = te & (src != "fives")
            rows.append(dict(method=arm, seed=sd, pooled_nofives=balanced_accuracy_score(y[keep], p[keep]), eq_nofives=eq,
                             pooled_all=balanced_accuracy_score(y[te], p[te]),
                             eq_all=np.mean([balanced_accuracy_score(y[te & (src == s)], p[te & (src == s)]) for s in sorted(set(src[te]))])))
    pd.DataFrame(rows).to_csv(out / "nofives_lotus.csv", index=False)
    print(pd.DataFrame(rows).groupby("method").mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
