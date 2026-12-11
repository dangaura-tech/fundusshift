"""Camera-ready analyses asked for in review (CPU only; saved result tables, plus the published-split nested selection).

regret     Finding 1 restated without range restriction: within each setting, test bAcc of the validation-selected configuration
           against the best and the median configuration on test (from results/full_eval/views.csv.gz, as in Fig. 2).
pubnested  Nested selection on the published split (k = 0): the nine ablation arms of revision_runs are scored by leave-one-source-out
           on the seven development sources (seed 0, the same rule as results/extra/nested), and the chosen arm's saved published-split
           logits (results/revision/final) give its test row. Reads no test row for the choice.
srcboot    Source-cluster bootstrap for the main rotation contrasts: per (rotation, source) bAcc differences, sources resampled with
           replacement (14 clusters), 5,000 draws; reports the mean equal-source difference and its 95% interval.

python -m experiments.camera_ready regret
python -m experiments.camera_ready pubnested --root ../fundusshift_v1_data
python -m experiments.camera_ready srcboot
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

OUT = Path("results/camera_ready")


def regret(a):
    v = pd.read_csv("results/full_eval/views.csv.gz", low_memory=False)
    v["config"] = v.config.fillna("")
    fam = ["finetune", "linear-probe", "mlp-probe", "16-shot-probe", "zero-shot", "coop", "coop-ctxinit", "coop-lp", "tip-adapter", "tip-adapter-f", "erm", "groupdro", "coral", "swad", "wise-ft"]
    m = v[(v.posthoc == "none") & ~v.setting.str.endswith("+ens") & (v.model != "flair") & v.setting.isin(fam)]
    g = lambda view: m[m["view"] == view].groupby(["setting", "model", "config"]).bacc.mean()
    sc = pd.concat([g("validation").rename("val"), g("test").rename("test"), g("chaksu").rename("chaksu")], axis=1).dropna().reset_index()
    rows = []
    for s, d in list(sc.groupby("setting")) + [("all", sc)]:
        sel = d.loc[d.val.idxmax()]
        rng = np.random.default_rng(0)
        rand = np.array([d.test.iloc[rng.integers(len(d))] for _ in range(5000)])
        rows.append(dict(setting=s, n=len(d), val_selected_test=sel.test, best_test=d.test.max(), median_test=d.test.median(), regret=d.test.max() - sel.test,
                         rank_of_selected=int((d.test > sel.test).sum()) + 1, selected_beats_random=float((sel.test > rand).mean()),
                         val_selected_chaksu=sel.chaksu, best_chaksu=d.chaksu.max()))
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "regret.csv", index=False)
    print(r.round(3).to_string())


def pubnested(a):
    from .revision_runs import ARMS, assign
    from .scope import load as sload, pipeline
    from .supplement import draw_splits
    from .revision_runs import evaluate

    class A:  # scope.load expects paths
        bench, strata, zeroshot = f"{a.root}/data/bench", f"{a.root}/data/strata", f"{a.root}/runs/medsiglip"
    t, M, Tb = sload(A)
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    splits = draw_splits(t, 50)
    sp, sub, te = assign(t, 0, splits[0], 0)
    tr0, va0 = sp == "train", sp == "validation"
    X = (M - M[tr0].mean(0)) / (M[tr0].std(0) + 1e-6)
    rows = []
    for arm in ([] if (OUT / "pubnested_dev.csv").exists() else ARMS):
        for s in sorted(set(src[tr0])):
            tr, va, held = tr0 & (src != s), va0 & (src != s), (tr0 | va0) & (src == s)
            if len(np.unique(y[tr])) < 3:
                continue
            Z = pipeline(X, y, scope, src, tr, va, Tb, "exact", 0, **ARMS[arm])
            rows.append(dict(arm=arm, held=s, bacc=balanced_accuracy_score(y[held], Z[held].argmax(1))))
        print("pubnested", arm, flush=True)
    d = pd.DataFrame(rows) if rows else pd.read_csv(OUT / "pubnested_dev.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pubnested_dev.csv", index=False)
    rank = d.groupby("arm").bacc.mean().sort_values(ascending=False)
    chosen = rank.index[0]
    ch = t.split.to_numpy() == "test_ood"
    res = []
    for sd in (0, 1, 2):
        for arm in sorted({chosen, "no_projection"}):
            # identical to results/revision/final/{arm}_s{sd}.npy (same pipeline and seed k + 1000 sd with k = 0; reproduction checked)
            Z = pipeline(X, y, scope, src, tr0, va0, Tb, "exact", 1000 * sd, **ARMS[arm]).astype(np.float32)
            r = evaluate(Z, y, src, sp, sub, te, ch, splits[0])
            res.append(dict(arm=arm, chosen=arm == chosen, seed=sd, test_bacc=r["test_bacc"], eq_src=r["test_bacc_source_equal"], ece_ts=r["ece_ts"],
                            recall_G=r["recall_G"], chaksu_bacc=r["chaksu_bacc"]))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "pubnested_test.csv", index=False)
    print(rank.round(4).to_string())
    print(res.groupby("arm")[["test_bacc", "eq_src", "ece_ts", "recall_G", "chaksu_bacc"]].mean().round(3).to_string())


def per_source(df):
    cols = [c for c in df.columns if c.startswith("src_bacc:")]
    long = df.melt(id_vars=["split"], value_vars=cols, var_name="source", value_name="bacc").dropna()
    long["source"] = long.source.str.replace("src_bacc:", "", regex=False)
    return long.set_index(["split", "source"]).bacc


def method_tables(extra=None):
    rev = pd.concat([pd.read_csv(f) for f in glob.glob("results/revision/rotation/w*.csv")])
    rev = rev[(rev.split > 0) & (rev.seed == 0)]
    rb = pd.concat([pd.read_csv(f) for f in glob.glob("results/review_baselines/rotation_w*.csv")])
    rb = rb[rb.split > 0]
    T = {"LOTUS": rev[rev.arm == "no_projection"], "LP": rb[rb.variant == "lp"], "LP+text": rb[rb.variant == "lp_text"],
         "single head (same recipe)": rev[rev.arm == "single_head"]}
    n = pd.concat([pd.read_csv(f) for f in glob.glob("results/extra/nested/w*.csv")])
    ch = n.groupby(["split", "arm"]).bacc.mean().reset_index().sort_values("bacc").groupby("split").tail(1).set_index("split").arm
    T["LOTUS nested (old arms)"] = pd.concat([rev[(rev.split == k) & (rev.arm == a_)] for k, a_ in ch.items()])
    if extra:
        T.update(extra)
    return T


def boot(A, B, draws=5000, seed=0):
    d = (A - B).dropna().reset_index()
    d.columns = ["split", "source", "diff"]
    srcs = d.source.unique()
    per = d.groupby("source")["diff"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    est = d["diff"].mean()
    bs = []
    for _ in range(draws):
        s = rng.choice(srcs, len(srcs), replace=True)
        p = per.loc[s]
        bs.append(p["sum"].sum() / p["count"].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi, len(srcs)


def srcboot(a, extra=None, pairs=None):
    T = method_tables(extra)
    S = {k: per_source(v) for k, v in T.items()}
    pairs = pairs or [("LOTUS", "LP"), ("LOTUS", "LP+text"), ("LOTUS", "single head (same recipe)"), ("LOTUS nested (old arms)", "LP"), ("LOTUS nested (old arms)", "LP+text")]
    rows = []
    for x, z in pairs:
        est, lo, hi, ns = boot(S[x], S[z])
        rows.append(dict(contrast=f"{x} - {z}", diff_eqsrc=est, lo95=lo, hi95=hi, n_sources=ns))
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / ("srcboot.csv" if extra is None else "srcboot_plus.csv"), index=False)
    print(r.round(4).to_string())
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["regret", "pubnested", "srcboot"])
    ap.add_argument("--root", default="../fundusshift_v1_data")
    a = ap.parse_args(argv)
    {"regret": regret, "pubnested": pubnested, "srcboot": srcboot}[a.cmd](a)


if __name__ == "__main__":
    main()
