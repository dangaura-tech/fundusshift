"""Per-source reliability and label-harmonization sensitivity over the 50 source rotations (asked in review), CPU only, from saved features.

For each rotation k (seed 0) LOTUS (revision_runs arm "no_projection") is refit exactly as in Table 6, then:
  sources   one row per held-out test source: bAcc, ECE before TS, after TS on Cal-A and after an oracle TS fitted on that source's own
            test labels (diagnostic only, not a deployable setting), Brier, NLL, coverage and selective risk at the Cal-B threshold for
            80% coverage, LAC coverage at nominal 0.90.
  variants  pooled metrics for three label protocols: as published ("lotus"); "strict_normal", dropping from development every normal
            image whose source graded DR only (normal_scope == dr_only); "no_unreported_G", dropping the development glaucoma images of
            Bangladesh Eye, whose glaucoma standard is unreported. Each is also scored on full-scope test sources only (bacc_fullscope)
            and with scope-aware bAcc (a DR-only normal predicted G is not counted wrong).
python -m experiments.sourcewise --root ~/fundusshift --worker 0 --workers 4
python -m experiments.sourcewise --root ~/fundusshift --summary
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .calib import Calibrator, ece
from .data import load_table
from .full_eval import coverage_threshold, quantile
from .revision_runs import ARMS, assign, evaluate
from .scope import BANKS, K, pipeline, scope_bacc
from .supplement import draw_splits


def per_source(Z, y, src, sp, sub, te, test):
    ca, cb = (sp == "calibration") & (sub == "cal_A"), (sp == "calibration") & (sub == "cal_B")
    P, Pr = Calibrator("ts").fit(Z[ca], y[ca])(Z), Calibrator("none")(Z)
    conf, pred = P.max(1), P.argmax(1)
    cbi = np.flatnonzero(cb)
    b1 = cbi[np.random.default_rng(0).integers(0, 2, len(cbi)).astype(bool)]   # same half as revision_runs.evaluate
    thr, q = coverage_threshold(conf[b1], .8), quantile(1 - P[b1, y[b1]], .10)
    rows = []
    for s in test:
        m = te & (src == s)
        yt, Pt = y[m], P[m]
        Po = Calibrator("ts").fit(Z[m], yt)(Z[m])
        ok = conf[m] >= thr
        rows.append(dict(source=s, n=int(m.sum()), bacc=balanced_accuracy_score(yt, pred[m]), ece_raw=ece(Pr[m], yt)[0], ece_ts=ece(Pt, yt)[0],
                         ece_oracle=ece(Po, yt)[0], brier_ts=float(((Pt - np.eye(K)[yt]) ** 2).sum(1).mean()),
                         nll_ts=float(-np.log(Pt[np.arange(len(yt)), yt].clip(1e-12)).mean()), cov80=float(ok.mean()),
                         risk80=float((pred[m][ok] != yt[ok]).mean()) if ok.any() else np.nan, lac90=float(((1 - Pt[np.arange(len(yt)), yt]) <= q).mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/fundusshift")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    r = Path(a.root).expanduser()
    out = r / "results/sourcewise"
    out.mkdir(parents=True, exist_ok=True)
    if a.summary:
        s = pd.concat([pd.read_csv(f) for f in out.glob("sources_w*.csv")])
        v = pd.concat([pd.read_csv(f) for f in out.glob("variants_w*.csv")])
        print(s.groupby("source").agg(held_out=("split", "size"), **{c: (c, "mean") for c in ["bacc", "ece_raw", "ece_ts", "ece_oracle", "cov80", "risk80", "lac90"]}).round(3).to_string())
        print(v.groupby("variant")[["test_bacc", "bacc_scope", "bacc_fullscope", "ece_ts", "recall_G", "risk_test", "lac_test"]].mean().round(3).to_string())
        return
    t, _ = load_table(r / "data/bench")
    M = np.load(r / "data/strata/mean3_medsiglip.npy")[:, 2].astype(np.float32)
    Tb = [np.load(r / f"runs/medsiglip/logits_medsiglip_{b}.npy").astype(np.float32) for b in BANKS]
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    ch = t.split.to_numpy() == "test_ood"
    fs, fv = out / f"sources_w{a.worker}.csv", out / f"variants_w{a.worker}.csv"
    S = pd.read_csv(fs).to_dict("records") if fs.exists() else []
    V = pd.read_csv(fv).to_dict("records") if fv.exists() else []
    done = {(x["split"], x["variant"]) for x in V}
    for k, test in enumerate(draw_splits(t, 50)):
        if k == 0 or k % a.workers != a.worker:
            continue
        sp0, sub, te = assign(t, k, test, k)
        dev = np.isin(sp0, ["train", "validation", "calibration"])
        drop = {"lotus": np.zeros(len(t), bool), "strict_normal": dev & (scope == "dr_only") & (y == 0),
                "no_unreported_G": dev & (src == "bangladesh_eye") & (y == 2)}
        for name, d in drop.items():
            if (k, name) in done:
                continue
            sp = sp0.copy()
            sp[d] = "other"
            tr, va = sp == "train", sp == "validation"
            X = (M - M[tr].mean(0)) / (M[tr].std(0) + 1e-6)
            Z = pipeline(X, y, scope, src, tr, va, Tb, "exact", k, **ARMS["no_projection"]).astype(np.float32)
            e = evaluate(Z, y, src, sp, sub, te, ch, test)
            pred = Z.argmax(1)
            full = te & (scope == "full")
            e = {c: e[c] for c in ["test_bacc", "ece_ts", "recall_G", "risk_test", "lac_test", "chaksu_bacc"]}
            V.append(dict(split=k, variant=name, n_dropped=int(d.sum()), bacc_scope=scope_bacc(pred[te], y[te], scope[te]),
                          bacc_fullscope=balanced_accuracy_score(y[full], pred[full]), **e))
            if name == "lotus":
                S += [dict(split=k, **x) for x in per_source(Z, y, src, sp, sub, te, test)]
                pd.DataFrame(S).to_csv(fs, index=False)
            pd.DataFrame(V).to_csv(fv, index=False)
            print(k, name, round(e["test_bacc"], 4), flush=True)


if __name__ == "__main__":
    main()
