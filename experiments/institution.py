"""Response to review (camera-ready): institution overlap and label scope, on saved MedSigLIP features (CPU).

FIVES and GRAPE were both collected at the Second Affiliated Hospital of Zhejiang University (Jin et al. 2022; Huang et al. 2023),
so on the published split one acquisition institution spans development (GRAPE) and test (FIVES).

rotation  two protocols, seed 0, LOTUS (L0), the MedSigLIP linear probe (LP) and LP fused with the same text (LP + text):
          orig  the 50 published source rotations (draw_splits seed 0); L0 must reproduce results/lotus/rotation_lotus.csv
          inst  50 new rotations drawn with FIVES and GRAPE tied to the same side (13 institution units, seed 1)
          Every row also carries full-scope metrics: test normals from DR-only sources are dropped, so N means assessed for
          both diseases (protocol written before this run; DR and glaucoma images are kept).

python -m experiments.institution rotation --root ../fundusshift_v1_data --out results/institution --worker 0 --workers 10
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from .data import balanced_weights, load_table
from .lotus_plus import arms, load, resume
from .probe_calib import train_head
from .revision_runs import assign, evaluate
from .strata_gate7 import scaled
from .supplement import draw_splits

torch.set_num_threads(1)
TIE = ("fives", "grape")


def draw_tied(t, n, seed=1):
    use = t[t.split.isin(["train", "validation", "calibration", "test"])]
    classes_of = use.groupby("source").y.agg(lambda v: set(v)).to_dict()
    sources = sorted(classes_of)
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        test = tuple(sorted(rng.choice(sources, 7, replace=False).tolist()))
        dev = [s for s in sources if s not in test]
        if (TIE[0] in test) != (TIE[1] in test) or test in seen:
            continue
        if set().union(*[classes_of[s] for s in dev]) != {0, 1, 2} or set().union(*[classes_of[s] for s in test]) != {0, 1, 2}:
            continue
        seen.add(test)
        out.append(test)
    return out


def full_scope(z, y, src, te, scope):
    """bAcc and equal-source bAcc on test with DR-only normals removed; N->G rate on those removed normals."""
    keep = te & ~((y == 0) & (scope == "dr_only"))
    pred = z.argmax(1)
    eq = [balanced_accuracy_score(y[keep & (src == s)], pred[keep & (src == s)]) for s in np.unique(src[keep])]
    dro = te & (y == 0) & (scope == "dr_only")
    return dict(fs_bacc=balanced_accuracy_score(y[keep], pred[keep]), fs_eq=float(np.mean(eq)), fs_n_sources=len(eq),
                fs_recall_N=float((pred[keep & (y == 0)] == 0).mean()) if (keep & (y == 0)).any() else np.nan,
                dronly_N_to_G=float((pred[dro] == 2).mean()) if dro.any() else np.nan)


def rotation(a):
    t, M, E, Tb = load(a.root)
    F = np.load(Path(a.root) / "runs" / "features" / "medsiglip.npy").astype(np.float32)
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    ch = t.split.to_numpy() == "test_ood"
    tasks = [("orig", k, s, k) for k, s in enumerate(draw_splits(t, 50)) if k > 0]
    tasks += [("inst", j + 1, s, 1000 + j + 1) for j, s in enumerate(draw_tied(t, 50))]
    f = Path(a.out) / f"rotation_w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["protocol", "split"])
    for i, (proto, k, test, seed) in enumerate(tasks):
        if i % a.workers != a.worker or (proto, k) in done:
            continue
        sp, sub, te = assign(t, k, test, seed)
        tr, va = sp == "train", sp == "validation"
        Z, _ = arms(M, E, Tb, y, src, tr, va, seed if proto == "inst" else k, ["L0"])
        X = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
        head = train_head(X[tr], y[tr], balanced_weights(y[tr].tolist()), X[va], y[va], "ce", seed)
        with torch.no_grad():
            LP = head(torch.tensor(X)).numpy().astype(np.float32)
        Z["LP"] = LP
        Z["LP_text"] = (.5 * scaled(LP, va) + .5 * np.mean([scaled(b, va) for b in Tb], 0)).astype(np.float32)
        for arm, z in Z.items():
            rows.append(dict(protocol=proto, split=k, arm=arm, test_sources="|".join(test),
                             **evaluate(z, y, src, sp, sub, te, ch, test), **full_scope(z, y, src, te, scope)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(proto, k, {r["arm"]: round(r["test_bacc"], 3) for r in rows[-3:]}, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rotation"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"rotation": rotation}[a.cmd](a)


if __name__ == "__main__":
    main()
