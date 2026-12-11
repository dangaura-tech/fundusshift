"""Response to the second review (camera-ready), on saved MedSigLIP features (CPU). Rules written before the run.

aug  More glaucoma sites on the development side. LAG, and LAG + ORIGA (N and G, both assessed for glaucoma), are added to
     the development side of every partition (published split with seeds 0/1000/2000, and the 50 rotations with seed k):
     random 90/10 train/validation, never calibration or test. LOTUS is retrained; scored on the benchmark test, Chakshu,
     and the external cohorts not added (Drishti-GS1 always, ORIGA when not added). Question: does the glaucoma gap close
     with more glaucoma sources, as the paper argues?
drop Within-rotation check of site support (added after the second review): in every rotation with at least three
     glaucoma sources on the development side, the glaucoma images of one of them are removed from train/validation in
     turn and LOTUS is retrained (seed k); the test side is unchanged, unlike the between-rotation grouping of Fig. 3b.
dg   Domain generalization on the same frozen encoder. ERM, Group DRO (groups = development sources) and CORAL (hidden
     covariance alignment across sources) on a one-hidden-layer MLP over frozen MedSigLIP image embeddings, class-balanced,
     epoch by validation bAcc; 50 rotations (seed k) and the published split (3 seeds). Question: is "no cheap fix" an
     encoder effect?

python -m experiments.review3 aug|dg --root ../fundusshift_v1_data --ext results/external_glaucoma --out results/review3 --worker 0 --workers 12
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .institution import full_scope
from .lotus_plus import BANKS, arms, load, resume
from .revision_runs import assign, evaluate
from .supplement import draw_splits

torch.set_num_threads(1)


def load_all(root, ext):
    t, M, E, Tb = load(root)
    e = pd.read_csv(Path(ext) / "external_glaucoma.csv")
    f = Path(ext) / "features"
    Me = np.load(f / "mean3_last.npy").astype(np.float32)
    Fe = np.load(f / "medsiglip_pooled.npy").astype(np.float32)
    Ee = Fe / np.linalg.norm(Fe, axis=1, keepdims=True)
    Tbe = [np.load(f / f"logits_medsiglip_{b}.npy").astype(np.float32) for b in BANKS]
    F = np.load(Path(root) / "runs" / "features" / "medsiglip.npy").astype(np.float32)
    A = dict(M=np.concatenate([M, Me]), E=np.concatenate([E, Ee]), F=np.concatenate([F, Fe]), Tb=[np.concatenate([a, b]) for a, b in zip(Tb, Tbe)],
             y=np.concatenate([t.y.to_numpy(), e.y.to_numpy()]), src=np.concatenate([t.source.to_numpy(), e.source.to_numpy()]).astype(object),
             scope=np.concatenate([t.normal_scope.to_numpy(), np.full(len(e), "full")]).astype(object), n0=len(t))
    return t, e, A


def extend(sp, sub, te, n_ext):
    return (np.concatenate([sp, np.full(n_ext, "external", dtype=object)]), np.concatenate([sub, np.full(n_ext, "", dtype=object)]),
            np.concatenate([te, np.zeros(n_ext, bool)]))


def ext_auroc(z, y, src, cohorts):
    out = {}
    for c in cohorts:
        m = src == c
        P = np.exp(z[m] - z[m].max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        out[f"auroc_{c}"] = roc_auc_score(y[m] == 2, P[:, 2])
    return out


def tasks(t):
    sp = draw_splits(t, 50)
    return [(0, sp[0], sd) for sd in (0, 1000, 2000)] + [(k, sp[k], k) for k in range(1, 51)]


def aug(a):
    t, e, A = load_all(a.root, a.ext)
    y, src, scope, n0 = A["y"], A["src"], A["scope"], A["n0"]
    ch = np.concatenate([t.split.to_numpy() == "test_ood", np.zeros(len(e), bool)])
    f = Path(a.out) / f"aug_w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["split", "seed"])
    for i, (k, test, seed) in enumerate(tasks(t)):
        if i % a.workers != a.worker or (k, seed) in done:
            continue
        sp0, sub0, te0 = assign(t, k, test, k)
        for add in [(), ("lag",), ("lag", "origa")]:
            sp, sub, te = extend(sp0, sub0, te0, len(e))
            rng = np.random.default_rng(seed + 17)
            for c in add:
                idx = np.flatnonzero(src == c)
                sp[idx] = np.where(rng.random(len(idx)) < .9, "train", "validation")
            tr, va = sp == "train", sp == "validation"
            Z, _ = arms(A["M"], A["E"], A["Tb"], y, src, tr, va, seed, ["L0"])
            z = Z["L0"]
            held = [c for c in ("drishti_gs1", "origa", "lag") if c not in add]
            rows.append(dict(split=k, seed=seed, added="+".join(add) or "none", test_sources="|".join(test),
                             **evaluate(z, y, src, sp, sub, te, ch, test), **full_scope(z, y, src, te, scope), **ext_auroc(z, y, src, held)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("aug", k, seed, [round(r["test_bacc"], 3) for r in rows[-3:]], [round(r["recall_G"], 3) for r in rows[-3:]], flush=True)


def drop(a):
    t, M, E, Tb = load(a.root)
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    ch = t.split.to_numpy() == "test_ood"
    f = Path(a.out) / f"drop_w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["split", "seed"])
    for i, (k, test, seed) in enumerate(tasks(t)):
        if k == 0 or i % a.workers != a.worker or (k, seed) in done:
            continue
        sp, sub, te = assign(t, k, test, k)
        dev = np.isin(sp, ["train", "validation"])
        gs = sorted(set(src[dev & (y == 2)]))
        if len(gs) < 3:
            continue
        for g in ["none"] + gs:
            tr, va = sp == "train", sp == "validation"
            if g != "none":
                rm = (src == g) & (y == 2)
                tr, va = tr & ~rm, va & ~rm
            Z, _ = arms(M, E, Tb, y, src, tr, va, seed, ["L0"])
            rows.append(dict(split=k, seed=seed, dropped=g, n_glauc_sources=len(gs) - (g != "none"), test_sources="|".join(test),
                             **evaluate(Z["L0"], y, src, sp, sub, te, ch, test)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("drop", k, len(gs), [round(r["recall_G"], 3) for r in rows[-len(gs) - 1:]], flush=True)


class MLP(torch.nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(.1))
        self.c = torch.nn.Linear(h, 3)

    def forward(self, x):
        h = self.f(x)
        return self.c(h), h


def fit_dg(X, y, g, tr, va, method, seed, epochs=15, bs=512, lr=1e-3, wd=1e-4, eta=.01, lam=1.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MLP(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    itr = np.flatnonzero(tr)
    cw = torch.tensor(len(itr) / (3 * np.bincount(y[itr], minlength=3).clip(1)), dtype=torch.float32)
    groups = np.unique(g[itr])
    gi = {s: j for j, s in enumerate(groups)}
    q = torch.ones(len(groups)) / len(groups)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    best, state = -1, None
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(itr), max(1, len(itr) // bs)):
            out, h = net(Xt[b])
            ce = torch.nn.functional.cross_entropy(out, yt[b], weight=cw, reduction="none")
            gb = np.array([gi[s] for s in g[b]])
            if method == "erm":
                loss = ce.mean()
            elif method == "groupdro":
                gl = torch.stack([ce[torch.tensor(gb == j)].mean() if (gb == j).any() else torch.tensor(0.) for j in range(len(groups))])
                with torch.no_grad():
                    q = q * torch.exp(eta * gl)
                    q = q / q.sum()
                loss = (q * gl).sum()
            else:   # coral
                pen, cs = 0., []
                for j in np.unique(gb):
                    m = torch.tensor(gb == j)
                    if m.sum() > 8:
                        hj = h[m] - h[m].mean(0)
                        cs.append(hj.T @ hj / (m.sum() - 1))
                for u in range(len(cs)):
                    for v in range(u + 1, len(cs)):
                        pen = pen + ((cs[u] - cs[v]) ** 2).mean()
                npair = max(1, len(cs) * (len(cs) - 1) // 2)
                loss = ce.mean() + lam * pen / npair
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xt[torch.tensor(np.flatnonzero(va))])[0].argmax(1).numpy()
        s = balanced_accuracy_score(y[va], pv)
        if s > best:
            best, state = s, {k_: v_.clone() for k_, v_ in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net(Xt)[0].numpy().astype(np.float32)


def dg(a):
    t, M, E, Tb = load(a.root)
    F = np.load(Path(a.root) / "runs" / "features" / "medsiglip.npy").astype(np.float32)
    y, src, scope = t.y.to_numpy(), t.source.to_numpy(), t.normal_scope.to_numpy()
    ch = t.split.to_numpy() == "test_ood"
    f = Path(a.out) / f"dg_w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["split", "seed"])
    for i, (k, test, seed) in enumerate(tasks(t)):
        if i % a.workers != a.worker or (k, seed) in done:
            continue
        sp, sub, te = assign(t, k, test, k)
        tr, va = sp == "train", sp == "validation"
        X = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
        for m in ["erm", "groupdro", "coral"]:
            z = fit_dg(X, y, src, tr, va, m, seed)
            rows.append(dict(split=k, seed=seed, method=m, test_sources="|".join(test), **evaluate(z, y, src, sp, sub, te, ch, test), **full_scope(z, y, src, te, scope)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("dg", k, seed, [round(r["test_bacc"], 3) for r in rows[-3:]], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["aug", "dg", "drop"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--ext", default="results/external_glaucoma")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"aug": aug, "dg": dg, "drop": drop}[a.cmd](a)


if __name__ == "__main__":
    main()
