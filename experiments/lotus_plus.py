"""LOTUS+ candidates for the camera-ready (plan: paper/review_notes/plan_lotus_plus.md, written before any run). CPU only, from saved features.

Arms (all on frozen MedSigLIP; L0 is LOTUS = revision_runs arm "no_projection"):
  L0      LOTUS: leave-one-source-out bag of class-balanced linear heads on mean tokens, fused 1/2-1/2 with three zero-shot banks.
  A1      OSS, out-of-source stacking: z = a R(z_heads) + c R(z_text) + b, fitted by class-balanced NLL on out-of-source predictions
          (every development row scored by the bag head that never saw its source); no calibration split is used for the fusion.
  A2      OSS with a disagreement gate: a and c are linear in u(x), the spread of the bag heads on that image (exploratory).
  A4      LOTUS heads with class-by-source balanced sampling (each class equal, each source equal within a class).
  A4o     A1 on the A4 heads.
  A3_l    Text-anchored bag (TAH): heads on the 1152-d MedSigLIP image embedding, initialised at the zero-shot text classifier
          (recovered by least squares from the saved zero-shot logits on training rows) with an L2 pull of relative strength l.
  A3o_l   A1 on the A3_l heads plus text.

dev       leave-one-development-source-out on the published split, seeds 0-2; reads no test row.
rotation  the 50 source rotations (and k = 0), seed 0: every arm evaluated with revision_runs.evaluate; L0 must reproduce
          results/revision/rotation exactly.
nested    per rotation, leave-one-source-out on the development side for the new arms (the nine old arms are in results/extra/nested).

python -m experiments.lotus_plus dev      --root ../fundusshift_v1_data --out results/lotus_plus --worker 0 --workers 1
python -m experiments.lotus_plus rotation --root ../fundusshift_v1_data --out results/lotus_plus --worker 0 --workers 1
python -m experiments.lotus_plus nested   --root ../fundusshift_v1_data --out results/lotus_plus --worker 0 --workers 1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from .data import load_table
from .revision_runs import assign, evaluate
from .scope import fit_head, label_sets
from .strata_gate4 import BANKS
from .strata_gate7 import scaled
from .supplement import draw_splits

K = 3
LAMBDAS = (0.1, 1.0, 10.0)
torch.set_num_threads(1)


# ---------------------------------------------------------------- data
def load(root):
    root = Path(root)
    t, _ = load_table(root / "data" / "bench")
    M = np.load(root / "data" / "strata" / "mean3_medsiglip.npy")[:, 2].astype(np.float32)
    E = np.load(root / "runs" / "features" / "medsiglip.npy").astype(np.float32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    Tb = [np.load(root / "runs" / "medsiglip" / f"logits_medsiglip_{b}.npy").astype(np.float32) for b in BANKS]
    return t, M, E, Tb


def standardize(M, tr):
    return (M - M[tr].mean(0)) / (M[tr].std(0) + 1e-6)


def text_prototype(E, Tb, rows):
    """Linear classifier (W, beta) on the normalised image embedding that reproduces the mean zero-shot logits, by least squares on rows."""
    Z = np.mean([b - b.mean(1, keepdims=True) for b in Tb], 0)
    A = np.c_[E[rows], np.ones(rows.sum())]
    sol, *_ = np.linalg.lstsq(A, Z[rows], rcond=None)
    W, beta = sol[:-1].T, sol[-1]
    r2 = 1 - ((A @ sol - Z[rows]) ** 2).sum() / ((Z[rows] - Z[rows].mean(0)) ** 2).sum()
    return W.astype(np.float32), beta.astype(np.float32), float(r2)


# ---------------------------------------------------------------- heads
def weights(y, src, mode):
    if mode == "class":
        return 1 / np.bincount(y, minlength=K)[y]
    w = np.zeros(len(y))
    for c in range(K):
        m = y == c
        ss = np.unique(src[m])
        for s in ss:
            mm = m & (src == s)
            w[mm] = 1 / (len(ss) * mm.sum())
    return w


def fit_anchored(X, y, w, Xv, yv, W0, b0, lam, seed, eps=.1, epochs=12, bs=64, lr=3e-4, wd=0.):
    """LOTUS recipe on a head initialised at (W0, b0) with penalty lam * ||W - W0||^2 / ||W0||^2 (CLAP-style anchor)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    h = torch.nn.Linear(X.shape[1], K)
    with torch.no_grad():
        h.weight.copy_(torch.tensor(W0))
        h.bias.copy_(torch.tensor(b0))
    W0t, n0 = torch.tensor(W0), float((W0 ** 2).sum())
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    Xt, yt, Xvt = torch.tensor(X), torch.tensor(y), torch.tensor(Xv)
    with torch.no_grad():
        best, state = balanced_accuracy_score(yv, h(Xvt).argmax(1).numpy()), {k: x.clone() for k, x in h.state_dict().items()}
    for _ in range(epochs):
        idx = rng.choice(len(X), len(X), replace=True, p=w / w.sum())
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            lp = torch.log_softmax(h(Xt[b]), 1)
            loss = -(1 - eps) * lp[torch.arange(len(b)), yt[b]].mean() - eps * lp.mean() + lam * ((h.weight - W0t) ** 2).sum() / n0
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = balanced_accuracy_score(yv, h(Xvt).argmax(1).numpy())
        if v > best:
            best, state = v, {k: x.clone() for k, x in h.state_dict().items()}
    h.load_state_dict(state)
    return h.eval()


def bag(X, y, src, tr, va, seed, mode="class", anchor=None):
    """Leave-one-source-out bag: returns list of (left-out source, R-scaled logits for every row)."""
    out = []
    for o in [o for o in sorted(set(src[tr])) if len(np.unique(y[tr & (src != o)])) == K]:
        m, vo = tr & (src != o), va & (src != o)
        w = weights(y[m], src[m], mode)
        if anchor is None:
            h = fit_head(X[m], np.eye(K, dtype=bool)[y[m]], y[m], w, X[vo], y[vo], seed)
        else:
            W0, b0, lam = anchor
            h = fit_anchored(X[m], y[m], w, X[vo], y[vo], W0, b0, lam, seed)
        with torch.no_grad():
            out.append((o, scaled(h(torch.tensor(X)).numpy(), va)))
    return out


# ---------------------------------------------------------------- stacking
def oob(heads, src, rows):
    """Out-of-source logits: each row in `rows` scored by the head that left its source out; mask of rows that have one."""
    Z = np.zeros((len(src), K), np.float32)
    have = np.zeros(len(src), bool)
    for o, z in heads:
        m = rows & (src == o)
        Z[m], have[m] = z[m], True
    return Z, have


def spread(heads):
    S = np.stack([z for _, z in heads])
    return S.std(0).mean(1)


MIN_OOB = 20


def fit_stack(H, Tm, y, rows, u=None, iters=300):
    """Class-balanced NLL fit of z = a H + c Tm + b (a, c scalars, b in R^K); with u, a = a0 + a1 u and c = c0 + c1 u.
    If the out-of-source rows hold fewer than MIN_OOB rows of some class (a class whose only source cannot be left out), the class
    offsets are not identifiable and the arm falls back to the LOTUS fusion 1/2 H + 1/2 Tm (params reported as 'fallback')."""
    if np.bincount(y[rows], minlength=K).min() < MIN_OOB:
        return (lambda Hx, Tx, ux=None: (.5 * Hx + .5 * Tx).astype(np.float32)), np.array([np.nan])
    Ht, Tt, yt = torch.tensor(H[rows]), torch.tensor(Tm[rows]), torch.tensor(y[rows])
    ut = torch.tensor(u[rows]) if u is not None else None
    cw = torch.tensor(1 / np.bincount(y[rows], minlength=K).clip(1), dtype=torch.float32)
    p = torch.zeros(4 + K)
    p.data[0], p.data[2] = 1., 1.
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=.5, max_iter=iters, line_search_fn="strong_wolfe")

    def logits(Hx, Tx, ux):
        a, c = p[0], p[2]
        if ux is not None:
            a, c = a + p[1] * ux[:, None], c + p[3] * ux[:, None]
        return a * Hx + c * Tx + p[4:]

    def closure():
        opt.zero_grad()
        lp = torch.log_softmax(logits(Ht, Tt, ut), 1)
        loss = -(cw[yt] * lp[torch.arange(len(yt)), yt]).sum() / cw[yt].sum()
        loss.backward()
        return loss
    opt.step(closure)
    q = p.detach()
    return lambda Hx, Tx, ux=None: (logits(torch.tensor(Hx), torch.tensor(Tx), torch.tensor(ux) if ux is not None else None)).detach().numpy(), q.numpy()


# ---------------------------------------------------------------- arms
def arms(M, E, Tb, y, src, tr, va, seed, which):
    """Logits for every row for each requested arm. Shared heads are trained once."""
    Tm = np.mean([scaled(b, va) for b in Tb], 0)
    X = standardize(M, tr)
    dev_rows = tr | va
    out, info = {}, {}
    need = set(which)
    if need & {"L0", "A1", "A2"}:
        hs = bag(X, y, src, tr, va, seed)
        Hm = scaled(np.mean([z for _, z in hs], 0), va)
        if "L0" in need:
            out["L0"] = .5 * np.mean([z for _, z in hs], 0) + .5 * Tm
        Ho, have = oob(hs, src, dev_rows)
        if "A1" in need:
            f, q = fit_stack(Ho, Tm, y, have)
            out["A1"], info["A1"] = f(Hm, Tm), q
        if "A2" in need:
            u = spread(hs)
            u = (u - u[va].mean()) / (u[va].std() + 1e-6)
            f, q = fit_stack(Ho, Tm, y, have, u.astype(np.float32))
            out["A2"], info["A2"] = f(Hm, Tm, u.astype(np.float32)), q
    if need & {"A4", "A4o"}:
        hs = bag(X, y, src, tr, va, seed, mode="source")
        if "A4" in need:
            out["A4"] = .5 * np.mean([z for _, z in hs], 0) + .5 * Tm
        if "A4o" in need:
            Ho, have = oob(hs, src, dev_rows)
            f, q = fit_stack(Ho, Tm, y, have)
            out["A4o"], info["A4o"] = f(scaled(np.mean([z for _, z in hs], 0), va), Tm), q
    lams = [lam for lam in LAMBDAS if f"A3_{lam:g}" in need or f"A3o_{lam:g}" in need]
    if lams:
        W0, b0, r2 = text_prototype(E, Tb, tr)
        info["text_r2"] = r2
        for lam in lams:
            hs = bag(E, y, src, tr, va, seed, anchor=(W0, b0, lam))
            if f"A3_{lam:g}" in need:
                out[f"A3_{lam:g}"] = np.mean([z for _, z in hs], 0)
            if f"A3o_{lam:g}" in need:
                Ho, have = oob(hs, src, dev_rows)
                f, q = fit_stack(Ho, Tm, y, have)
                out[f"A3o_{lam:g}"], info[f"A3o_{lam:g}"] = f(scaled(np.mean([z for _, z in hs], 0), va), Tm), q
    return {k: v.astype(np.float32) for k, v in out.items()}, info


ALL = ["L0", "A1", "A2", "A4", "A4o"] + [f"A3_{l:g}" for l in LAMBDAS] + [f"A3o_{l:g}" for l in LAMBDAS]


# ---------------------------------------------------------------- commands
def score(z, y):
    pred = z.argmax(1)
    p = torch.softmax(torch.tensor(z), 1).numpy()
    return dict(bacc=balanced_accuracy_score(y, pred), nll=float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
                recall_G=float((pred[y == 2] == 2).mean()) if (y == 2).any() else np.nan, false_G=float((pred[y != 2] == 2).mean()) if (y != 2).any() else np.nan)


def resume(f, keys):
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    return rows, {tuple(r[k] for k in keys) for r in rows}


def dev(a):
    t, M, E, Tb = load(a.root)
    sp, y, src = t.split.to_numpy(), t.y.to_numpy(), t.source.to_numpy()
    tr0, va0 = sp == "train", sp == "validation"
    f = Path(a.out) / "dev" / f"w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["held", "seed"])
    tasks = [(s, sd) for s in sorted(set(src[tr0])) for sd in a.seeds]
    for i, (s, sd) in enumerate(tasks):
        if i % a.workers != a.worker or (s, sd) in done:
            continue
        tr, va, held = tr0 & (src != s), va0 & (src != s), (tr0 | va0) & (src == s)
        Z, info = arms(M, E, Tb, y, src, tr, va, sd, a.arms)
        for arm, z in Z.items():
            rows.append(dict(held=s, seed=sd, arm=arm, n=int(held.sum()), **score(z[held], y[held]),
                             params=" ".join(f"{v:.3f}" for v in info.get(arm, [])), text_r2=info.get("text_r2", np.nan)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("dev", s, sd, flush=True)


def rotation(a):
    t, M, E, Tb = load(a.root)
    y, src = t.y.to_numpy(), t.source.to_numpy()
    ch = t.split.to_numpy() == "test_ood"
    splits = draw_splits(t, 50)
    f = Path(a.out) / "rotation" / f"w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["split"])
    for k in range(len(splits)):
        if k % a.workers != a.worker or (k,) in done:
            continue
        sp, sub, te = assign(t, k, splits[k], k)
        tr, va = sp == "train", sp == "validation"
        Z, info = arms(M, E, Tb, y, src, tr, va, k, a.arms)
        for arm, z in Z.items():
            rows.append(dict(split=k, seed=0, arm=arm, test_sources="|".join(splits[k]), params=" ".join(f"{v:.3f}" for v in info.get(arm, [])),
                             **evaluate(z, y, src, sp, sub, te, ch, splits[k])))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("rotation", k, flush=True)


def nested(a):
    t, M, E, Tb = load(a.root)
    y, src = t.y.to_numpy(), t.source.to_numpy()
    splits = draw_splits(t, 50)
    f = Path(a.out) / "nested" / f"w{a.worker}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, done = resume(f, ["split", "held"])
    tasks = []
    for k in range(1, len(splits)):
        sp, _, _ = assign(t, k, splits[k], k)
        tasks += [(k, s) for s in sorted(set(src[sp == "train"]))]
    for i, (k, s) in enumerate(tasks):
        if i % a.workers != a.worker or (k, s) in done:
            continue
        sp, _, _ = assign(t, k, splits[k], k)
        tr0, va0 = sp == "train", sp == "validation"
        tr, va, held = tr0 & (src != s), va0 & (src != s), (tr0 | va0) & (src == s)
        if len(np.unique(y[tr])) < K or not va.any():
            continue
        Z, _ = arms(M, E, Tb, y, src, tr, va, k, a.arms)
        for arm, z in Z.items():
            pred = z[held].argmax(1)
            rows.append(dict(split=k, arm=arm, held=s, n=int(held.sum()), bacc=balanced_accuracy_score(y[held], pred),
                             recall_G=float((pred[y[held] == 2] == 2).mean()) if (y[held] == 2).any() else np.nan))
        pd.DataFrame(rows).to_csv(f, index=False)
        print("nested", k, s, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "rotation", "nested"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=ALL)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"dev": dev, "rotation": rotation, "nested": nested}[a.cmd](a)


if __name__ == "__main__":
    main()
