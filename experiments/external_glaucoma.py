"""External glaucoma cohorts (ORIGA, Drishti-GS1, LAG). Protocol: docs/protocol_external_glaucoma.md (written before any run).
prep     CPU  labels and raw paths from a source table (read only), benchmark crop, table external_glaucoma.csv
extract  GPU  MedSigLIP mean tokens, pooled features, zero-shot logits for the 3 banks (64-row reproduction check first)
evaluate CPU  frozen published-split models (LOTUS, initial design, zero-shot, LP, LP + text), TS on Cal-A, every metric
python -m experiments.external_glaucoma prep    --root ~/fundusshift --table <splits_final.csv> --raw <raw_master> --out <dir>
python -m experiments.external_glaucoma extract --root ~/fundusshift --out <dir>
python -m experiments.external_glaucoma evaluate --root ../fundusshift_v1_data --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N, D, G = 0, 1, 2
BANKS = ["clip_ensemble", "cupl", "descriptive_single"]
COHORTS = {"origa": ("Asia", "Singapore"), "drishti_gs1": ("Asia", "India"), "lag": ("Asia", "China")}


def prep(a):
    from PIL import Image
    from fsbench.hashing import crop_fundus
    out = Path(a.out)
    s = pd.read_csv(a.table, low_memory=False)
    s = s[s.source.isin(COHORTS) & s.label.isin(["N", "G"])]
    rows, missing = [], []
    for r in s.itertuples():
        f = Path(a.raw) / r.source / r.rel_path
        if not f.exists():   # ORIGA raw files are not kept; fall back to the stored processed copy (crop is idempotent)
            f = Path(a.processed) / r.source / f"{r.image_id}.jpg"
        if not f.exists():
            missing.append((r.source, r.image_id))
            continue
        im = Image.open(f).convert("RGB")
        c = crop_fundus(im)
        if max(c.size) > 1024:
            k = 1024 / max(c.size)
            c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
        (out / "processed" / r.source).mkdir(parents=True, exist_ok=True)
        c.save(out / "processed" / r.source / f"{r.image_id}.jpg", "JPEG", quality=95)
        rows.append(dict(source=r.source, image_id=r.image_id, orig=r.rel_path, y=N if r.label == "N" else G, native=r.native_label,
                         region=COHORTS[r.source][0], country=COHORTS[r.source][1], from_raw=str(f).startswith(str(a.raw))))
    t = pd.DataFrame(rows)
    t.to_csv(out / "external_glaucoma.csv", index=False)
    pd.DataFrame(missing, columns=["source", "image_id"]).to_csv(out / "missing.csv", index=False)
    print("missing images", pd.Series([m[0] for m in missing]).value_counts().to_dict(), flush=True)
    print(t.groupby(["source", "y"]).size().to_string(), flush=True)


def extract(a):
    import torch
    from torch import nn
    from experiments.data import ImageTable, load_table
    from experiments.followup import Medsiglip
    from experiments.prompts import bank
    r, out = Path(a.root).expanduser(), Path(a.out)
    t, classes = load_table(r / "data/bench")
    e = pd.read_csv(out / "external_glaucoma.csv")
    sg = Medsiglip().to("cuda").eval()
    proc = sg.proc
    pre = lambda im: proc.image_processor(images=im, return_tensors="pt")["pixel_values"][0]
    R = None

    def medsig(table, root):
        nonlocal R
        dl = torch.utils.data.DataLoader(ImageTable(table, root, pre), 32, num_workers=6)
        M, F = [], []
        with torch.no_grad():
            for x, _ in dl:
                x = x.to("cuda")
                h = sg.m.vision_model(pixel_values=x, output_hidden_states=True).hidden_states[-1]
                Gd = int(h.shape[1] ** .5)
                v = nn.functional.adaptive_avg_pool2d(h.reshape(len(x), Gd, Gd, -1).permute(0, 3, 1, 2), 14).permute(0, 2, 3, 1)
                if R is None:
                    R = torch.linalg.qr(torch.randn(v.shape[-1], 384, generator=torch.Generator().manual_seed(0)))[0].to(v)
                M.append((v @ R).float().cpu().numpy().astype(np.float16).astype(np.float32).mean((1, 2)))
                o = sg.m.get_image_features(pixel_values=x)
                F.append((o if torch.is_tensor(o) else o.pooler_output).float().cpu().numpy())
        return np.concatenate(M), np.concatenate(F)

    def text_logits(F):
        Xn = F / np.linalg.norm(F, axis=1, keepdims=True)
        scale = sg.m.logit_scale.exp().item()
        Z = {}
        for b in BANKS:
            W = []
            for c in classes:
                tok = proc.tokenizer(bank(b, c), padding="max_length", truncation=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o = sg.m.get_text_features(**tok)
                    o = (o if torch.is_tensor(o) else o.pooler_output).float()
                o = (o / o.norm(dim=1, keepdim=True)).mean(0)
                W.append((o / o.norm()).cpu().numpy())
            Z[b] = scale * Xn @ np.stack(W).T
        return Z
    chk = t.iloc[:64]
    Mc, Fc = medsig(chk, r / "data/processed")
    Zc = text_logits(Fc)
    rep = dict(mean3_maxabs=float(np.abs(Mc - np.load(r / "data/strata/mean3_medsiglip.npy", mmap_mode="r")[:64, 2]).max()),
               pooled_maxabs=float(np.abs(Fc - np.load(r / "runs/features/medsiglip.npy", mmap_mode="r")[:64]).max()),
               **{f"zs_{b}_maxabs": float(np.abs(Zc[b] - np.load(r / f"runs/medsiglip/logits_medsiglip_{b}.npy", mmap_mode="r")[:64]).max()) for b in BANKS})
    print("check", rep, flush=True)
    Me, Fe = medsig(e, out / "processed")
    f = out / "features"
    f.mkdir(exist_ok=True)
    np.save(f / "mean3_last.npy", Me)
    np.save(f / "medsiglip_pooled.npy", Fe)
    for b, z in text_logits(Fe).items():
        np.save(f / f"logits_medsiglip_{b}.npy", z)
    json.dump(rep, open(f / "checks.json", "w"), indent=1)


def evaluate(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from experiments.calib import Calibrator, ece
    from experiments.data import balanced_weights, load_table
    from experiments.probe_calib import train_head
    from experiments.revision_runs import ARMS
    from experiments.scope import pipeline, scaled
    r, out = Path(a.root).expanduser(), Path(a.out)
    t, _ = load_table(r / "data/bench")
    e = pd.read_csv(out / "external_glaucoma.csv")
    fe = out / "features"
    n0 = len(t)
    Fb = np.load(r / "runs/features/medsiglip.npy").astype(np.float32)
    Fx = np.load(fe / "medsiglip_pooled.npy").astype(np.float32)
    # near copies of benchmark images
    nb = Fb / np.linalg.norm(Fb, axis=1, keepdims=True)
    nx = Fx / np.linalg.norm(Fx, axis=1, keepdims=True)
    nn_cos = np.concatenate([(nx[i:i + 512] @ nb.T).max(1) for i in range(0, len(nx), 512)])
    e["nn_cos"] = nn_cos
    e["duplicate"] = nn_cos >= .99
    M = np.concatenate([np.load(r / "data/strata/mean3_medsiglip.npy")[:, 2].astype(np.float32), np.load(fe / "mean3_last.npy").astype(np.float32)])
    F = np.concatenate([Fb, Fx])
    Tb = [np.concatenate([np.load(r / f"runs/medsiglip/logits_medsiglip_{b}.npy"), np.load(fe / f"logits_medsiglip_{b}.npy")]).astype(np.float32) for b in BANKS]
    y = np.concatenate([t.y.to_numpy(), e.y.to_numpy()])
    src = np.concatenate([t.source.to_numpy(), np.where(e.duplicate, e.source + "_dup", e.source)]).astype(object)
    sp = np.concatenate([t.split.to_numpy(), np.full(len(e), "external")]).astype(object)
    sub = np.concatenate([t.cal_subset.to_numpy().astype(object), np.full(len(e), "", dtype=object)])
    scope = np.concatenate([t.normal_scope.to_numpy(), np.full(len(e), "full")]).astype(object)
    tr, va = sp == "train", sp == "validation"
    ca, cb = (sp == "calibration") & (sub == "cal_A"), (sp == "calibration") & (sub == "cal_B")
    X = (M - M[tr].mean(0)) / (M[tr].std(0) + 1e-6)
    XF = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
    Z = {}
    for name, arm in [("LOTUS", "no_projection"), ("Initial design", "full"), ("Zero-shot", "text_only")]:
        for sd in (range(3) if arm != "text_only" else [0]):
            Z[(name, sd)] = pipeline(X, y, scope, src, tr, va, Tb, "exact", 1000 * sd, **ARMS[arm]).astype(np.float32)
    for sd in range(3):
        head = train_head(XF[tr], y[tr], balanced_weights(y[tr].tolist()), XF[va], y[va], "ce", 1000 * sd)
        with torch.no_grad():
            LP = head(torch.tensor(XF)).numpy().astype(np.float32)
        Z[("MedSigLIP LP", sd)] = LP
        Z[("LP + text", sd)] = (.5 * scaled(LP, va) + .5 * np.mean([scaled(b, va) for b in Tb], 0)).astype(np.float32)
    rows = []
    cbi = np.flatnonzero(cb)
    for (name, sd), z in Z.items():
        P = Calibrator("ts").fit(z[ca], y[ca])(z)
        thr = float(np.quantile(P[cbi][y[cbi] != G, G], .90))   # Cal-B threshold for 90% specificity for G
        for s in list(COHORTS) + ["all"]:
            m = np.isin(src, list(COHORTS)) if s == "all" else (src == s)
            ym, Pm = y[m], P[m]
            pm = Pm.argmax(1)
            P2 = Pm[:, [N, G]] / Pm[:, [N, G]].sum(1, keepdims=True)
            rows.append(dict(model=name, seed=sd, cohort=s, n=int(m.sum()), n_G=int((ym == G).sum()),
                             auroc_pG=roc_auc_score(ym == G, Pm[:, G]), auroc_1mN=roc_auc_score(ym == G, 1 - Pm[:, N]),
                             recall_G=float((pm[ym == G] == G).mean()), recall_N=float((pm[ym == N] == N).mean()),
                             bacc=balanced_accuracy_score(ym, pm), pred_D=float((pm == D).mean()),
                             ece2=ece(P2, (ym == G).astype(int))[0],
                             sens_spec90=float((Pm[ym == G, G] >= thr).mean()), spec_spec90=float((Pm[ym == N, G] < thr).mean())))
    d = pd.DataFrame(rows)
    d.to_csv(out / "external_glaucoma_runs.csv", index=False)
    lrn = []
    for s in COHORTS:
        m = (e.source == s) & ~e.duplicate
        Xs, ys = nx[m.to_numpy()], (e.y[m] == G).to_numpy()
        p = cross_val_predict(LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"), Xs, ys, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        lrn.append(dict(cohort=s, n=int(m.sum()), within_auroc=roc_auc_score(ys, p), duplicates=int(((e.source == s) & e.duplicate).sum()), max_nn_cos=float(e.nn_cos[e.source == s].max())))
    L = pd.DataFrame(lrn)
    L.to_csv(out / "learnability.csv", index=False)
    pd.set_option("display.width", 250)
    print(L.round(3).to_string())
    print(d.groupby(["cohort", "model"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "extract", "evaluate"])
    ap.add_argument("--root")
    ap.add_argument("--table")
    ap.add_argument("--raw")
    ap.add_argument("--processed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"prep": prep, "extract": extract, "evaluate": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
