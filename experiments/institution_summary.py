"""Summaries of experiments.institution and experiments.framing_audit, and the supplement tables (Suppl. S12).

python -m experiments.institution_summary
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("paper/latex/generated/supp")
NAME = {"L0": "LOTUS", "LP": "MedSigLIP LP", "LP_text": "LP + text"}
INST = {"fives": "zju2", "grape": "zju2"}   # one institution: Second Affiliated Hospital of Zhejiang University
SRC = {"afio_composite": "AFIO", "bangladesh_eye": "Bangladesh Eye", "chaksu": "Ch\\'ak\\d{s}u", "ddr": "OIA-DDR", "deepdrid": "DeepDRiD",
       "fives": "FIVES", "grape": "GRAPE", "hrf": "HRF", "hygd": "HYGD", "idrid": "IDRiD", "jichi": "Jichi", "palm": "PALM",
       "papila": "PAPILA", "paraguay_dr": "Paraguay", "sustech_sysu": "SUSTech-SYSU"}
f3 = lambda v: "--" if pd.isna(v) else (f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.3f}")


def per_unit(df, merge):
    cols = [c for c in df.columns if c.startswith("src_bacc:")]
    long = df.melt(id_vars=["split"], value_vars=cols, var_name="source", value_name="bacc").dropna()
    long["unit"] = long.source.str.replace("src_bacc:", "", regex=False)
    if merge:
        long["unit"] = long.unit.replace(INST)
    return long.groupby(["split", "unit"]).bacc.mean()


def cluster_boot(A, B, draws=5000, seed=0):
    d = (A - B).dropna().reset_index()
    d.columns = ["split", "unit", "diff"]
    per = d.groupby("unit")["diff"].agg(["sum", "count"])
    units = per.index.to_numpy()
    rng = np.random.default_rng(seed)
    bs = [per.loc[rng.choice(units, len(units))].pipe(lambda p: p["sum"].sum() / p["count"].sum()) for _ in range(draws)]
    return d["diff"].mean(), *np.percentile(bs, [2.5, 97.5]), len(units)


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("".join(" & ".join(r) + " \\\\\n" for r in rows) + "\\bottomrule\n")


def main():
    d = pd.concat([pd.read_csv(f) for f in glob.glob("results/institution/rotation_w*.csv")])
    rows, summ = [], []
    for proto, lab in [("orig", "Published rotations"), ("inst", "Institution-tied rotations")]:
        q = d[d.protocol == proto]
        base = q[q.arm == "L0"].set_index("split").sort_index()
        for arm in ["L0", "LP_text", "LP"]:
            r = q[q.arm == arm].set_index("split").sort_index()
            assert len(r) == 50
            if arm == "L0":
                tail = ["--", "--", "--"]
            else:
                est, lo, hi, nu = cluster_boot(per_unit(base.reset_index(), proto == "inst"), per_unit(r.reset_index(), proto == "inst"))
                dd = base.test_bacc - r.test_bacc
                tail = [f"{dd.mean():+.3f} ({int((dd > 0).sum())}/50)", f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{int((base.ece_ts < r.ece_ts).sum())}/50"]
                summ.append(dict(protocol=proto, contrast=f"L0-{arm}", d_bacc=dd.mean(), wins=int((dd > 0).sum()), d_eq=est, lo=lo, hi=hi, units=nu,
                                 ece_lower=int((base.ece_ts < r.ece_ts).sum())))
            rows.append([lab if arm == "L0" else "", NAME[arm], *[f3(r[c].mean()) for c in ["test_bacc", "test_bacc_source_equal", "recall_G", "ece_ts", "nll_ts", "brier_ts", "risk_test", "lac_test", "fs_bacc", "fs_eq", "dronly_N_to_G"]], *tail])
        rows.append(["\\midrule"] if proto == "orig" else [])
    rows = [r for r in rows if r]
    txt = ""
    for r in rows:
        txt += ("\\midrule\n" if r == ["\\midrule"] else " & ".join(r) + " \\\\\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s12_inst.tex").write_text(txt + "\\bottomrule\n")
    s = pd.DataFrame(summ)
    s.to_csv("results/institution/summary.csv", index=False)
    print(d.groupby(["protocol", "arm"])[["test_bacc", "test_bacc_source_equal", "recall_G", "ece_ts", "nll_ts", "brier_ts", "risk_test", "lac_test", "fs_bacc", "fs_eq", "dronly_N_to_G"]].mean().round(3).to_string())
    print(s.round(3).to_string())

    # framing audit tables
    sc = pd.read_csv("results/framing/shortcut.csv")
    pv = sc.pivot(index="source", columns="features", values="bacc")
    meta = sc.drop_duplicates("source").set_index("source")
    write("s12_shortcut.tex", [[SRC[k], meta.loc[k, "classes"], f"{int(meta.loc[k, 'n']):,}", f3(meta.loc[k, "chance"]), f3(pv.loc[k, "disc position"]), f3(pv.loc[k, "all acquisition"])]
                               for k in pv.sort_values("all acquisition", ascending=False).index])
    af = pd.read_csv("results/framing/afio.csv").groupby("arm").mean(numeric_only=True)
    write("s12_afio.tex", [[{"no_projection": "LOTUS", "full": "Initial design"}[k], *[f3(af.loc[k, c]) for c in ["afio_all_bacc", "recall_G_disc", "predG_disc_normals", "predG_macula_normals", "recall_D_macula"]]]
                           for k in ["no_projection", "full"]])
    eg = pd.read_csv("results/external_glaucoma/external_glaucoma_runs.csv").groupby(["cohort", "model"]).mean(numeric_only=True)
    ln = pd.read_csv("results/external_glaucoma/learnability.csv").set_index("cohort")
    CN = {"origa": "ORIGA", "drishti_gs1": "Drishti-GS1", "lag": "LAG"}
    rows = []
    for c in ["origa", "drishti_gs1", "lag"]:
        for i, m in enumerate(["LOTUS", "Initial design", "MedSigLIP LP", "LP + text", "Zero-shot"]):
            q = eg.loc[(c, m)]
            head = [f"{CN[c]} ({int(q.n)}, {int(q.n_G)} G; within {f3(ln.loc[c, 'within_auroc'])})" if i == 0 else "", m]
            rows.append(head + [f3(q[k]) for k in ["auroc_pG", "auroc_1mN", "recall_G", "recall_N", "pred_D", "ece2", "sens_spec90", "spec_spec90"]])
    write("s13_extg.tex", rows)
    nf = pd.read_csv("results/framing/nofives_lotus.csv").groupby("method").mean(numeric_only=True)
    print(af.round(3).to_string()); print(nf.round(3).to_string())


if __name__ == "__main__":
    main()


def review3():
    """Suppl. S13 tables for experiments.review3 (aug, dg)."""
    a = pd.concat([pd.read_csv(f) for f in glob.glob("results/review3/aug_w*.csv")])
    d = pd.concat([pd.read_csv(f) for f in glob.glob("results/review3/dg_w*.csv")])
    o = pd.concat([pd.read_csv(f) for f in glob.glob("results/institution/rotation_w*.csv")])
    o = o[o.protocol == "orig"]
    rows = []
    base = a[(a.split > 0) & (a.added == "none")].set_index("split").sort_index()
    for add, lab in [("none", "LOTUS (published development side)"), ("lag", "+ LAG"), ("lag+origa", "+ LAG + ORIGA")]:
        r = a[(a.split > 0) & (a.added == add)].set_index("split").sort_index()
        pub = a[(a.split == 0) & (a.added == add)]
        dd = r.test_bacc - base.test_bacc
        tail = "--" if add == "none" else f"{dd.mean():+.3f} ({int((dd > 0).sum())}/50)"
        rows.append([lab, *[f3(r[c].mean()) for c in ["test_bacc", "test_bacc_source_equal", "recall_G", "ece_ts", "chaksu_bacc", "chaksu_recall_G", "fs_bacc", "auroc_drishti_gs1", "auroc_origa"]], f3(pub.test_bacc.mean()), tail])
    write("s13_aug.tex", rows)
    rows, summ = [], []
    L = o[o.arm == "L0"].set_index("split").sort_index()
    for m, lab in [("erm", "ERM (MLP)"), ("groupdro", "Group DRO (MLP)"), ("coral", "CORAL (MLP)")]:
        r = d[(d.split > 0) & (d.method == m)].set_index("split").sort_index()
        pub = d[(d.split == 0) & (d.method == m)]
        est, lo, hi, nu = cluster_boot(per_unit(L.reset_index(), False), per_unit(r.reset_index(), False))
        dd = L.test_bacc - r.test_bacc
        rows.append([lab, *[f3(r[c].mean()) for c in ["test_bacc", "test_bacc_source_equal", "recall_G", "ece_ts", "risk_test", "lac_test", "fs_bacc"]], f3(pub.test_bacc.mean()), f3(pub.test_bacc_source_equal.mean()),
                     f"{dd.mean():+.3f} ({int((dd > 0).sum())}/50)", f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"])
        summ.append(dict(method=m, d=dd.mean(), wins=int((dd > 0).sum()), d_eq=est, lo=lo, hi=hi))
    write("s13_dg.tex", rows)
    print(pd.DataFrame(summ).round(3).to_string())


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "review3":
    review3()
