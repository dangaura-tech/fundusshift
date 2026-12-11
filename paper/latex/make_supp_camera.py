"""Suppl. S12 tables from results/camera_ready and results/lotus_plus (run from the repository root after experiments.camera_ready and experiments.lotus_plus)."""
import glob
from pathlib import Path

import pandas as pd

OUT = Path("paper/latex/generated/supp")
f3 = lambda v: "--" if pd.isna(v) else (f"{v:.3f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.3f}")
sg = lambda v: f"{v:+.3f}"

# regret
r = pd.read_csv("results/camera_ready/regret.csv")
NAME = {"finetune": "Fine-tuning", "linear-probe": "Linear probe", "mlp-probe": "MLP probe", "16-shot-probe": "16-shot probe", "zero-shot": "Zero-shot",
        "coop": "CoOp", "coop-ctxinit": "CoOp ctx-init", "coop-lp": "CoOp + LP", "all": "All settings"}
txt = ""
for _, x in r[r.setting.isin(NAME)].iterrows():
    txt += " & ".join([NAME[x.setting], str(int(x.n)), f3(x.val_selected_test), f3(x.best_test), f3(x.median_test), f3(x.regret), f"{int(x.rank_of_selected)}", f3(x.val_selected_chaksu), f3(x.best_chaksu)]) + "\\\\\n"
(OUT / "s12_regret.tex").write_text(txt + "\\bottomrule\n")

# source bootstrap
b = pd.concat([pd.read_csv("results/camera_ready/srcboot.csv"), pd.read_csv("results/camera_ready/srcboot_plus.csv")]).drop_duplicates("contrast")
LAB = {"LOTUS": "LOTUS (test-informed)", "LOTUS nested (old arms)": "LOTUS, nested selection", "LP": "MedSigLIP LP", "LP+text": "MedSigLIP LP + text",
       "single head (same recipe)": "single head, LOTUS recipe", "A4o": "balanced sampling + stacking", "A4": "balanced sampling", "A1": "out-of-source stacking",
       "nested plan": "nested over refinements", "nested union": "nested over all arms"}
txt = ""
for _, x in b.iterrows():
    a_, c_ = x.contrast.split(" - ")
    txt += f"{LAB.get(a_, a_)} $-$ {LAB.get(c_, c_)} & {sg(x.diff_eqsrc)} & {sg(x.lo95)} & {sg(x.hi95)}\\\\\n"
(OUT / "s12_srcboot.tex").write_text(txt + "\\bottomrule\n")

# published-split nested
d = pd.read_csv("results/camera_ready/pubnested_dev.csv").groupby("arm").bacc.mean().sort_values(ascending=False)
t = pd.read_csv("results/camera_ready/pubnested_test.csv").groupby("arm")[["test_bacc", "eq_src", "ece_ts", "recall_G", "chaksu_bacc"]].mean()
AN = {"full": "initial design (bag + projection + text)", "no_projection": "LOTUS (bag + text)", "no_bag": "single head + projection + text", "single_text": "single head + text",
      "text_only": "text only", "no_text": "bag + projection", "bag_only": "bag", "proj_only": "single head + projection", "single_head": "single head"}
txt = ""
for arm, v in d.items():
    row = t.loc[arm] if arm in t.index else None
    txt += " & ".join([AN[arm], f3(v)] + ([f3(row[c]) for c in t.columns] if row is not None else ["--"] * 5)) + "\\\\\n"
(OUT / "s12_pubnested.tex").write_text(txt + "\\bottomrule\n")

# refinements: dev gate and rotations
D = pd.concat([pd.read_csv(f) for f in glob.glob("results/lotus_plus/dev/w*.csv")])
Rr = pd.concat([pd.read_csv(f) for f in glob.glob("results/lotus_plus/rotation/w*.csv")])
Rr = Rr[Rr.split > 0]
RN = {"L0": "LOTUS", "A4": "balanced sampling", "A1": "out-of-source stacking", "A2": "stacking, disagreement-gated", "A3_0.1": "text-anchored head ($\\lambda=0.1$)",
      "A4o": "balanced sampling + stacking", "A3_1": "text-anchored head ($\\lambda=1$)", "A3_10": "text-anchored head ($\\lambda=10$)",
      "A3o_0.1": "text-anchored + stacking ($\\lambda=0.1$)", "A3o_1": "text-anchored + stacking ($\\lambda=1$)", "A3o_10": "text-anchored + stacking ($\\lambda=10$)"}
g = D.groupby("arm")[["bacc", "nll", "recall_G"]].mean()
L0d = g.loc["L0"]
m = Rr.groupby("arm")[["test_bacc", "test_bacc_source_equal", "recall_G", "false_G", "ece_ts", "chaksu_bacc"]].mean()
L0r = Rr[Rr.arm == "L0"].set_index("split").test_bacc
txt = ""
for arm in RN:
    if arm not in g.index:
        continue
    gate = (g.loc[arm, "bacc"] >= L0d.bacc - .005) and (g.loc[arm, "nll"] <= L0d.nll)
    cells = [RN[arm], f3(g.loc[arm, "bacc"]), f3(g.loc[arm, "nll"]), f3(g.loc[arm, "recall_G"]), "--" if arm == "L0" else ("yes" if gate else "no")]
    if arm in m.index:
        q = Rr[Rr.arm == arm].set_index("split").test_bacc
        cells += [f3(m.loc[arm, c]) for c in m.columns] + (["--"] if arm == "L0" else [f"{int((q > L0r).sum())}/50"])
    else:
        cells += ["--"] * 7
    txt += " & ".join(cells) + "\\\\\n"
(OUT / "s12_refine.tex").write_text(txt + "\\bottomrule\n")
print("[ok] s12_regret, s12_srcboot, s12_pubnested, s12_refine")
