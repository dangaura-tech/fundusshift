"""Summary of experiments.lotus_plus: reproduction check, per-arm rotation means, nested selection (plan set and union with the old arms), source bootstrap."""
import glob
import numpy as np
import pandas as pd
from .camera_ready import srcboot

R = pd.concat([pd.read_csv(f) for f in glob.glob("results/lotus_plus/rotation/w*.csv")])
old = pd.concat([pd.read_csv(f) for f in glob.glob("results/revision/rotation/w*.csv")])
old0 = old[(old.seed == 0)]
chk = R[R.arm == "L0"].set_index("split").test_bacc - old0[old0.arm == "no_projection"].set_index("split").test_bacc
print("L0 reproduction: max |diff| over", chk.notna().sum(), "partitions =", float(chk.abs().max()))
rot = R[R.split > 0]
cols = ["test_bacc", "test_bacc_source_equal", "worst_source", "recall_N", "recall_D", "recall_G", "false_G", "ece_raw", "ece_ts", "nll_ts", "risk_test", "lac_test", "chaksu_bacc"]
m = rot.groupby("arm")[cols].mean()
L0 = rot[rot.arm == "L0"].set_index("split")
for a in m.index:
    q = rot[rot.arm == a].set_index("split")
    m.loc[a, "higher_vs_L0"] = int((q.test_bacc > L0.test_bacc).sum())
    m.loc[a, "eceTS_lower_vs_L0"] = int((q.ece_ts < L0.ece_ts).sum())
print(m.round(4).to_string())
pub = R[R.split == 0].set_index("arm")[["test_bacc", "test_bacc_source_equal", "recall_G", "ece_ts", "chaksu_bacc"]]
print("published split (seed 0)\n", pub.round(4).to_string())

N = pd.concat([pd.read_csv(f) for f in glob.glob("results/lotus_plus/nested/w*.csv")])
NO = pd.concat([pd.read_csv(f) for f in glob.glob("results/extra/nested/w*.csv")])
chkn = N[N.arm == "L0"].set_index(["split", "held"]).bacc - NO[NO.arm == "no_projection"].set_index(["split", "held"]).bacc
print("nested L0 vs old no_projection (old nested standardized on the rotation's whole development side, ours on the fold's training rows): max |diff|", float(chkn.abs().max()), "mean |diff|", float(chkn.abs().mean()))
oldmap = {"no_projection": None}
allrows = pd.concat([N, NO[NO.arm != "no_projection"].assign(arm=lambda d: "old:" + d.arm)])
def choose(arms):
    s = allrows[allrows.arm.isin(arms)].groupby(["split", "arm"]).bacc.mean().reset_index()
    return s.sort_values("bacc").groupby("split").tail(1).set_index("split").arm
def test_rows(choice):
    out = []
    for k, a in choice.items():
        if a.startswith("old:"):
            r = old0[(old0.split == k) & (old0.arm == a[4:])]
        else:
            r = rot[(rot.split == k) & (rot.arm == a)]
        out.append(r.assign(chosen=a))
    return pd.concat(out)
plan = ["L0", "A1", "A2", "A4", "A4o", "A3_0.1"]
union = plan + ["old:" + a for a in NO.arm.unique() if a != "no_projection"]
oldset = ["L0"] + ["old:" + a for a in NO.arm.unique() if a != "no_projection"]
res = {}
for name, arms in [("nested_plan", plan), ("nested_union", union), ("nested_old", oldset)]:
    c = choose(arms)
    t = test_rows(c)
    res[name] = t
    print(name, "choices:", c.value_counts().to_dict())
    print("   ", t[cols].mean().round(4).to_dict())
for name in ("nested_plan", "nested_union"):
    a, b = res[name].set_index("split").sort_index(), L0.sort_index()   # against LOTUS itself (same standardization)
    print(name, "vs LOTUS: d bAcc", round((a.test_bacc - b.test_bacc).mean(), 4), "higher", int((a.test_bacc > b.test_bacc).sum()), "lower", int((a.test_bacc < b.test_bacc).sum()),
          "| d ECE", round((a.ece_ts - b.ece_ts).mean(), 4), "lower", int((a.ece_ts < b.ece_ts).sum()))
extra = {"A4o": rot[rot.arm == "A4o"], "A4": rot[rot.arm == "A4"], "A1": rot[rot.arm == "A1"], "nested plan": res["nested_plan"], "nested union": res["nested_union"]}
pairs = [("A4o", "LOTUS"), ("A4o", "LP"), ("A4o", "LP+text"), ("A4", "LOTUS"), ("A1", "LOTUS"), ("nested plan", "LOTUS"), ("nested plan", "LP"), ("nested plan", "LP+text"), ("nested union", "LP+text")]
srcboot(None, extra=extra, pairs=pairs)
