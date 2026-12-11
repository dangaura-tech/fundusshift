"""Summary of RETFound with its published recipe (layer-wise lr decay) against the benchmark's common fine-tuning recipe.
Reads results.jsonl and logits.npy per run (rows in benchmark table order); writes a supplement table and a CSV.
python -m experiments.retfound_llrd_summary --bench ../fundusshift_v1_data/data/bench --runs results/retfound_llrd
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .data import load_table


def one(d, t):
    rs = {json.loads(l)["posthoc"]: json.loads(l) for l in open(d / "results.jsonl")}
    Z = np.load(d / "logits.npy")
    assert len(Z) == len(t), (d, len(Z), len(t))
    sp, y = t.split.to_numpy(), t.y.to_numpy()
    pr = Z.argmax(1)
    te, ch = sp == "test", sp == "test_ood"
    r, ts = rs["none"], rs["ts"]
    return dict(run=d.name, model=r["model"], recipe="llrd" if r["setting"] == "finetune_llrd" else "common", loss=r["loss"], seed=r["seed"],
                val_bacc=r["validation"]["bacc"], test_bacc=r["test"]["bacc"], test_eq=r["test"]["mean_source_bacc"],
                recall_N=float((pr[te & (y == 0)] == 0).mean()), recall_D=float((pr[te & (y == 1)] == 1).mean()), recall_G=float((pr[te & (y == 2)] == 2).mean()),
                ece_ts=ts["test"]["ece"], nll_ts=ts["test"]["nll"], chaksu_bacc=balanced_accuracy_score(y[ch], pr[ch]),
                chaksu_recall_G=float((pr[ch & (y == 2)] == 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", default="results/retfound_llrd")
    ap.add_argument("--tex", default="paper/latex/generated/supp/s13_retfound.tex")
    a = ap.parse_args()
    t, _ = load_table(a.bench)
    rows = [one(Path(d).parent, t) for d in sorted(glob.glob(f"{a.runs}/**/results.jsonl", recursive=True))]
    R = pd.DataFrame(rows)
    R.to_csv(Path(a.runs) / "summary_runs.csv", index=False)
    cols = ["val_bacc", "test_bacc", "test_eq", "recall_N", "recall_D", "recall_G", "ece_ts", "nll_ts", "chaksu_bacc", "chaksu_recall_G"]
    f3 = lambda x: f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}"
    lines = []
    for m, name in [("retfound_mae", "MAE"), ("retfound_dinov2", "DINOv2")]:
        old = R[(R.model == m) & (R.recipe == "common")]
        best = old.groupby("loss").val_bacc.mean().idxmax()      # the benchmark representative rule: highest validation bAcc
        new = R[(R.model == m) & (R.recipe == "llrd")]
        for lab, q in [(f"{name}, common, best loss ({best})", old[old.loss == best]),
                       (f"{name}, common, all losses", old), (f"{name}, published (LLRD)", new)]:
            if len(q):
                lines.append(lab + " & " + str(len(q)) + " & " + " & ".join(f3(q[c].mean()) for c in cols) + " \\\\")
        lines.append("\\midrule")
    Path(a.tex).write_text("\n".join(lines[:-1] + ["\\bottomrule"]) + "\n")
    print(R.groupby(["model", "recipe"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
