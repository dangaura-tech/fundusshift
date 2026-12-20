"""Camera-ready figures: per-source heatmap (Fig. 1 right), glaucoma and site support (Fig. 3), operating targets (Fig. 5).

Run from the project root:  python paper/latex/make_figs_camera.py
Inputs are result CSVs already in the repository; no logits needed.
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path("paper/latex/figures")
INK, GRID = "#333333", "#D9D9D9"
C_LOTUS, C_LP, C_CALB, C_LOSO = "#111111", "#2F6DB5", "#E08A1E", "#2A9D8F"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Fig: glaucoma needs sites ----------------
ce = pd.read_csv("results/supplement/ceiling.csv")
SRC = [("chaksu", "Chákṣu"), ("papila", "PAPILA"), ("fives", "FIVES"), ("hrf", "HRF"), ("afio_composite", "AFIO"), ("paraguay_dr", "Paraguay")]
dev = [ce[(ce.source == s) & (ce.kind == "dev_raw")].bacc.mean() for s, _ in SRC]
wit = [ce[(ce.source == s) & (ce.kind == "within")].bacc.mean() for s, _ in SRC]

G_SRC = {"bangladesh_eye", "grape", "afio_composite", "fives", "hrf", "hygd", "papila"}
rot = pd.concat([pd.read_csv(f) for f in glob.glob("results/revision/rotation/w*.csv")])
rot = rot[(rot.split > 0) & (rot.arm == "no_projection")]
lp0 = pd.read_csv("results/supplement/rotation.csv")
lp0 = lp0[(lp0.model == "medsiglip") & (lp0.kind == "full_class") & (lp0.split > 0)]
lpx = pd.read_csv("results/supplement/rotation_lp_seeds.csv")
lp = pd.concat([lp0, lpx[lpx.split > 0]], ignore_index=True)


def by_gdev(d):
    d = d.groupby("split").agg(test_sources=("test_sources", "first"), recall_G=("recall_G", "mean")).reset_index()
    d["g_dev"] = d.test_sources.map(lambda s: len(G_SRC - set(s.split("|"))))
    return d


fig, axs = plt.subplots(1, 2, figsize=(4.8, 1.5), gridspec_kw=dict(width_ratios=[1, 1.05]))
ax = axs[0]
y = np.arange(len(SRC))
for i in range(len(SRC)):
    ax.plot([dev[i], wit[i]], [i, i], color="#BBBBBB", lw=1.6, zorder=1)
ax.scatter(dev, y, s=18, color=C_CALB, zorder=2, label="dev. sources")
ax.scatter(wit, y, s=18, color=C_LOSO, zorder=2, label="within source")
ax.set_yticks(y, [n for _, n in SRC]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1])
ax.set_xlabel("bAcc (logistic regression, 9 encoders)")
ax.grid(axis="x", lw=.3, color=GRID)
ax.legend(frameon=False, fontsize=6, loc="lower left", handletextpad=.1, borderpad=0, labelspacing=.3)
ax.set_title("(a) Same test images, two training sets", fontsize=7)

ax = axs[1]
for (name, d, col, off) in [("LOTUS", by_gdev(rot), C_LOTUS, -.12), ("MedSigLIP LP", by_gdev(lp), C_LP, .12)]:
    d = d[d.g_dev <= 5]
    jit = np.random.default_rng(0).uniform(-.06, .06, len(d))
    ax.scatter(d.g_dev + off + jit, d.recall_G, s=4, color=col, alpha=.35, linewidths=0)
    m = d.groupby("g_dev").recall_G.mean()
    ax.plot(m.index + off, m.values, marker="o", ms=3.5, lw=1.2, color=col, label=name)
n = by_gdev(rot).query("g_dev <= 5").groupby("g_dev").size()
ax.set_xticks(n.index, [f"{k}\n({v})" for k, v in n.items()])
ax.set_xlabel("Glaucoma sources in development (rotations)")
ax.set_ylabel("Test recall G"); ax.set_ylim(0, 1.02)
ax.grid(axis="y", lw=.3, color=GRID)
ax.legend(frameon=False, fontsize=6, loc="lower right", borderpad=0)
ax.set_title("(b) More glaucoma sites, higher recall", fontsize=7)
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "glaucoma.pdf", bbox_inches="tight")

# ---------------- Fig: promises on unseen sources ----------------
c = pd.concat([pd.read_csv(f) for f in glob.glob("results/revision/certify_no_projection/rot2_w*.csv")])
c = c[c.split > 0].sort_values("split")
assert len(c) == 50
fig, axs = plt.subplots(1, 3, figsize=(4.8, 1.5), gridspec_kw=dict(width_ratios=[1.15, 1, 1.2]))
LAB = [("calB", "Cal-B", C_CALB), ("loso", "LOSO ref.", C_LOSO)]


def paired(ax, key, target, title, ylabel, fmt_held=None):
    for i, (arm, lab, col) in enumerate(LAB):
        v = c[f"{arm}_{key}"].to_numpy()
        jit = np.random.default_rng(i).uniform(-.12, .12, len(v))
        ax.scatter(i + jit, v, s=5, color=col, alpha=.6, linewidths=0)
        ax.plot([i - .22, i + .22], [v.mean()] * 2, color="#C8455A", lw=1.3)
        if fmt_held:
            ax.text(i, ax.get_ylim()[1] if False else fmt_held[1], fmt_held[0](v), ha="center", va="bottom", fontsize=6, color=col)
    a, b = c[f"calB_{key}"].to_numpy(), c[f"loso_{key}"].to_numpy()
    for k in range(len(a)):
        ax.plot([0 + .0, 1 + .0], [a[k], b[k]], color="#CCCCCC", lw=.25, zorder=0)
    ax.axhline(target, ls="--", lw=.6, color="#777777")
    ax.set_xticks([0, 1], [l for _, l, _ in LAB]); ax.set_xlim(-.45, 1.45)
    ax.set_title(title, fontsize=7); ax.set_ylabel(ylabel)
    ax.grid(axis="y", lw=.3, color=GRID)


paired(axs[0], "r10_test_risk", .10, "(a) Risk target .10", "Test selective risk",
       fmt_held=(lambda v: f"held {int((v <= .10).sum())}/50", .245))
axs[0].set_ylim(0, .27)
paired(axs[1], "c80_test_cov", .80, "(b) Coverage target .80", "Test coverage")
ax = axs[2]
xs = {("calB", "test"): 0, ("loso", "test"): 1, ("calB", "chaksu"): 2.4, ("loso", "chaksu"): 3.4}
for (arm, view), x in xs.items():
    v = c[f"{arm}_lac_{view}"].to_numpy()
    col = C_CALB if arm == "calB" else C_LOSO
    jit = np.random.default_rng(int(x * 10)).uniform(-.15, .15, len(v))
    ax.scatter(x + jit, v, s=5, color=col, alpha=.6, linewidths=0)
    ax.plot([x - .25, x + .25], [v.mean()] * 2, color="#C8455A", lw=1.3)
ax.axhline(.90, ls="--", lw=.6, color="#777777")
ax.set_xticks([.5, 2.9], ["Test", "Chákṣu"]); ax.set_xlim(-.5, 3.9)
ax.set_title("(c) LAC coverage, nominal .90", fontsize=7); ax.set_ylabel("Coverage")
ax.grid(axis="y", lw=.3, color=GRID)
h = [plt.Line2D([], [], marker="o", ls="", ms=3, color=col, label=lab) for _, lab, col in LAB]
fig.legend(handles=h + [plt.Line2D([], [], color="#C8455A", lw=1.3, label="mean"), plt.Line2D([], [], color="#777777", ls="--", lw=.6, label="target")],
           frameon=False, fontsize=6.5, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.08))
fig.tight_layout(w_pad=.8, rect=(0, 0, 1, .95))
fig.savefig(FIG / "promises.pdf", bbox_inches="tight")
for arm, lab, _ in LAB:
    print(lab, "risk held", int((c[f"{arm}_r10_test_risk"] <= .10).sum()), "cov80", round(c[f"{arm}_c80_test_cov"].mean(), 3),
          "lac", round(c[f"{arm}_lac_test"].mean(), 3), round(c[f"{arm}_lac_chaksu"].mean(), 3))


# ---------------- Fig 1 right: per-source bAcc, grouped and sorted ----------------
from matplotlib.colors import LinearSegmentedColormap
hv = pd.read_csv("results/figures/heatmap_values.csv")          # written by make_assets.py from the saved runs
dg = pd.concat([pd.read_csv(f) for f in glob.glob("results/review3/dg_w*.csv")])
gq = dg[(dg.method == "groupdro") & (dg.split == 0)]
COLS = [("paraguay_dr", "Paraguay", "N D"), ("fives", "FIVES", "N D G"), ("papila", "PAPILA", "N G"), ("hrf", "HRF", "N D G"),
        ("afio_composite", "AFIO", "N D G"), ("hygd", "HYGD", "G only"), ("palm", "PALM", "N only"), ("chaksu", "Chákṣu", "N G")]
gd = {c: gq[f"src_bacc:{c}"].mean() for c, _, _ in COLS if c != "chaksu"} | {"chaksu": gq.chaksu_bacc.mean()}
hv = pd.concat([hv, pd.DataFrame([{"row": "Group DRO, MedSigLIP", **{k: round(v, 2) for k, v in gd.items()}}])], ignore_index=True)
keys = [c for c, _, _ in COLS]
hv["mean"] = hv[keys].mean(1)
hv = pd.concat([hv[hv.row == "LOTUS"], hv[hv.row != "LOTUS"].sort_values("mean", ascending=False)])
M = hv[keys + ["mean"]].to_numpy(float)
cmap = LinearSegmentedColormap.from_list("fs", ["#F7F3EE", "#C9DCEB", "#5B93C4", "#173F70"])
fig, ax = plt.subplots(figsize=(2.6, 1.9))
from matplotlib.colors import Normalize
_nm = Normalize(.2, .95)
for i in range(M.shape[0]):           # one vector rectangle per cell (no raster image)
    for j in range(M.shape[1]):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(_nm(M[i, j])), edgecolor="none"))
ax.set_xlim(-.5, M.shape[1] - .5); ax.set_ylim(M.shape[0] - .5, -.5)
for i in range(M.shape[0]):
    best = M[:, :].max(0)
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}"[1:], ha="center", va="center", fontsize=5.6, color="white" if v > .66 else INK,
                fontweight="bold" if abs(v - best[j]) < 1e-9 else "normal")
for x in (4.5, 6.5, 7.5):
    ax.axvline(x, color="white", lw=2.2)
ax.axhline(.5, color="white", lw=2.2)
ax.set_xticks(range(len(keys) + 1), [n for _, n, _ in COLS] + ["Mean"], fontsize=5.6, rotation=45, ha="left", rotation_mode="anchor")
ax.xaxis.tick_top()
ax.set_yticks(range(len(hv)), hv.row, fontsize=5.8)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.tick_params(length=0, pad=1.5)
yb = len(hv) - .5 + .35
for x0, x1, lab in [(-.5, 4.5, "bAcc"), (4.5, 6.5, "recall"), (6.5, 7.5, "OOD")]:
    ax.annotate("", xy=(x0 + .1, yb), xytext=(x1 - .1, yb), xycoords="data", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=.6))
    ax.text((x0 + x1) / 2, yb + .25, lab, ha="center", va="top", fontsize=5.4, color="#555555", clip_on=False)
ax.spines[:].set_visible(False)
fig.savefig(FIG / "heatmap.pdf", bbox_inches="tight")
print("heatmap rows", list(hv.row))

# ---------------- Fig. 2: rotations, accuracy apart from operating targets; bars are interquartile ranges over the 50 rotations ----------------
_rd = lambda g: pd.concat([pd.read_csv(f) for f in glob.glob(g)])
_rot = pd.read_csv("results/supplement/rotation.csv"); _rot = _rot[_rot.split > 0]
_o = _rd("results/revision/rotation/w*.csv"); _o = _o[(_o.split > 0) & (_o.seed == 0)].set_index(["split", "arm"])
_n = _rd("results/extra/nested/w*.csv")
_ch = _n.groupby(["split", "arm"]).bacc.mean().reset_index().sort_values("bacc").groupby("split").tail(1).set_index("split").arm.sort_index()
_b = _rd("results/review_baselines/rotation_w*.csv"); _d = _rd("results/review3/dg_w*.csv")
_p = lambda m, k: _rot[(_rot.model == m) & (_rot.kind == k)]
SER = [("LOTUS", pd.read_csv("results/lotus/rotation_lotus.csv")),
       ("LOTUS, nested selection", pd.DataFrame([_o.loc[(k, a)] for k, a in _ch.items()])),
       ("MedSigLIP LP + text", _b[(_b.variant == "lp_text") & (_b.split > 0)]),
       ("MedSigLIP Group DRO", _d[(_d.method == "groupdro") & (_d.split > 0)]),
       ("MedSigLIP LP", _p("medsiglip", "full_class")), ("MedSigLIP 16-shot", _p("medsiglip", "16_shot")), ("DINOv2 LP", _p("dinov2_b14", "full_class"))]
assert all(len(q) == 50 for _, q in SER)
SHOW = {"LOTUS": ("#111111", "o"), "LOTUS, nested selection": ("#2A9D8F", "s"), "MedSigLIP LP + text": ("#E08A1E", "^"), "MedSigLIP LP": ("#2F6DB5", "D")}
fig, axs = plt.subplots(1, 4, figsize=(4.9, 1.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
ax = axs[0]
for i, (n, q) in enumerate(SER):
    ax.scatter(q.test_bacc, i + np.random.default_rng(i).uniform(-.18, .18, 50), s=4, color="#111111" if i == 0 else "#7D8FA3", alpha=.6, linewidths=0)
    ax.plot([q.test_bacc.mean()] * 2, [i - .34, i + .34], color="#C8455A", lw=1.3)
ax.set_yticks(range(len(SER)), [n for n, _ in SER], fontsize=6.3); ax.invert_yaxis()
ax.set_xlabel("Test bAcc, 50 rotations"); ax.grid(axis="x", lw=.3, color=GRID); ax.set_title("(a) Accuracy", fontsize=6.8)
for ax, (a, b, ttl, tgt) in zip(axs[1:], [("risk_internal", "risk_test", "(b) Risk", None), ("cov_internal", "cov_test", "(c) Coverage", .8), ("lac_internal", "lac_test", "(d) LAC coverage", .9)]):
    for j, (n, (c, m)) in enumerate(SHOW.items()):
        q = dict(SER)[n]; x = np.array([0, 1]) + (j - 1.5) * .09
        mu = np.array([q[a].mean(), q[b].mean()])
        ax.plot(x, mu, marker=m, ms=2.8, lw=.9, color=c, label=n)
        ax.vlines(x, [q[a].quantile(.25), q[b].quantile(.25)], [q[a].quantile(.75), q[b].quantile(.75)], color=c, lw=.8, alpha=.65)
    if tgt:
        ax.axhline(tgt, ls="--", lw=.5, color="#888888")
    ax.set_xticks([0, 1], ["Int.", "Test"]); ax.set_xlim(-.35, 1.35); ax.set_title(ttl, fontsize=6.8); ax.grid(axis="y", lw=.3, color=GRID)
fig.tight_layout(w_pad=.5, rect=(0, 0, 1, .9))
h_, l_ = axs[1].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=6.3, loc="upper right", ncol=4, bbox_to_anchor=(.99, 1.04), handlelength=1.2, columnspacing=.7)
fig.savefig(FIG / "rotation.pdf", bbox_inches="tight")
