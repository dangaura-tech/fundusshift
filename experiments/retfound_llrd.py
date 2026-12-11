"""RETFound fine-tuned with its own published recipe (layer-wise learning-rate decay), on the published split.

Rules fixed before the run (docs/protocol_retfound_llrd.md):
  recipe of the official RETFound fine-tuning script (main_finetune.py, README command): AdamW, base lr 5e-3 scaled by
  batch/256 (batch 16 -> 3.125e-4), layer-wise decay 0.65, weight decay 0.05 (none on biases, norms, tokens), drop path 0.2,
  label smoothing 0.1, 50 epochs with 10 warm-up epochs and half-cosine decay, timm RandAugment rand-m9-mstd0.5-inc1 with
  random erasing 0.25 and bicubic RandomResizedCrop at 224 px, ImageNet normalisation, global average pooling for the MAE model.
  Benchmark rules kept: (source, class)-balanced sampling as for every fine-tuned baseline, checkpoint = best validation bAcc,
  the common evaluator (Cal-A temperature, Cal-B thresholds). Models: retfound_mae and retfound_dinov2; seeds 0, 1, 2.
python -m experiments.retfound_llrd --bench data/bench --images data/processed --out runs/retfound_llrd --model retfound_mae --seed 0
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from .backbones import build_retfound
from .data import ImageTable, balanced_weights, load_table
from .evaluator import evaluate
from .finetune import LabelCollate, claim, predict, transforms


def param_groups(net, lr, wd, decay):
    """Layer-wise lr decay as in the MAE/RETFound code (lr_decay.py): blocks.i -> layer i+1, embeddings -> 0, rest -> L+1."""
    L = len(net.blocks)
    groups = {}
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token", "mask_token")):
            lid = 0
        elif n.startswith("blocks."):
            lid = int(n.split(".")[1]) + 1
        else:
            lid = L + 1
        no_wd = p.ndim == 1 or n in ("cls_token", "pos_embed", "reg_token", "mask_token")
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else wd, "lr_scale": decay ** (L + 1 - lid)}
        groups[key]["params"].append(p)
    out = list(groups.values())
    for g in out:
        g["lr"] = lr * g["lr_scale"]
    return out


def _safe_posterize():
    """timm's increasing-posterize op can ask for 0 bits under magnitude noise; Pillow >= 10 rejects that (older Pillow
    treated it as 1). Clamp to Pillow's valid range so RandAugment behaves as in the original environment."""
    from PIL import ImageOps
    if getattr(ImageOps.posterize, "_clamped", False):
        return
    orig = ImageOps.posterize

    def posterize(image, bits):
        return orig(image, int(min(8, max(1, bits))))
    posterize._clamped = True
    ImageOps.posterize = posterize


def train_tf(cfg):
    _safe_posterize()
    from timm.data import create_transform
    return create_transform(input_size=224, is_training=True, color_jitter=None, auto_augment="rand-m9-mstd0.5-inc1", interpolation="bicubic",
                            re_prob=0.25, re_mode="pixel", re_count=1, mean=cfg["mean"], std=cfg["std"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["retfound_mae", "retfound_dinov2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--blr", type=float, default=5e-3)
    ap.add_argument("--layer_decay", type=float, default=0.65)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop_path", type=float, default=0.2)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: images per split")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(a.out) / f"{a.model}_llrd_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "results.jsonl").exists() and not a.limit:
        print(f"[skip] {run.name} already finished")
        return
    if not a.limit and not claim(run):
        print(f"[skip] {run.name} running in another job")
        return
    t, classes = load_table(a.bench)
    if a.limit:
        t = pd.concat([g.sample(min(a.limit, len(g)), random_state=0) for _, g in t.groupby("split")]).reset_index(drop=True)
    sp, y, src = t.split.to_numpy(), t.y.to_numpy(), t.source.to_numpy()
    tr = np.flatnonzero(sp == "train")
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(balanced_weights(zip(src[tr], y[tr]))), len(tr), replacement=True)
    net, cfg = build_retfound(a.model, len(classes), drop_path_rate=a.drop_path)
    net = net.to(dev)
    tr_dl = torch.utils.data.DataLoader(ImageTable(t.iloc[tr], a.images, train_tf(cfg)), a.bs, sampler=sampler, num_workers=a.workers,
                                        drop_last=True, collate_fn=LabelCollate(y[tr]), persistent_workers=a.workers > 0)
    eval_dl = torch.utils.data.DataLoader(ImageTable(t, a.images, transforms(cfg, False)), 64, num_workers=a.workers)
    va = sp == "validation"
    va_dl = torch.utils.data.DataLoader(ImageTable(t[va], a.images, transforms(cfg, False)), 64, num_workers=a.workers)
    lr = a.blr * a.bs / 256
    groups = param_groups(net, lr, a.wd, a.layer_decay)
    opt = torch.optim.AdamW(groups, lr=lr)
    spe = len(tr_dl)

    def set_lr(step):   # per-iteration schedule as in the MAE code (lr_sched.adjust_learning_rate)
        e = step / spe
        f = e / a.warmup if e < a.warmup else 0.5 * (1 + math.cos(math.pi * (e - a.warmup) / (a.epochs - a.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr * f * g["lr_scale"]

    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    crit = torch.nn.CrossEntropyLoss(label_smoothing=a.smoothing)
    best, step, log = -1.0, 0, []
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for x, yb in tr_dl:
            set_lr(step)
            step += 1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = crit(net(x.to(dev)).float(), yb.to(dev))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        Zv = predict(net, va_dl, dev)
        b = balanced_accuracy_score(y[va], Zv.argmax(1))
        log.append(dict(epoch=ep + 1, loss=tot / spe, val_bacc=b))
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / spe:.4f} val bAcc {b:.4f}", flush=True)
        if b > best:   # best weights kept in host memory: 50 checkpoint writes of a ViT-L are slow on the shared file system
            best = b
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
    pd.DataFrame(log).to_csv(run / "train_log.csv", index=False)
    net.load_state_dict(best_state)
    Z = predict(net, eval_dl, dev)
    np.save(run / "logits.npy", Z)
    t[["image_id", "split", "source"]].to_csv(run / "index.csv", index=False)
    with open(run / "results.jsonl", "w") as fh:
        for r in evaluate(Z, t, {"setting": "finetune_llrd", "model": a.model, "loss": "ls0.1", "seed": a.seed, "best_val_bacc": best}):
            fh.write(json.dumps(r) + "\n")
            print(r["posthoc"], f"test bAcc {r['test']['bacc']:.3f} ECE {r['test']['ece']:.3f}", flush=True)


if __name__ == "__main__":
    main()
