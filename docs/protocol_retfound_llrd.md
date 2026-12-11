# RETFound with its published fine-tuning recipe (written before the run, 2026-12-11)

Question. The benchmark fine-tuned RETFound with the common recipe of all fine-tuned baselines (AdamW, lr 1e-4 for the
backbone, 15 epochs, no layer-wise decay) and reached 0.49-0.62 test bAcc. Is that a recipe artefact?

Recipe. As in the official RETFound fine-tuning command: batch 16, base lr 5e-3 (lr 3.125e-4), layer-wise lr decay 0.65,
weight decay 0.05 (not on biases, norms, tokens), drop path 0.2, label smoothing 0.1, 50 epochs with 10 warm-up epochs and
half-cosine decay per iteration, timm RandAugment rand-m9-mstd0.5-inc1, random erasing 0.25, bicubic RandomResizedCrop 224 px,
ImageNet normalisation, average pooling for the MAE model. Mixed precision.

Benchmark rules kept. (source, class)-balanced sampling (every fine-tuned baseline uses it); checkpoint by validation bAcc;
the common evaluator (temperature on Cal-A, thresholds on Cal-B); published split; seeds 0, 1, 2; retfound_mae and
retfound_dinov2. No setting is tuned on test; the result is reported whatever it is.

Report. Validation and test bAcc, Eq-src, recalls, ECE after TS, Chakshu bAcc and recall G, next to the earlier RETFound runs
and LOTUS. Code: experiments/retfound_llrd.py.
