# Protocol: external glaucoma cohorts (written 2026-12-11, before any feature extraction or scoring)

Motivation: Messidor-2 tests DR only and G1020 labels were not learnable, so glaucoma transfer had no external test.

Cohorts (public, none shares an institution with a FundusShift source):
- ORIGA (Singapore Malay Eye Study, SiMES): 482 N, 168 G, clinical glaucoma diagnosis.
- Drishti-GS1 (Aravind Eye Hospital, Madurai, India): 31 N, 70 G, majority vote of five glaucoma experts.
- LAG (Beijing Tongren Eye Center, China): about 3,143 N, 1,711 G, clinical diagnosis.
Labels and paths are read from an existing source table (read only); images are re-processed from the raw files with the
benchmark crop (`fsbench.hashing.crop_fundus`, longest side at most 1024), exactly as for Messidor-2 and G1020.
Amendment (same day, before extraction): the ORIGA raw folder is empty on the server, so ORIGA uses the stored processed
copies of the same images, re-cropped with the same function. Images found in neither place are skipped and counted
(missing.csv); labels are not used to decide what is skipped.

Models (frozen, published split, no refit on the cohorts): LOTUS (three seeds), initial design (three seeds), MedSigLIP
zero-shot, MedSigLIP linear probe and linear probe + text (three seeds). TS on Cal-A; thresholds on Cal-B.

Primary metric: AUROC of glaucoma against normal using p(G). Secondary: AUROC with 1 - p(N); recall G and recall N with
the three-class argmax; share of images predicted D; ECE after TS on the two present classes; sensitivity and specificity
at the Cal-B threshold for 90% specificity for G.

Checks: (1) the first 64 benchmark rows must reproduce the stored MedSigLIP features (max abs difference reported);
(2) near copies of benchmark images (cosine of pooled MedSigLIP features >= 0.99 to any benchmark image) are reported and
excluded from scoring; (3) label learnability: five-fold logistic regression on frozen pooled features within each cohort
(AUROC), as for G1020; a cohort whose within-cohort AUROC is below 0.70 is reported but not interpreted as a transfer test.

Reported as confirmatory: all cohorts and all metrics above, whatever the result.
