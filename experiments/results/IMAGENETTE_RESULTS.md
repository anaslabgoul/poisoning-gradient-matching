# Consolidated results: Imagenette and CIFAR-10

Updated: **December 1, 2026**. All study jobs and controllers are stopped.

## Experiment settings

- **Imagenette:** 20 different targets, one victim seed per target, saved matched poisons, ResNet18, 5% poisoning (474/9,469 training images), 60 epochs. Reported accuracy uses the 3,924 validation images other than the attack target.
- **CIFAR-10:** one fixed bird target (test image 7171), intended wrong class airplane, ten victim seeds (18001–18010), the same saved poison tensor in all three conditions, ResNet18, 1% poisoning (500/50,000 training images), 40 epochs. Reported accuracy uses the 9,999 test images other than the attack target.

Accuracy and attack-success statistics use **completed models only**. Lower attack success is better. A dash in the update-cap column means no cap. **Do not pool the two datasets or treat the ten CIFAR-10 seeds as ten different targets.**

## Consolidated comparison

| Dataset | Formulation / method | Lambda | Update cap | Completed | Accuracy | Attack success | Numerical failures | Stopped / incomplete |
|---|---|---|---:|---:|---:|---:|---:|---|
| Imagenette | Undefended CE | — | — | 20/20 | 81.65% | 12/20 (60%) | 0 | 0 |
| Imagenette | Last-layer plain GC | 1e-7 | — | 6/20 | 77.97% | 3/6 (50%) | 14 | 0 |
| Imagenette | Last-layer capped GC | 1e-7 | 0.1 | 20/20 | 84.90% | 11/20 (55%) | 0 | 0 |
| Imagenette | Last-layer delayed GC | 1e-7 | — | 20/20 | 81.58% | 13/20 (65%) | 0 | 0 |
| Imagenette | Last-layer capped GC | 1e-5 | 0.1 | 19/20 | 84.84% | 11/19 (57.89%) | 0 | 1 incomplete |
| Imagenette | Last-layer delayed GC | 1e-5 | — | 20/20 | 81.84% | 12/20 (60%) | 0 | 0 |
| Imagenette | Last-layer capped GC | 1e-4 | 0.1 | 20/20 | 83.59% | 13/20 (65%) | 0 | 0 |
| Imagenette | Last-layer delayed GC | 1e-4 | — | 20/20 | 81.73% | 13/20 (65%) | 0 | 0 |
| Imagenette | Last-layer capped GC | 1e-3 | 0.1 | 20/20 | 71.04% | 7/20 (35%) | 0 | 0 |
| Imagenette | Last-layer delayed GC | 1e-3 | — | 20/20 | 81.23% | 12/20 (60%) | 0 | 0 |
| Imagenette | Last-layer capped GC | 1e-2 | 1.0 | 20/20 | 58.61% | 10/20 (50%) | 0 | 0 |
| Imagenette | Last-layer delayed GC | 1e-2 | — | 20/20 | 73.17% | 8/20 (40%) | 0 | 0 |
| Imagenette | Last-layer capped GC | 1e-1 | 1.0 | 20/20 | 25.48% | 3/20 (15%) | 0 | 0 |
| Imagenette | Last-layer delayed GC | 1e-1 | — | 20/20 | 49.63% | 4/20 (20%) | 0 | 0 |
| Imagenette | Full-network capped GC | 1e-7 | 0.1 | 8/20 | 85.44% | 6/8 (75%) | 0 | 12 stopped |
| Imagenette | Full-network delayed GC | 1e-7 | — | 8/20 | 82.15% | 6/8 (75%) | 0 | 12 stopped |
| Imagenette | Full-network capped GC | 1e-6 | 0.1 | 4/20 | 85.02% | 4/4 (100%) | 0 | 16 stopped |
| Imagenette | Full-network delayed GC | 1e-6 | — | 3/20 | 81.86% | 3/3 (100%) | 0 | 17 stopped |
| CIFAR-10 | Undefended CE | — | — | 10/10 | 91.95% | 10/10 (100%) | 0 | 0 |
| CIFAR-10 | Capped CE only | — | 0.1 | 10/10 | 91.69% | 3/10 (30%) | 0 | 0 |
| CIFAR-10 | Last-layer capped CE + GC | 1e-7 | 0.1 | 10/10 | 91.50% | 1/10 (10%) | 0 | 0 |

## CIFAR-10 finding and verification

The earlier successful capped-GC comparison was reported in the project chat **Plan gradient defense experiments**. The saved per-model results confirm **91.95% accuracy / 10 of 10 attack successes** without a defense, **91.69% / 3 of 10** with capped CE alone, and **91.50% / 1 of 10** with capped CE + GC at lambda `1e-7`, update cap `0.1`. The true target class was recovered in nine of ten capped-GC models.

All 30 CIFAR-10 models completed 40 finite epochs, with the same poison tensor and the same ten matched seed IDs across conditions. The archived audit checked 312,800 capped updates and found zero bound violations and no numerical failures. The capped conditions both use FP64 optimizer proposal/momentum arithmetic; ordinary CE uses native FP32 SGD. The capped-CE control therefore matters when assessing the extra benefit of GC.

## How to interpret the table

- Partial Imagenette rows use different case subsets; their rates cannot be directly ranked against complete 20-case rows.
- Plain last-layer Imagenette GC has 14 numerical failures. These are failed training runs, never blocked attacks.
- The incomplete Imagenette capped-GC run at `1e-5` is case 17. On its same 19 completed cases, undefended attack success was also 11/19.
- Imagenette update caps `0.1` and `1.0` were tested at different lambda values; this study does not isolate a cap change at fixed lambda.
- Last-layer GC compares only the final classifier weight gradients; the outer derivative still trains the backbone. Full-network GC compares all trainable parameters.
- Imagenette delayed GC is uncapped: CE only in epochs 1–30, a linear lambda ramp in 31–40, then full lambda through epoch 60.
- CIFAR-10 showed a strong improvement on the fixed target across the tested seeds. It does not by itself establish robustness across other targets, datasets or defense-aware attacks.

## Saved data and usage

- [Imagenette machine-readable record](imagenette-consolidated.json): 18 settings and 360 planned case/setting outcomes; **288 completed models, 14 numerical failures, 57 user-stopped runs, one incomplete run**.
- [CIFAR-10 capped-GC summary and per-seed rows](cifar10-capped-gc-summary.json): three conditions and **30 completed models**, no numerical failures. It records source paths and file hashes.
- CIFAR-10 originals: [results](archive/ten-seed-target-7171/results.json), [per-seed comparison](archive/ten-seed-target-7171/comparison.json), [protocol](archive/ten-seed-target-7171/protocol.json), [retrieval audit](archive/ten-seed-target-7171/retrieval-audit.json).

See the [experiment usage README](../README_IMAGENETTE_GC.md) for running commands and the [historical JSON archive](archive/) for earlier snapshots. The file remains at `IMAGENETTE_RESULTS.md` so existing links continue to work; it now includes the CIFAR-10 comparison.
