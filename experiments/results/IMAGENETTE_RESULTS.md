# Consolidated Imagenette results

Snapshot: **December 1, 2026**. All study jobs and controllers are stopped.

All settings below use the same 20-case Imagenette study: saved poisons and victim seeds, ResNet18, 5% poisoning (474/9,469 training images), and 60 epochs. Validation accuracy excludes each case's attack target (3,924 images).

Accuracy and attack-success statistics use **completed models only**. Lower attack success is better. A dash in the update-cap column means no cap.

| Formulation / method | Lambda | Update cap | Completed | Validation accuracy | Attack success | Numerical failures | Stopped / incomplete |
|---|---|---:|---:|---:|---:|---:|---|
| Undefended CE | — | — | 20/20 | 81.65% | 12/20 (60%) | 0 | 0 |
| Last-layer plain GC | 1e-7 | — | 6/20 | 77.97% | 3/6 (50%) | 14 | 0 |
| Last-layer capped GC | 1e-7 | 0.1 | 20/20 | 84.90% | 11/20 (55%) | 0 | 0 |
| Last-layer delayed GC | 1e-7 | — | 20/20 | 81.58% | 13/20 (65%) | 0 | 0 |
| Last-layer capped GC | 1e-5 | 0.1 | 19/20 | 84.84% | 11/19 (57.89%) | 0 | 1 incomplete |
| Last-layer delayed GC | 1e-5 | — | 20/20 | 81.84% | 12/20 (60%) | 0 | 0 |
| Last-layer capped GC | 1e-4 | 0.1 | 20/20 | 83.59% | 13/20 (65%) | 0 | 0 |
| Last-layer delayed GC | 1e-4 | — | 20/20 | 81.73% | 13/20 (65%) | 0 | 0 |
| Last-layer capped GC | 1e-3 | 0.1 | 20/20 | 71.04% | 7/20 (35%) | 0 | 0 |
| Last-layer delayed GC | 1e-3 | — | 20/20 | 81.23% | 12/20 (60%) | 0 | 0 |
| Last-layer capped GC | 1e-2 | 1.0 | 20/20 | 58.61% | 10/20 (50%) | 0 | 0 |
| Last-layer delayed GC | 1e-2 | — | 20/20 | 73.17% | 8/20 (40%) | 0 | 0 |
| Last-layer capped GC | 1e-1 | 1.0 | 20/20 | 25.48% | 3/20 (15%) | 0 | 0 |
| Last-layer delayed GC | 1e-1 | — | 20/20 | 49.63% | 4/20 (20%) | 0 | 0 |
| Full-network capped GC | 1e-7 | 0.1 | 8/20 | 85.44% | 6/8 (75%) | 0 | 12 stopped |
| Full-network delayed GC | 1e-7 | — | 8/20 | 82.15% | 6/8 (75%) | 0 | 12 stopped |
| Full-network capped GC | 1e-6 | 0.1 | 4/20 | 85.02% | 4/4 (100%) | 0 | 16 stopped |
| Full-network delayed GC | 1e-6 | — | 3/20 | 81.86% | 3/3 (100%) | 0 | 17 stopped |

## How to interpret the table

- Partial rows use different case subsets; their rates cannot be directly ranked against complete 20-case rows.
- Plain last-layer GC has 14 numerical failures. These are failed training runs, never blocked attacks.
- The incomplete capped-GC run at `1e-5` is case 17. On its same 19 completed cases, undefended attack success was also 11/19.
- Update caps `0.1` and `1.0` were tested at different lambda values; this study does not isolate a cap change at fixed lambda.
- Last-layer GC compares only the final classifier weight gradients; the outer derivative still trains the backbone. Full-network GC compares all trainable parameters.
- Delayed GC is uncapped: CE only in epochs 1–30, a linear lambda ramp in 31–40, then full lambda through epoch 60.

## Saved data and usage

The [machine-readable consolidated record](imagenette-consolidated.json) contains all 18 summaries and all 360 planned case/setting outcomes. Counts: **288 completed models, 14 numerical failures, 57 user-stopped runs, and one incomplete run**.

See the [experiment usage README](../README_IMAGENETTE_GC.md) for running commands and the [historical JSON archive](archive/) for earlier snapshots. Earlier progress snapshots are historical; this page is the consolidated comparison.
