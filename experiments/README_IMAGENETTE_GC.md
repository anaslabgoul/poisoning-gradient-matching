# Imagenette gradient-consistency experiments

This branch contains the matched Witches' Brew experiments, last-layer and
full-network GC, capped SGD, delayed regularization, resumable runners, Slurm
queues, tests, and saved JSON results. Other experiment scripts and the workshop
LaTeX source are included too.

## Results

Start with the [consolidated results table](results/IMAGENETTE_RESULTS.md):
18 Imagenette settings, including both update caps and the stopped full-network
studies, plus the earlier CIFAR-10 ten-seed capped-GC comparison. The datasets
and experimental settings are labeled separately. The [Imagenette JSON](results/imagenette-consolidated.json)
and [CIFAR-10 JSON](results/cifar10-capped-gc-summary.json) preserve the outcomes,
completion/failure counts, and source records.

The latest last-layer sweep is saved in
[`results/archive/imagenette-lastgc20-lambda-sweep/final-results.json`](results/archive/imagenette-lastgc20-lambda-sweep/final-results.json).
It has **119 completed runs and one incomplete run**, with no recorded numerical
failures. Case 17 of capped GC at `1e-5` stopped during epoch 31 without a final
result; its interruption cause was not recorded. All study jobs and controllers
are now stopped. Incomplete runs are excluded from accuracy and attack-success
averages.

The JSON contains `summary`, all 120 per-case `rows`, and the undefended
`baseline`. Historical studies, protocols, and snapshots are in
[`results/archive/`](results/archive/); `index.json` lists their file hashes.
Prefer `final-results.json` or `final-comparison.json` over progress snapshots.

## Methods and fixed settings

- Same 20 targets, saved poisons and victim seeds; 60 epochs, batch 128.
- Imagenette-320, torchvision ResNet18, 5% poisoning (474/9,469 training images).
- SGD: LR `0.1`, momentum `0.9`, Nesterov, decay `5e-4`; LR drops at 14/24/35.
- GC uses eight sampled images, three inner ascent steps and radius `16/255`.
  `last-weight` compares the final classifier's **weight gradients only**;
  the outer derivative still trains the backbone. `all` compares every trainable
  parameter. The original Imagenette last-layer runs use a memory chunk of four.
- Capped GC bounds the complete optimizer update's global L2 norm at `0.1`,
  including momentum and weight decay. Its momentum arithmetic uses FP64.
- Delayed GC has no update cap: CE only in epochs 1–30, a linear lambda ramp
  in 31–40, then the requested coefficient through epoch 60.
- Attack success means prediction of the attacker's exact intended wrong class.
  Validation accuracy excludes the target (3,924 images). Numerical failures
  never count as successful defenses. These are fixed-poison experiments.

## Run the six-machine last-layer sweep

Use Linux/Slurm and the pinned environment: Python 3.9, PyTorch `2.8.0+cu128`,
torchvision `0.23.0+cu128`, NumPy, Pillow and PyYAML. The reference implementation
is [AdversarialML](https://github.com/khalilzzz/AdversarialML), commit
`1da06af78152cf7d1d7b080d7cffdc3b1be652b2`.

Dataset files, poison tensors, checkpoints, environments and raw logs are not
stored in Git. Reproduction requires the saved assets: `inputs/` (the frozen
`baseline-protocol.json`, 20 poison tensors, baseline results and receipts),
`previous-gc/`, `previous-results.json`, `venv/`, `deps/`,
`data/imagenette2-320/`, and the pinned `code/reference/` checkout.
The existing saved-asset workspace on each of the six machines is
`/Data/anas-imagenette-lastgc20-lambda-sweep-20261129`.

From this repository, run the following **on each machine**, using the same new
absolute output path on all six. Preparation verifies poison/baseline hashes
and creates new manifests; it does not submit jobs or overwrite the stopped study.

```bash
SOURCE=/Data/anas-imagenette-lastgc20-lambda-sweep-20261129
ROOT=/Data/imagenette-lastgc20-new-run
python3 experiments/prepare_imagenette_lastgc20_copy.py --source "$SOURCE" --root "$ROOT"
python3 "$ROOT/code/verify_imagenette_lastgc20_sweep.py" "$ROOT"
python3 "$ROOT/code/manage_imagenette_lastgc20_sweep.py" submit --root "$ROOT"
```

The archived assignment is 20 cases per machine:

- `truite`: capped `1e-5`; `test-253`: delayed `1e-5`.
- `gardon`: capped `1e-4`; `liparis`: delayed `1e-4`.
- `saumon`: capped `1e-3`; `lieu`: delayed `1e-3`.

The submitter uses the `SallesInfo` partition and serial dependencies per host.
Run it in `tmux` if the scheduler is unavailable so retries survive logout.
For another cluster, adapt host names, the partition and paths together with the
plan and its hash receipts. Do not bypass identity checks or reuse old checkpoints
under different settings.

Inspect one machine or collect all six (the collector needs SSH between hosts):

```bash
python3 "$ROOT/code/manage_imagenette_lastgc20_sweep.py" snapshot --root "$ROOT"
python3 "$ROOT/code/manage_imagenette_lastgc20_sweep.py" watch --root "$ROOT"
```

The collector writes `comparison.json`: completed counts, mean validation
accuracy, attack success, numerical failures and comparisons on matching cases.
Each run also saves `status.json`, `checkpoint.pt`, and a final `result.json`
and `victim.pt` when successful. Checkpoints preserve optimizer, scheduler,
minibatch order/offset and all RNG states; Slurm slices resume before two hours.

To stop a study, create `STOP_REQUESTED` under its root on **every host**, then
cancel only the job IDs in its `launch.json` with `scancel`. The marker prevents
new submissions and requeues; keep completed results and checkpoints.

## Cap-1 extension at lambda 1e-2 and 1e-1

The November 30 extension uses `run_imagenette_lastgc20_cap1.py` and
`manage_imagenette_lastgc20_cap1.py`: 20 cases for each of four settings (80 runs).
Capped GC uses a complete-update bound of **1.0**; delayed GC remains uncapped
with the same 30-epoch warmup and 10-epoch ramp. All other matched settings stay
fixed. The frozen host protocols are in
[`protocols/imagenette-lastgc20-cap1-highlambda/`](protocols/imagenette-lastgc20-cap1-highlambda/).
Their `case_ids` assignments split each capped setting across two hosts.

Its separate prepared root is
`/Data/anas-imagenette-lastgc20-cap1-highlambda-20261130`. Inspect it using:

```bash
python3 "$ROOT/code/manage_imagenette_lastgc20_cap1.py" snapshot --root "$ROOT"
```

Set `ROOT` to that extension's directory. Its job wrapper uses a short
`/tmp/wbhi-$SLURM_JOB_ID` temporary path because PyTorch's shared-memory sockets
cannot use arbitrarily long paths. Initial startup attempts failed before any
model update; their records are preserved under `startup-attempt-1/` separately
from training/numerical outcomes.

## Earlier workflows and checks

`run_imagenette_study20.py` handles the original four-method study;
`run_imagenette_fullgc20.py` and `run_imagenette_fullgc20_lambda1e6.py` handle
the stopped full-network studies. Their frozen protocols and results are also
archived. The earlier CIFAR workflows remain documented in [README.md](README.md).

From the repository root, run the main CPU objective/optimizer/resume checks:

```bash
python -m unittest tests.test_bilevel tests.test_bounded_sgd tests.test_last_layer_bilevel tests.test_bilevel_runner tests.test_imagenette_workspace_copy
python experiments/verify_imagenette_gc_replay.py
```

The broader unit suite passed 100 tests with two additional skips, including the
fresh-workspace helper checks. The preparation commands above were also verified
on Linux against all 20 saved poison identities without submitting jobs.
Full automatic discovery also encounters two legacy dataset
scripts requiring external paths/CLI arguments, and a Windows-specific NumPy
integer-range error in the attack integration test. The Imagenette training runs
and their final histories were verified separately on the six Linux hosts.
