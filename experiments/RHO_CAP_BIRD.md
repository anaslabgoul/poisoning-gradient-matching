# Rerun the failed bird lambda 1e-7 with rho at most one

Attempt one 40-epoch defended victim using the original bird target 7171,
attacker class airplane, training seed 18001, and exact saved poison.
Reuse the hash-verified undefended checkpoint and the hash-verified failure
record from the fixed-lambda 1e-7 run. No new target, poison, baseline,
surrogate or seed search.

The nominal ceiling is lambda_max = 1e-7. Compute the classification gradient
g and the separate nominal penalty gradient h = lambda_max * grad(R).
Set scale = min(1, norm(g)/(norm(h)+epsilon)) and lambda_t = lambda_max * scale.
This is shrink-only control, not a rule forcing rho to equal one at every step.
The same full-network squared gradient-consistency penalty and three-step
inner maximization remain in place. No other optimizer intervention is added.

The controller uses detached FP64 norm reductions and rescaling, then stores
the mixed gradient in FP32. Check the actual stored increment relative to g
and reduce the scale slightly if necessary to respect rho <= 1 after rounding.
Nonfinite derivatives fail explicitly before the optimizer step. The cap
does not bound momentum or promise stability or protection.

The dataset/model, FP32/TF32 derivative computations, 8 penalty images from
each 128-image CE batch, normalization handling, optimizer, schedule and RNG
streams stay unchanged. Both true/attacker class probabilities and natural
log probabilities are recorded. The cached baseline's class confidences are
re-evaluated on its original 256-image test block, without retraining; its
original reported test accuracy is preserved.

Log every update to gradients/trial-0-lambda-1e-07.jsonl, including effective
lambda, uncontrolled rho, applied rho, both gradient norms and the cap flag.
On resume discard any journal tail beyond the restored checkpoint.
Save early update/BN diagnostics, epoch target confidence and failed states.
After completion, audit all 15,640 steps and write rho_summary.json.

Run from the dedicated liparis checkout:

```bash
export PYTHONNOUSERSITE=1
ulimit -c 0
WB_REPO="$PWD" WB_ROOT="$PWD/artifacts/bilevel-rho-cap-bird" \
WB_PYTHON=/tmp/anas-bilevel-small-lambda-20261112/venv/bin/python \
WB_RUNNER=experiments/run_rho_cap_bird.py WB_JOB_NAME=wb-rho-cap \
WB_HARD_STOP_UTC=2026-11-15T21:00:00+00:00 \
WB_TMUX_SOCKET=wb-rho-cap WB_TMUX_SESSION=rho-cap \
bash experiments/host_bilevel_trials.sh start
```

The tmux controller survives laptop shutdown and continues exact checkpoints
between scheduler allocations. The new request has a new cutoff of
15 November 2026, 23:00 Asia/Hebron (21:00 UTC), rather than inheriting an
earlier experiment's expired deadline.
