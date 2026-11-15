# Same bird experiment, rho limited to ten

Train one new victim from the same original initialization seed 18001, using
the exact saved bird target 7171 / attacker class airplane poison. Keep
lambda_max = 1e-7. Change only the rho ceiling from 1 to 10. The controller
and numerical precision, CIFAR-10/ResNet18, 40 epochs, learning rate,
momentum, decay, inner solver, eight sampled penalty images and RNG streams
are unchanged. Do not continue the trained rho-one model or its checkpoint.

Use the same cached undefended model, with no new poison or baseline
training. Preserve every-step rho/effective-lambda/gradient diagnostics,
epoch confidence, final accuracy, probabilities and natural log probabilities.
Audit all 15,640 recorded updates against the limit of ten if training completes.
The prior rho-one experiment remains in its own immutable checkout/output.

```bash
export PYTHONNOUSERSITE=1
ulimit -c 0
WB_REPO="$PWD" WB_ROOT="$PWD/artifacts/bilevel-rho-cap-10-bird" \
WB_PYTHON=/tmp/anas-bilevel-small-lambda-20261112/venv/bin/python \
WB_RUNNER=experiments/run_rho_cap_10_bird.py WB_JOB_NAME=wb-rho-10 \
WB_HARD_STOP_UTC=2026-11-15T21:00:00+00:00 \
WB_TMUX_SOCKET=wb-rho-10 WB_TMUX_SESSION=rho-10 \
bash experiments/host_bilevel_trials.sh start
```

This uses a dedicated liparis checkout and tmux controller, with exact
checkpoint continuation across scheduler slices. The cutoff remains
15 November 2026, 23:00 Asia/Hebron (21:00 UTC).
