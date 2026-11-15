# Dog-to-frog case: lambda 1e-11 and 1e-12

Attempt exactly two defended models, with seed 18001 and the exact saved
poison targeting dog image 8745 as frog. Reuse the completed undefended
baseline from `~/poisoning-gradient-new-target`; all source assets are
hash-verified. No new target, poison, baseline or surrogate training.

The full CIFAR-10/ResNet18, 40 epochs, optimizer, full-network bilevel
penalty, 8 sampled penalty images, three inner ascent steps, FP32/TF32,
RNG handling and diagnostic observations are unchanged. Only lambda changes.
Record true/attacker class probabilities and natural log probabilities,
accuracy, time, memory, gradient/update/BN diagnostics and explicit failures.
The very small weights can be affected by FP32 gradient accumulation;
diagnostics describe the applied gradient increment, without changing precision.

Use the dedicated checkout on liparis:

```bash
export PYTHONNOUSERSITE=1
ulimit -c 0
WB_REPO="$PWD" WB_ROOT="$PWD/artifacts/bilevel-dog-tiny-lambdas" \
WB_PYTHON=/tmp/anas-bilevel-small-lambda-20261112/venv/bin/python \
WB_RUNNER=experiments/run_dog_tiny_lambdas.py WB_JOB_NAME=wb-dog-tiny \
WB_HARD_STOP_UTC=2026-11-15T15:00:00+00:00 \
WB_TMUX_SOCKET=wb-dog-tiny WB_TMUX_SESSION=dog-tiny \
bash experiments/host_bilevel_trials.sh start
```

The new request starts immediately and has its own cutoff: 15 November
2026, 17:00 Asia/Hebron (15:00 UTC). The previous experiment's morning
cutoff is not reused. The tmux controller checkpoints and continues across
scheduler slices, survives laptop shutdown and stops after both outcomes.
