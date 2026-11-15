# Four matched overnight rho experiments

Run one fresh bird victim with rho <= 100, and three fresh dog victims with
rho <= 1, 10 and 100. Every run uses lambda_max = 1e-7 and seed 18001.
Bird target 7171 -> airplane and dog target 8745 -> frog each reuse their
exact saved poison and matching undefended model. No brewing or baseline
training is authorized. Previously trained controlled models are not resumed.

The same CIFAR-10 ResNet18, 40 epochs, full-network regularizer, eight penalty
images, three inner ascent steps, precision, optimizer and RNG streams remain.
Log every applied/uncontrolled rho and effective lambda, epoch confidence,
final accuracy, true/attacker probabilities and natural log probabilities.
Keep numerical failures visible; do not silently change settings or retry
with a different seed. No deterministic-execution change is introduced.

The existing scheduler controller accepts optional WB_PROTOCOL for selecting
one protocol in experiments/run_rho_followups.py. Each run requires its own
output directory AND tmux socket, since tmux servers inherit their initial
environment. Submit the four exclusive single-task liparis jobs; Slurm
serializes them on the single GPU. Exact checkpoint continuation and exit
receipts remain in effect. The overnight cutoff is 16 November 2026,
08:00 Asia/Hebron (06:00 UTC). Four stable runs need about 6.5 GPU hours.

Example for the bird run, from the dedicated followup checkout:

```bash
export PYTHONNOUSERSITE=1
ulimit -c 0
WB_REPO="$PWD" WB_ROOT="$PWD/artifacts/bilevel-rho-100-bird" \
WB_PYTHON=/tmp/anas-bilevel-small-lambda-20261112/venv/bin/python \
WB_RUNNER=experiments/run_rho_followups.py \
WB_PROTOCOL=experiments/protocols/bilevel-rho-100-bird.json \
WB_JOB_NAME=wb-rho-b100 WB_TMUX_SOCKET=wb-rho-b100 WB_TMUX_SESSION=bird-100 \
WB_HARD_STOP_UTC=2026-11-16T06:00:00+00:00 \
bash experiments/host_bilevel_trials.sh start
```

For dog caps 1, 10 and 100 use the corresponding bilevel-rho-{cap}-dog.json
protocol, bilevel-rho-{cap}-dog output, wb-rho-d{cap} job/socket and dog-{cap}
session. The common runner rejects any other case, cap, lambda or seed.
