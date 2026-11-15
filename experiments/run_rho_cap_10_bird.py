"""Same bird lambda ceiling, seed and poison; change only the rho ceiling to 10."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_rho_cap_bird import main

if __name__ == '__main__':
    sys.exit(main(default_protocol='experiments/protocols/bilevel-rho-cap-10-bird.json',
                  default_output='artifacts/bilevel-rho-cap-10-bird', expected_limit=10.))
