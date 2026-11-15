"""Matched case identity, cap 100 and scheduler protocol forwarding."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.run_rho_followups import validate_protocol, verify_failure_reference, verify_cached_inputs
from forest.victims.bilevel import cap_gradient_ratio


class RhoFollowupTests(unittest.TestCase):
    def test_only_four_requested_conditions_with_unchanged_science(self):
        for case, caps in [('bird', [100]), ('dog', [1, 10, 100])]:
            for cap in caps:
                p = json.loads(Path('experiments/protocols/bilevel-rho-%s-%s.json' % (cap, case)).read_text())
                validate_protocol(p)
                for field, value in [('victim_seeds', [18002]), ('lambdas', [1e-6]), ('fixed_target_id', 0)]:
                    bad = copy.deepcopy(p)
                    bad[field] = value
                    with self.assertRaises(ValueError): validate_protocol(bad)
                bad = copy.deepcopy(p)
                bad['optimizer']['learning_rate'] = .01
                with self.assertRaises(ValueError): validate_protocol(bad)
        p['rho_control']['limit'] = 1000.
        with self.assertRaises(ValueError): validate_protocol(p)

    def test_hundred_cap_bounds_the_actual_stored_increment(self):
        ce = [torch.tensor([1., 0.])]
        combined, metrics = cap_gradient_ratio(ce, [torch.tensor([0., 1e20])], limit=100.)
        actual = (combined[0].double()-ce[0].double()).norm()/ce[0].double().norm()
        self.assertEqual(float(actual), metrics['rho_applied'])
        self.assertGreater(float(actual), 99.99)
        self.assertLessEqual(float(actual), 100.)
        self.assertLess(metrics['scale'], 1.)
        self.assertEqual(float(combined[0][0]), 1.)

    def test_failure_reference_rejects_a_different_target_even_with_a_valid_hash(self):
        p = json.loads(Path('experiments/protocols/bilevel-rho-1-dog.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'failure.json'
            r = dict(status='numerical_failure', seed=18001, lambda_weight=1e-7,
                     case_key=2000000000, target_id=8745)
            def save():
                path.write_text(json.dumps(r))
                p['fixed_failure_reference'] = dict(directory=directory, file=path.name,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            save()
            self.assertEqual(verify_failure_reference(p), r)
            r['target_id'] = 7171
            save()
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'): verify_failure_reference(p)

    def test_dog_verification_preserves_source_optimizer_and_checks_classes(self):
        p = json.loads(Path('experiments/protocols/bilevel-rho-1-dog.json').read_text())
        case = dict(key=2000000000, target_id=8745, true_label=5, intended_label=6, poison_ids=list(range(500)))
        with patch('experiments.run_rho_followups.verify_dog', return_value=(dict(cases=[case]), {}, {})) as verify:
            verify_cached_inputs(p, Path('cached'))
            self.assertFalse(verify.call_args.args[0]['optimizer']['adaptive_lambda'])
            self.assertTrue(p['optimizer']['adaptive_lambda'])
            case['true_label'] = 2
            with self.assertRaisesRegex(RuntimeError, 'frozen target'): verify_cached_inputs(p, Path('cached'))

    @unittest.skipUnless(sys.platform != 'win32' and shutil.which('bash'), 'Linux scheduler wrapper check')
    def test_host_worker_forwards_the_selected_protocol(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'scheduler').mkdir()
            fake_srun = root/'srun'
            fake_srun.write_text('#!/usr/bin/env bash\nwhile [[ "$1" != bash ]]; do shift; done\nexec "$@"\n')
            fake_srun.chmod(0o755)
            runner = root/'runner.py'
            runner.write_text('import json,os,sys\nfrom pathlib import Path\nPath(os.environ["WB_ROOT"]).joinpath("arguments.json").write_text(json.dumps(sys.argv[1:]))\n')
            selected = str(root/'selected protocol.json')
            env = dict(os.environ, WB_REPO=str(repo), WB_ROOT=str(root), WB_PYTHON=sys.executable,
                       WB_RUNNER=str(runner), WB_PROTOCOL=selected, SLURM_JOB_ID='test',
                       PATH=str(root)+os.pathsep+os.environ['PATH'])
            subprocess.run(['bash', str(repo/'experiments/host_bilevel_trials.sh'), 'worker'], env=env, check=True)
            args = json.loads((root/'arguments.json').read_text())
            self.assertEqual(args[args.index('--protocol')+1], selected)
            self.assertEqual((root/'scheduler/test.python-exit').read_text().strip(), '0')


if __name__ == '__main__':
    unittest.main()
