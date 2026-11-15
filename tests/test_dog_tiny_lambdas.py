"""Only the two requested models, matched frozen cache, and unchanged science."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.run_dog_tiny_lambdas import validate_protocol, verify_inputs
from experiments.run_small_lambda import SmallLambdaTrials


def protocol():
    return json.loads(Path('experiments/protocols/bilevel-dog-tiny-lambdas.json').read_text())


class DogTinyTests(unittest.TestCase):
    def test_only_two_new_lambdas_and_original_science(self):
        p = protocol()
        validate_protocol(p)
        self.assertEqual(p['case_keys'], [2000000000])
        self.assertEqual(p['victim_seeds'], [18001])
        self.assertEqual(p['epochs'], 40)
        p['lambdas'].append(1e-13)
        with self.assertRaises(ValueError):
            validate_protocol(p)
        p = protocol()
        p['optimizer']['learning_rate'] = .01
        with self.assertRaises(ValueError):
            validate_protocol(p)

    def test_cached_runner_never_brews_or_retrains_the_baseline(self):
        p = protocol()
        with tempfile.TemporaryDirectory() as directory:
            trial = object.__new__(SmallLambdaTrials)
            trial.out = Path(directory)/'new'
            trial.source = Path(directory)/'cached'
            trial.protocol = p
            trial.baseline = dict(name='trial-0-standard', seed=18001,
                                  target=dict(true_probability=.05, intended_probability=.95))
            trial.cases = [dict(key=2000000000, target_id=8745, poison_ids=list(range(500)))]
            trial.config = SimpleNamespace(seeds=[18001])
            trial.summarize_trials = Mock(return_value=dict(all_succeeded=False, attempted=3))
            trial.train_condition = Mock()
            trial.brew = Mock(side_effect=AssertionError('No new poison allowed'))
            with patch('experiments.run_small_lambda.load_state', return_value=dict(
                    poison_ids=torch.arange(500), target_id=8745, delta=torch.zeros(500, 1))):
                trial.run_cached()
            calls = trial.train_condition.call_args_list
            self.assertEqual([(c.args[1], c.args[2]) for c in calls], [(18001, 1e-11), (18001, 1e-12)])
            trial.brew.assert_not_called()
            saved = json.loads((trial.out/'runs/trial-0-standard.json').read_text())
            self.assertEqual(saved['target'], trial.baseline['target'])
            status = json.loads((trial.out/'status.json').read_text())
            self.assertEqual(status['expected'], 3)
            self.assertEqual(status['new_defended_trainings'], 2)
            self.assertEqual(status['cached_baselines'], 1)

    def test_hashes_and_matching_baseline_seed_are_required(self):
        p = protocol()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['runs', 'models', 'poisons']:
                (root/name).mkdir()
            case = dict(key=2000000000, target_id=8745, true_label=5, intended_label=6,
                        poison_ids=list(range(500)))
            config = dict(dataset='CIFAR10', model='ResNet18', train_size=None, epochs=40,
                batch_size=128, cases=[2000000000], seeds=[18001], precision='fp32',
                eps=16., budget=.01, radius=16., inner_steps=3, regularizer_samples=8)
            (root/'poisons/2000000000.pt').write_bytes(b'frozen poison')
            digest = hashlib.sha256(b'frozen poison').hexdigest()
            (root/'models/trial-0-standard.pt').write_bytes(b'frozen baseline')
            (root/'poisons/2000000000.json').write_text(json.dumps(dict(sha256=digest)))
            (root/'case.json').write_text(json.dumps(dict(case=case, classes=[
                'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'])))
            (root/'manifest.json').write_text(json.dumps(dict(config=config, cases=[case], protocol=p)))
            (root/'inputs_verified.json').write_text(json.dumps(dict(poison_sha256=digest)))
            baseline = dict(status='complete', seed=18001, case_key=2000000000, target_id=8745,
                            poisoned=True, history=[{}]*40, poison_sha256=digest)
            (root/'runs/trial-0-standard.json').write_text(json.dumps(baseline))
            p['frozen_files'] = {k: hashlib.sha256((root/k).read_bytes()).hexdigest() for k in p['frozen_files']}
            self.assertEqual(verify_inputs(p, root)[1], baseline)
            baseline['seed'] = 18002
            path = root/'runs/trial-0-standard.json'
            path.write_text(json.dumps(baseline))
            p['frozen_files']['runs/trial-0-standard.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(RuntimeError, 'baseline identity mismatch'):
                verify_inputs(p, root)
            (root/'poisons/2000000000.pt').write_bytes(b'changed poison')
            with self.assertRaisesRegex(RuntimeError, 'asset changed'):
                verify_inputs(p, root)


if __name__ == '__main__':
    unittest.main()
