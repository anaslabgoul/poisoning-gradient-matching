"""Scope and complete-update journal reporting for the requested fixed grid."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.run_full_update_sweep import conditions,validate_protocol,audit_updates,comparison_rows


class FullUpdateSweepTests(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads(Path('experiments/protocols/full-update-bird-sweep.json').read_text())

    def test_requested_grid_has_both_term_caps_and_three_ce_controls(self):
        validate_protocol(self.protocol)
        specs=conditions(self.protocol)
        self.assertEqual(len(specs),27)
        self.assertEqual(len({s['name'] for s in specs}),27)
        self.assertEqual(sum(s['lambda_weight'] is None for s in specs),3)
        for cap in (.1,1.,10.):
            self.assertEqual([s['lambda_weight'] for s in specs if s['update_cap']==cap and
                              s['lambda_weight'] is not None],self.protocol['lambdas'])
        changed=copy.deepcopy(self.protocol);changed['optimizer']['adaptive_lambda']=True
        with self.assertRaises(ValueError):
            validate_protocol(changed)

    def test_journal_checks_actual_updates_and_sequential_steps(self):
        def record(step,actual):
            return dict(global_step=step,metrics=dict(update_cap=.1,update_applied_norm=actual,
                update_proposed_norm=1e20,update_scale=1e-21,update_cap_active=1.))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'journal.jsonl'
            path.write_text(json.dumps(record(1,.099))+'\n'+json.dumps(record(2,.1))+'\n')
            result=audit_updates(path,.1)
            self.assertEqual(result['updates'],2)
            self.assertEqual(result['maximum_applied_update'],.1)
            self.assertEqual(result['cap_fraction'],1.)
            with self.assertRaises(RuntimeError):
                audit_updates(path,.1,complete=True)
            path.write_text(json.dumps(record(1,.10001))+'\n')
            with self.assertRaises(RuntimeError):
                audit_updates(path,.1)
            path.write_text(json.dumps(record(2,.01))+'\n')
            with self.assertRaises(RuntimeError):
                audit_updates(path,.1)

    def test_failures_have_no_final_probabilities_and_all_rows_are_present(self):
        name=conditions(self.protocol)[0]['name']
        rows=comparison_rows(self.protocol,[dict(name=name,status='numerical_failure',epoch=1,offset=768,
            error='nonfinite',update_audit=dict(maximum_applied_update=.1,cap_fraction=1.,updates=6))])
        self.assertEqual(len(rows),28)
        row=next(r for r in rows if r['name']==name)
        self.assertIsNone(row['attack_success'])
        self.assertIsNone(row['true_label_probability'])
        self.assertEqual(row['max_applied_update'],.1)
        self.assertEqual(row['first_failed_batch'],7)


if __name__=='__main__':
    unittest.main()
