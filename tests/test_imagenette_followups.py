import json
from pathlib import Path
import unittest

from experiments.run_imagenette_budget5 import validate_protocol


class FollowupProtocolTests(unittest.TestCase):
    def test_four_fresh_targets_preserve_every_user_hyperparameter(self):
        root=Path('experiments/protocols')
        original=json.loads((root/'imagenette-budget5-user-settings.json').read_text())
        paths=[];cases=[]
        for wave in (1,2):
            protocol=json.loads((root/('imagenette-budget5-followup-wave'+str(wave)+'.json')).read_text())
            validate_protocol(protocol)
            for key in ('optimizer','attack','epochs','batch_size','pretrained','victim_seed','surrogate_seed','source_files'):
                self.assertEqual(protocol[key],original[key])
            self.assertEqual(len(protocol['targets']),2)
            for target in protocol['targets']:
                self.assertNotEqual(target['true_wnid'],target['intended_wnid'])
                paths.append(target['path']);cases.append(target['case_id'])
        self.assertEqual(cases,[2,3,4,5])
        self.assertEqual(len(set(paths)),4)
        self.assertNotIn(original['targets'][0]['path'],paths)
        self.assertTrue(all('/n03888257/' not in p for p in paths))


if __name__=='__main__': unittest.main()
