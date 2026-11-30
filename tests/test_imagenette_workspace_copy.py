"""Freeze fresh-workspace packaging without changing an archived experiment."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.prepare_imagenette_lastgc20_copy import ARCHIVE,REPO,bundle_code,protocols_for


class WorkspaceCopyTests(unittest.TestCase):
    def test_archive_is_reproducible_and_shell_scripts_have_linux_line_endings(self):
        with tempfile.TemporaryDirectory() as temporary:
            roots=[Path(temporary)/name for name in ['first','second']]
            for root in roots:(root/'code').mkdir(parents=True)
            self.assertEqual(bundle_code(REPO,roots[0]),bundle_code(REPO,roots[1]))
            self.assertNotIn(b'\r\n',(roots[0]/'code/host_imagenette_lastgc20_sweep.sh').read_bytes())

    def test_all_six_protocol_receipts_preserve_targets_poisons_and_seeds(self):
        plan,protocols=protocols_for(ARCHIVE,Path('/new-study'),Path('/saved-assets'),'a'*64,'b'*64)
        self.assertEqual(len(protocols),6)
        for host,data in protocols.items():
            p=json.loads(data);original=json.loads((ARCHIVE/('protocol-'+host+'.json')).read_text())
            self.assertEqual(p['cases'],original['cases'])
            self.assertEqual(p['defense'],original['defense'])
            self.assertEqual(p['lambda'],original['lambda'])
            self.assertEqual(plan['assignments'][host]['protocol_sha256'],hashlib.sha256(data).hexdigest())
            self.assertEqual(p['asset_root'],str(Path('/saved-assets')))
            self.assertEqual(p['root'],str(Path('/new-study')))


if __name__=='__main__':unittest.main()
