"""Create a fresh Linux study workspace from archived settings and saved assets.

This prepares files and verifies their identities; it never submits training.
"""
import argparse
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import socket
import tarfile


REPO=Path(__file__).resolve().parents[1]
ARCHIVE=REPO/'experiments/results/archive/imagenette-lastgc20-lambda-sweep'
CODE=[
    'experiments/run_imagenette_lastgc20_sweep.py',
    'experiments/manage_imagenette_lastgc20_sweep.py',
    'experiments/host_imagenette_lastgc20_sweep.sh',
    'experiments/verify_imagenette_lastgc20_sweep.py',
    'experiments/imagenette_fullgc20_lambda_schedule.py',
    'experiments/run_imagenette_gc14.py',
    'experiments/imagenette_gc_replay.py',
    'experiments/verify_imagenette_gc_replay.py',
    'forest/victims/bilevel.py',
    'forest/victims/bounded_sgd.py',
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def bundle_code(repo,root):
    """Normalize Windows line endings and freeze exactly the installed code."""
    installed={}
    for relative in CODE:
        name=Path(relative).name;data=(repo/relative).read_bytes().replace(b'\r\n',b'\n')
        (root/'code'/name).write_bytes(data);installed[name]=data
    with (root/'code.tar.gz').open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w') as archive:
                for name,data in sorted(installed.items()):
                    info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o755 if name.endswith('.sh') else 0o644
                    archive.addfile(info,io.BytesIO(data))
    return digest(root/'code.tar.gz')


def protocols_for(archive,root,source,bundle_sha,baseline_sha):
    plan=json.loads((archive/'plan.json').read_text());plan['root']=str(root);plan['source_bundle_sha256']=bundle_sha
    protocols={}
    for host,assignment in plan['assignments'].items():
        p=copy.deepcopy(json.loads((archive/('protocol-'+host+'.json')).read_text()))
        p.update(root=str(root),asset_root=str(source),source_bundle_sha256=bundle_sha,previous_results_sha256=baseline_sha)
        data=(json.dumps(p,indent=2,allow_nan=False)+'\n').encode('utf-8')
        assignment['protocol_sha256']=hashlib.sha256(data).hexdigest();protocols[host]=data
    return plan,protocols


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Existing complete saved-asset workspace on this machine.')
    parser.add_argument('--root',type=Path,required=True,help='New empty output workspace; use the same absolute path on all six machines.')
    parser.add_argument('--host',default=socket.gethostname().split('.')[0],help='One of the six host names in the archived plan.')
    args=parser.parse_args();source=args.source.resolve();root=args.root.resolve()
    if root==source or source in root.parents:raise ValueError('Use an output workspace outside the saved source workspace.')
    if root.exists() and any(root.iterdir()):raise ValueError('Output workspace must be empty; completed and stopped studies are never overwritten.')
    plan=json.loads((ARCHIVE/'plan.json').read_text())
    if args.host not in plan['assignments']:raise ValueError('Host must match the archived six-machine plan; adapt host names and the manager together on another cluster.')
    if socket.gethostname().split('.')[0]!=args.host:raise ValueError('Run preparation on the selected machine; verification uses its actual host name.')
    for relative in ['inputs/baseline-protocol.json','previous-results.json','previous-gc','venv','data','deps','code/reference']:
        if not (source/relative).exists():raise FileNotFoundError(source/relative)
    for i in range(20):
        if not (source/f'inputs/case{i:02d}/poison.pt').is_file():raise FileNotFoundError(source/f'inputs/case{i:02d}/poison.pt')
    for name in ['code','logs','runtime-tmp']:(root/name).mkdir(parents=True,exist_ok=True)
    bundle_sha=bundle_code(REPO,root)
    baseline=(source/'previous-results.json').read_bytes();(root/'previous-results.json').write_bytes(baseline)
    plan,protocols=protocols_for(ARCHIVE,root,source,bundle_sha,hashlib.sha256(baseline).hexdigest())
    write_json(root/'plan.json',plan);(root/'protocol.json').write_bytes(protocols[args.host])
    for relative in ['inputs','previous-gc','venv','data','deps','code/reference']:
        (root/relative).symlink_to(source/relative,target_is_directory=True)
    # Importing the manager does not import torch or start any workers.
    from manage_imagenette_lastgc20_sweep import prepare
    prepare(root)
    print('Prepared and verified a fresh workspace. No training jobs were submitted.')


if __name__=='__main__':main()
