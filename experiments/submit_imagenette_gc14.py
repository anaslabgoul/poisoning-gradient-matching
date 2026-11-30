"""Submit one matched GC victim per saved case, serially within each host."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--first-only',action='store_true')
    args=parser.parse_args();root=Path(args.root).resolve()
    protocol=json.loads((root/'protocol.json').read_text())
    host=socket.gethostname().split('.')[0]
    cases=[c for c in protocol['cases'] if c['host']==host]
    assert cases and protocol['new_victim_trainings']==14 and protocol['lambda']==1e-7
    fingerprint=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        path=root/'launch.json'
        if path.exists():
            launch=json.loads(path.read_text());assert launch['protocol_sha256']==fingerprint
        else:
            launch=dict(host=host,protocol_sha256=fingerprint,assigned_cases=[c['case_id'] for c in cases],
                created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),jobs=[])
            write(path,launch)
        previous=None
        for case in cases[:1] if args.first_only else cases:
            existing=next((j for j in launch['jobs'] if j['case_id']==case['case_id']),None)
            if existing:
                previous=existing['job_id'];continue
            index=case['case_id']
            command=['sbatch','--parsable','--job-name=gc14-'+str(index),
                '--partition=SallesInfo','--nodelist='+host,'--exclusive','--nodes=1',
                '--ntasks=1','--cpus-per-task=4','--mem=24G','--time=02:00:00','--requeue',
                '--open-mode=append','--output='+str(root/f'logs/case{index:02d}-%j.log'),
                '--export=ALL,WB_ROOT='+str(root)+',WB_CASE='+str(index)]
            if previous:
                command+=['--dependency=afterany:'+previous,'--kill-on-invalid-dep=yes']
            command.append(str(root/'code/host_imagenette_gc14.sh'))
            job=subprocess.check_output(command,text=True).strip().split(';')[0]
            assert job.isdigit()
            launch['jobs'].append(dict(case_id=index,job_id=job,depends_on=previous,
                victim_seed=case['victim_seed'],poison_sha256=case['poison_sha256']))
            write(path,launch);previous=job
        assert len(launch['jobs'])== (1 if args.first_only else len(cases))
        print(json.dumps(launch,indent=2),flush=True)


if __name__=='__main__':main()
