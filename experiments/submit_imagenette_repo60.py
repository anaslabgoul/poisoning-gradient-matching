"""Submit exactly seven serial cases on this host; fourteen across both hosts."""
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time

ROOT = Path('/Data/anas-imagenette-repo60-budget5-14-20261127')


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    host = socket.gethostname().split('.')[0]
    assert host in ('truite', 'test-253')
    protocol = json.loads((ROOT/'protocol.json').read_text())
    assert protocol['victim_trainings_total'] == 14 and protocol['config']['budget'] == .05
    protocol_hash = hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    with (ROOT/'submission.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = ROOT/'launch.json'
        if path.exists():
            launch = json.loads(path.read_text())
            assert launch['protocol_sha256'] == protocol_hash and launch['host'] == host
        else:
            launch = dict(host=host, protocol_sha256=protocol_hash,
                created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), jobs=[])
            write(path, launch)
        previous = None
        for case in protocol['cases']:
            if case['host'] != host:
                continue
            existing = next((j for j in launch['jobs'] if j['case_id'] == case['case_id']), None)
            if existing:
                previous = existing['job_id']
                continue
            number = case['case_id']
            command = ['sbatch', '--parsable', '--job-name=wb-b5-60-'+str(number),
                '--partition=SallesInfo', '--nodelist='+host, '--exclusive',
                '--nodes=1', '--ntasks=1', '--cpus-per-task=4', '--mem=24G',
                '--time=02:00:00', '--open-mode=append',
                '--output='+str(ROOT/f'logs/case{number:02d}-%j.log'),
                '--export=ALL,WB_ROOT='+str(ROOT)+',WB_CASE='+str(number)]
            if previous:
                command += ['--dependency=afterany:'+previous, '--kill-on-invalid-dep=yes']
            command.append(str(ROOT/'code/host_imagenette_repo60.sh'))
            job = subprocess.check_output(command, text=True).strip().split(';')[0]
            assert job.isdigit()
            launch['jobs'].append(dict(case_id=number, job_id=job,
                depends_on=previous, target=case['target_path'], victim_seed=case['effective_victim_seed']))
            write(path, launch)
            previous = job
        assert len(launch['jobs']) == 7
        print(json.dumps(launch, indent=2), flush=True)


if __name__ == '__main__':
    main()
