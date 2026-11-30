"""Submit exactly four serial/per-host followups behind both existing jobs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def write(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--current-jobs',nargs=2,required=True,type=int)
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    destination=repo/'artifacts/imagenette-followups'
    destination.mkdir(parents=True,exist_ok=True)
    selection=json.loads((repo/'experiments/protocols/imagenette-budget5-followup-selection.json').read_text())
    assert [c['case_id'] for c in selection['cases']]==[2,3,4,5]
    assert [c['host'] for c in selection['cases']]==['truite','test-253','truite','test-253']
    fingerprint=hashlib.sha256(b''.join((repo/'experiments/protocols'/name).read_bytes()
        for name in ('imagenette-budget5-followup-selection.json','imagenette-budget5-followup-wave1.json',
                     'imagenette-budget5-followup-wave2.json'))).hexdigest()
    queue_path=destination/'queue.json'
    with (destination/'submission.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if queue_path.exists():
            queue=json.loads(queue_path.read_text())
            assert queue['protocol_sha256']==fingerprint and queue['current_jobs']==args.current_jobs
        else:
            # Verify current jobs exist before asking Slurm to create the barrier.
            for job in args.current_jobs:
                subprocess.run(['scontrol','show','job',str(job)],check=True,stdout=subprocess.DEVNULL)
            queue=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                current_jobs=args.current_jobs,protocol_sha256=fingerprint,remote_repo=str(repo),
                root='/Data/anas-imagenette-budget5-followups-20261126',
                selection=selection,expected_new_victims=4,victim_seed=18001,jobs=[])
            write(queue_path,queue)
        for case in selection['cases']:
            if any(row['case_id']==case['case_id'] for row in queue['jobs']):
                continue
            if case['wave']==1:
                dependencies=args.current_jobs
            else:
                predecessor=next(row for row in queue['jobs'] if row['case_id']==case['case_id']-2)
                dependencies=[int(predecessor['job_id'])]
            protocol='experiments/protocols/imagenette-budget5-followup-wave'+str(case['wave'])+'.json'
            environment=dict(os.environ,WB_REPO=str(repo),WB_CASE_ID=str(case['case_id']),
                WB_TARGET=str(case['local_target_index']),WB_PROTOCOL=protocol)
            command=['sbatch','--parsable','--job-name=wb-next-'+str(case['case_id']),
                '--partition=SallesInfo','--nodelist='+case['host'],'--exclusive','--nodes=1','--ntasks=1',
                '--cpus-per-task=4','--mem=24G','--time=02:00:00','--requeue','--signal=USR1@300',
                '--dependency=afterany:'+':'.join(str(j) for j in dependencies),
                '--kill-on-invalid-dep=yes','--export=ALL','--open-mode=append',
                '--output='+queue['root']+'/target-'+str(case['case_id'])+'/scheduler/training-%j.log',
                str(repo/'experiments/host_imagenette_followups.sh')]
            job=subprocess.check_output(command,text=True,env=environment).strip().split(';')[0]
            assert job.isdigit()
            queue['jobs'].append(dict(case_id=case['case_id'],job_id=job,host=case['host'],
                depends_on=dependencies,dependency_type='afterany',protocol=protocol,
                target=case['path'],true_label=case['true_name'],intended_label=case['intended_name'],
                local_target_index=case['local_target_index']))
            write(queue_path,queue)
            print('Queued case {} as job {} on {}, after {}'.format(case['case_id'],job,case['host'],dependencies),flush=True)
        assert len(queue['jobs'])==4
        print(json.dumps(queue,indent=2),flush=True)


if __name__=='__main__': main()
