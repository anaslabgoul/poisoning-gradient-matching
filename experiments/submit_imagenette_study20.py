"""Program 52 new victims, six sources and six brewing tasks across four hosts."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time

from imagenette_study20_schedule import tasks_for


def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True);parser.add_argument('--first-only',action='store_true')
    args=parser.parse_args();root=Path(args.root).resolve();host=socket.gethostname().split('.')[0]
    protocol=json.loads((root/'protocol.json').read_text());tasks=tasks_for(protocol,host)
    assert protocol['new_victim_trainings']==52 and len(protocol['cases'])==20
    fingerprint=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX);path=root/'launch.json'
        if path.exists():
            launch=json.loads(path.read_text());assert launch['protocol_sha256']==fingerprint
        else:
            launch=dict(host=host,protocol_sha256=fingerprint,assigned_cases=[c['case_id'] for c in protocol['cases'] if c['host']==host],
                planned_tasks=tasks,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),jobs=[]);write(path,launch)
        previous=None
        for task in tasks[:1] if args.first_only else tasks:
            index,method=task['case_id'],task['method']
            existing=next((j for j in launch['jobs'] if j['case_id']==index and j['method']==method),None)
            if existing:previous=existing['job_id'];continue
            required=None
            if index>=14 and method!='source':
                predecessor={'brew':'source','standard':'brew'}.get(method,'standard')
                required=next(j['job_id'] for j in launch['jobs'] if j['case_id']==index and j['method']==predecessor)
            dependencies=[]
            if previous:dependencies.append(('afterok' if required==previous else 'afterany')+':'+previous)
            if required and required!=previous:dependencies.append('afterok:'+required)
            command=['sbatch','--parsable','--job-name=s20-'+str(index)+'-'+method,
                '--partition=SallesInfo','--nodelist='+host,'--exclusive','--nodes=1','--ntasks=1','--cpus-per-task=4',
                '--mem=24G','--time=02:00:00','--requeue','--open-mode=append',
                '--output='+str(root/f'logs/case{index:02d}-{method}-%j.log'),
                '--export=ALL,WB_ROOT='+str(root)+',WB_CASE='+str(index)+',WB_METHOD='+method]
            if dependencies:command+=['--dependency='+','.join(dependencies),'--kill-on-invalid-dep=yes']
            command.append(str(root/'code/host_imagenette_study20.sh'))
            job=subprocess.check_output(command,text=True).strip().split(';')[0];assert job.isdigit()
            launch['jobs'].append(dict(case_id=index,method=method,job_id=job,depends_on=previous,required_input_job=required,
                victim_seed=protocol['cases'][index]['victim_seed']));write(path,launch);previous=job
        assert len(launch['jobs'])==(1 if args.first_only else len(tasks))
        print(json.dumps(launch,indent=2),flush=True)


if __name__=='__main__':main()
