"""Finish the idempotent Slurm submission when the shared controller recovers."""
import argparse
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import time

from imagenette_study20_schedule import tasks_for


def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True);args=parser.parse_args()
    root=Path(args.root).resolve();host=socket.gethostname().split('.')[0]
    protocol=json.loads((root/'protocol.json').read_text());tasks=tasks_for(protocol,host)
    with (root/'submit-controller.lock').open('a') as controller_lock:
        fcntl.flock(controller_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                response=subprocess.run(['squeue','-h','-u','anas.labgoul','-o','%i|%j'],capture_output=True,text=True,timeout=35)
                if response.returncode:raise RuntimeError(response.stderr.strip() or 'Scheduler unavailable.')
                active={name.strip():job.strip() for line in response.stdout.splitlines() if '|' in line for job,name in [line.split('|',1)]}
                # Reconcile a job accepted before a lost sbatch reply, rather than
                # submitting another copy of the same case and method.
                with (root/'submission.lock').open('a') as lock:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
                    path=root/'launch.json';launch=json.loads(path.read_text()) if path.exists() else None
                    if launch:
                        previous=None
                        for task in tasks:
                            index,method=task['case_id'],task['method']
                            existing=next((j for j in launch['jobs'] if j['case_id']==index and j['method']==method),None)
                            if existing:previous=existing['job_id'];continue
                            job=active.get('s20-'+str(index)+'-'+method)
                            if job:
                                required=None
                                if index>=14 and method!='source':
                                    predecessor={'brew':'source','standard':'brew'}.get(method,'standard')
                                    required=next(j['job_id'] for j in launch['jobs'] if j['case_id']==index and j['method']==predecessor)
                                launch['jobs'].append(dict(case_id=index,method=method,job_id=job,depends_on=previous,
                                    required_input_job=required,victim_seed=protocol['cases'][index]['victim_seed'],reconciled=True))
                                write(path,launch);previous=job
                write(root/'submission-status.json',dict(host=host,phase='submitting',planned_tasks=len(tasks),
                    updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                code=subprocess.call(['python3',str(root/'code/submit_imagenette_study20.py'),'--root',str(root)])
                launch=json.loads((root/'launch.json').read_text())
                if code==0 and len(launch['jobs'])==len(tasks):
                    write(root/'submission-status.json',dict(host=host,phase='complete',programmed_tasks=len(tasks),
                        updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));return
                raise RuntimeError('Submission interrupted; recorded jobs are preserved and will be reconciled.')
            except Exception as error:
                launch=json.loads((root/'launch.json').read_text()) if (root/'launch.json').exists() else {'jobs':[]}
                write(root/'submission-status.json',dict(host=host,phase='waiting_scheduler',programmed_tasks=len(launch['jobs']),
                    planned_tasks=len(tasks),last_error=str(error),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                print(str(error),flush=True);time.sleep(30)


if __name__=='__main__':main()
