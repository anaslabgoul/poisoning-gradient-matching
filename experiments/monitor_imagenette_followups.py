"""Read-only tmux queue overview and small-report mirroring for one host."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time

from watch_imagenette_loss import mirror


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    queue_path=Path(args.queue)
    queue=json.loads(queue_path.read_text())
    host=socket.gethostname().split('.')[0]
    jobs=[row for row in queue['jobs'] if row['host']==host]
    assert len(jobs)==2
    root=Path(queue['root'])
    while True:
        command=['squeue','-h','-j',','.join(row['job_id'] for row in jobs),'-o','%i|%T|%N|%R']
        result=subprocess.run(command,capture_output=True,text=True)
        print('\n'+time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),flush=True)
        if result.returncode!=0:
            print('Scheduler status temporarily unavailable: '+result.stderr.strip(),flush=True)
        else:
            print(result.stdout.strip() or 'No followup jobs remain in the scheduler.',flush=True)
        finished=0
        for job in jobs:
            out=root/('target-'+str(job['case_id']))
            mirror(out,queue_path.parent/('target-'+str(job['case_id'])))
            path=out/'status.json'
            status=json.loads(path.read_text()) if path.exists() else dict(phase='queued')
            if status['phase'] in ('complete','complete_with_failures','failed'):
                finished+=1
            print('Target {}: {} -> {} | {}'.format(job['case_id'],job['true_label'],job['intended_label'],
                {k:status[k] for k in ('phase','condition','epoch','restart','iteration') if k in status}),flush=True)
        if finished==2:
            print('Both followups on this host have ended; reports are mirrored.',flush=True)
            return
        time.sleep(30)


if __name__=='__main__': main()
