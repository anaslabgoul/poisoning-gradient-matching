"""Collect all four hosts until the eighty method outcomes have ended."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from compare_imagenette_study20 import merge


def write(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True);args=parser.parse_args()
    root=Path(args.root).resolve()
    with (root/'monitor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            snapshots=[];errors=[]
            for host in ['truite','test-253','gardon','liparis']:
                command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,
                    'python3 '+str(root)+'/code/compare_imagenette_study20.py --root '+str(root)]
                try:
                    data=json.loads(subprocess.check_output(command,text=True,timeout=30));snapshots.append(data)
                    write(root/('snapshot-'+host+'.json'),data)
                except Exception as error:errors.append(dict(host=host,error=str(error)))
            if not errors:
                result=merge(snapshots);result['checked_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                write(root/'comparison.json',result)
                print(json.dumps(dict(checked_utc=result['checked_utc'],terminal=result['terminal_outcomes'],methods=result['methods'])),flush=True)
                if result['finished']:return
            else:write(root/'monitor-errors.json',dict(checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),errors=errors))
            time.sleep(60)


if __name__=='__main__':main()
