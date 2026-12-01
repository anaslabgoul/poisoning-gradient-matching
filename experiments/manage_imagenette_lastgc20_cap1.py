"""Schedule and compare four last-weight GC settings, cap 1 on twenty fixed victims."""
import argparse
import fcntl
import hashlib
import itertools
import math
import json
from pathlib import Path
import socket
import subprocess
import time

HOSTS=['truite','test-253','gardon','liparis','saumon','lieu']
TERMINAL=('complete','numerical_failure','failed','blocked','stopped','incomplete')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def tasks(protocol,host):
    assert protocol['host']==host
    return [dict(case_id=i,method=protocol['assigned_method']) for i in protocol['assigned_case_ids']]


def prepare(root):
    p=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0]
    plan=json.loads((root/'plan.json').read_text());assignment=plan['assignments'][host]
    assert p['host']==host and p['lambda']==assignment['lambda_max'] and p['assigned_method']==assignment['method']
    assert p['assigned_case_ids']==assignment['case_ids'] and p['update_cap']==assignment['update_cap']
    assert p['update_cap']==(1. if p['assigned_method']=='capped-gc' else None)
    assert p['defense']['gradient_scope']=='last-weight' and p['defense']['chunk_size']==4 and p['epochs']==60
    assert digest(root/'protocol.json')==assignment['protocol_sha256']
    assert digest(root/'code.tar.gz')==p['source_bundle_sha256']
    assert digest(root/'previous-results.json')==p['previous_results_sha256']
    asset=Path(p['asset_root'])
    for name,target in [('venv',asset/'venv'),('data',asset/'data'),('deps',asset/'deps'),('code/reference',asset/'code/reference')]:
        dest=root/name
        if not dest.exists():dest.symlink_to(target,target_is_directory=True)
        assert dest.resolve()==target.resolve()
    receipts=[]
    for c in p['cases']:
        i=c['case_id'];folder=root/'inputs'/f'case{i:02d}'
        assert digest(folder/'poison.pt')==c['poison_sha256']
        baseline=digest(folder/'result.json')
        expected=c['result_sha256'] if i<14 else json.loads((folder/'standard-receipt.json').read_text())['result_sha256']
        assert baseline==expected
        if i<14:assert digest(root/'previous-gc'/f'case{i:02d}/result.json')==c['gc_result_sha256']
        receipts.append(dict(case_id=i,poison_sha256=c['poison_sha256'],baseline_sha256=baseline))
    write(root/'input-verification.json',dict(host=host,protocol_sha256=digest(root/'protocol.json'),cases=receipts))
    print(json.dumps(dict(host=host,verified_cases=len(receipts),condition=p['condition_id'])),flush=True)


def submit(root):
    p=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0];planned=tasks(p,host)
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (root/'STOP_REQUESTED').exists():
            try:
                active_text=subprocess.check_output(['squeue','-h','-u','anas.labgoul','-o','%i|%j'],text=True,timeout=35)
                active={name.strip():job.strip() for line in active_text.splitlines() if '|' in line for job,name in [line.split('|',1)]}
                path=root/'launch.json'
                launch=json.loads(path.read_text()) if path.exists() else dict(host=host,condition=p['condition_id'],protocol_sha256=digest(root/'protocol.json'),jobs=[])
                assert launch['protocol_sha256']==digest(root/'protocol.json');previous=None
                for t in planned:
                    if (root/'STOP_REQUESTED').exists():return
                    i,m=t['case_id'],t['method'];name='llhi'+str(int(-math.log10(p['lambda'])))+'-'+str(i)+'-'+m
                    existing=next((j for j in launch['jobs'] if j['case_id']==i),None)
                    if existing:previous=existing['job_id'];continue
                    job=active.get(name)
                    if job is None:
                        command=['sbatch','--parsable','--job-name='+name,'--partition=SallesInfo','--nodelist='+host,
                            '--exclusive','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=24G','--time=02:00:00',
                            '--requeue','--open-mode=append','--output='+str(root/f'logs/case{i:02d}-{m}-%j.log'),
                            '--export=ALL,WB_ROOT='+str(root)+',WB_CASE='+str(i)+',WB_METHOD='+m]
                        if previous:command+=['--dependency=afterany:'+previous,'--kill-on-invalid-dep=yes']
                        command.append(str(root/'code/host_imagenette_lastgc20_cap1.sh'))
                        job=subprocess.check_output(command,text=True,timeout=40).strip().split(';')[0]
                    assert job.isdigit()
                    launch['jobs'].append(dict(**t,job_id=job,depends_on=previous,victim_seed=p['cases'][i]['victim_seed'],lambda_max=p['lambda']))
                    write(path,launch);previous=job
                assert len(launch['jobs'])==len(planned)
                write(root/'submission-status.json',dict(host=host,phase='complete',programmed_tasks=len(planned),condition=p['condition_id']))
                print(json.dumps(dict(host=host,programmed_tasks=len(planned))),flush=True);return
            except Exception as error:
                write(root/'submission-status.json',dict(host=host,phase='waiting_scheduler',error=str(error)))
                print(str(error),flush=True);time.sleep(30)


def snapshot(root):
    p=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0];rows=[]
    for t in tasks(p,host):
        folder=root/f'case{t["case_id"]:02d}'/t['method']
        result=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        state=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
        row=dict(case_id=t['case_id'],host=host,method=p['condition_id'],raw_method=t['method'],lambda_max=p['lambda'],
            update_cap=p['update_cap'],status=result.get('status',state.get('phase','queued')),epoch=result.get('epochs',state.get('epoch')),
            processed=state.get('processed'),error=result.get('error',state.get('error')),metrics=state.get('metrics'))
        if not result and (root/'STOP_REQUESTED').exists():row['status']='stopped'
        if result.get('status')=='complete':
            assert result['identity']['protocol_sha256']==digest(root/'protocol.json')
            assert result['poison_sha256']==p['cases'][t['case_id']]['poison_sha256'] and result['lambda_max']==p['lambda']
            row.update(validation_accuracy=result['validation_accuracy'],attack_success=result['target']['attack_success'],cap_audit=result.get('cap_audit'))
        rows.append(row)
    return dict(host=host,condition=p['condition_id'],rows=rows)


def merge(root,snapshots):
    plan=json.loads((root/'plan.json').read_text());previous=json.loads((root/'previous-results.json').read_text())
    new=[r for s in snapshots for r in s['rows']]
    assert len(new)==len({(r['case_id'],r['method']) for r in new})==80
    rows=previous['rows']+new;methods=list(dict.fromkeys([r['method'] for r in rows]))
    summary={};paired={}
    for method in methods:
        subset=[r for r in rows if r['method']==method];done=[r for r in subset if r['status']=='complete']
        assert len(subset)==20
        summary[method]=dict(completed=len(done),numerical_failures=sum(r['status']=='numerical_failure' for r in subset),
            other_failures=sum(r['status'] in ('failed','blocked') for r in subset),stopped=sum(r['status']=='stopped' for r in subset),incomplete=sum(r['status']=='incomplete' for r in subset),
            pending_or_training=sum(r['status'] not in TERMINAL for r in subset),
            validation_accuracy=sum(r['validation_accuracy'] for r in done)/len(done) if done else None,
            attack_success_rate=sum(r['attack_success'] for r in done)/len(done) if done else None)
    for a,b in itertools.combinations(methods,2):
        pairs=[]
        for i in range(20):
            x=next(r for r in rows if r['case_id']==i and r['method']==a);y=next(r for r in rows if r['case_id']==i and r['method']==b)
            if x['status']==y['status']=='complete':pairs.append((x,y))
        paired[a+' -> '+b]=dict(completed_pairs=len(pairs),case_ids=[x['case_id'] for x,y in pairs],
            validation_change_pp=sum(100*(y['validation_accuracy']-x['validation_accuracy']) for x,y in pairs)/len(pairs) if pairs else None,
            first_attack_success_rate=sum(x['attack_success'] for x,y in pairs)/len(pairs) if pairs else None,
            second_attack_success_rate=sum(y['attack_success'] for x,y in pairs)/len(pairs) if pairs else None)
    terminal=sum(r['status'] in TERMINAL for r in new)
    return dict(cases=20,new_outcomes=80,new_terminal_outcomes=terminal,finished=terminal==80,methods=summary,paired=paired,rows=rows,
        checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),interpretation='Only completed models enter accuracy and attack-success denominators. Numerical failures and user-stopped runs are separate. Paired comparisons use the same completed case intersection.')


def watch(root):
    with (root/'monitor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (root/'STOP_REQUESTED').exists():
            try:
                snapshots=[]
                for host in HOSTS:
                    cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,'python3 '+str(root)+'/code/manage_imagenette_lastgc20_cap1.py snapshot --root '+str(root)]
                    data=json.loads(subprocess.check_output(cmd,text=True,timeout=35));snapshots.append(data);write(root/('snapshot-'+host+'.json'),data)
                data=merge(root,snapshots);write(root/'comparison.json',data)
                print(json.dumps(dict(checked_utc=data['checked_utc'],terminal=data['new_terminal_outcomes'],methods=data['methods'])),flush=True)
                if data['finished']:return
            except Exception as error:write(root/'monitor-error.json',dict(error=str(error)))
            time.sleep(60)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('action',choices=['prepare','submit','snapshot','watch']);parser.add_argument('--root',required=True)
    a=parser.parse_args();root=Path(a.root)
    if a.action=='snapshot':print(json.dumps(snapshot(root),allow_nan=False));return
    globals()[a.action](root)


if __name__=='__main__':main()
