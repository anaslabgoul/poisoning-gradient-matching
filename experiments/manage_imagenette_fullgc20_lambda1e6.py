"""Isolated forty-run full-network extension of the fixed twenty-case study."""
import argparse
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import socket
import subprocess
import time

HOSTS=['saumon','lieu']
METHODS=['capped-gc','delayed-gc']
OLD=Path('/Data/anas-imagenette-study20-20261128')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,data):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');p.replace(path)


def prepare(root):
    for name in ['inputs','data','venv','deps','previous-gc','code/reference']:
        assert (root/name).is_dir(), 'Missing transferred directory: '+name
    protocol=json.loads((root/'protocol.json').read_text())
    assert digest(root/'code.tar.gz')==protocol['source_bundle_sha256']
    assert digest(root/'previous-results.json')==protocol['previous_results_sha256']
    for name in ['logs','runtime-tmp']:(root/name).mkdir(exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0]
    assert protocol['case_count']==20 and protocol['new_victim_trainings']==40 and protocol['lambda']==1e-6
    assert protocol['defense']['gradient_scope']=='all' and protocol['defense']['chunk_size']==1
    receipts=[]
    for c in protocol['cases']:
        if c['host']!=host:continue
        folder=root/'inputs'/('case%02d'%c['case_id'])
        assert digest(folder/'poison.pt')==c['poison_sha256']
        receipts.append(dict(case_id=c['case_id'],poison_sha256=c['poison_sha256'],baseline_sha256=digest(folder/'result.json')))
    write(root/'input-verification.json',dict(host=host,cases=receipts,protocol_sha256=digest(root/'protocol.json')))
    print(json.dumps(dict(host=host,verified_cases=len(receipts))))


def tasks(protocol,host):
    order=METHODS if host=='saumon' else METHODS[::-1]
    return [dict(case_id=c['case_id'],method=m) for c in protocol['cases'] if c['host']==host for m in order]


def submit(root):
    host=socket.gethostname().split('.')[0];protocol=json.loads((root/'protocol.json').read_text());planned=tasks(protocol,host)
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                output=subprocess.check_output(['squeue','-h','-u','anas.labgoul','-o','%i|%j'],text=True,timeout=35)
                active={name.strip():job.strip() for line in output.splitlines() if '|' in line for job,name in [line.split('|',1)]}
                path=root/'launch.json'
                launch=json.loads(path.read_text()) if path.exists() else dict(host=host,protocol_sha256=digest(root/'protocol.json'),planned_tasks=planned,jobs=[])
                assert launch['protocol_sha256']==digest(root/'protocol.json')
                previous=None
                for t in planned:
                    index,method=t['case_id'],t['method'];name='fg6-'+str(index)+'-'+method
                    existing=next((j for j in launch['jobs'] if j['case_id']==index and j['method']==method),None)
                    if existing:previous=existing['job_id'];continue
                    job=active.get(name)
                    if job is None:
                        cmd=['sbatch','--parsable','--job-name='+name,'--partition=SallesInfo','--nodelist='+host,
                            '--exclusive','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=24G','--time=02:00:00',
                            '--requeue','--open-mode=append','--output='+str(root/f'logs/case{index:02d}-{method}-%j.log'),
                            '--export=ALL,WB_ROOT='+str(root)+',WB_CASE='+str(index)+',WB_METHOD='+method]
                        if previous:cmd+=['--dependency=afterany:'+previous,'--kill-on-invalid-dep=yes']
                        cmd.append(str(root/'code/host_imagenette_fullgc20_lambda1e6.sh'))
                        job=subprocess.check_output(cmd,text=True,timeout=40).strip().split(';')[0]
                    assert job.isdigit()
                    launch['jobs'].append(dict(**t,job_id=job,depends_on=previous,victim_seed=protocol['cases'][index]['victim_seed']))
                    write(path,launch);previous=job
                write(root/'submission-status.json',dict(host=host,phase='complete',programmed_tasks=len(launch['jobs'])))
                print(json.dumps(dict(host=host,programmed_tasks=len(launch['jobs']))),flush=True);return
            except Exception as error:
                write(root/'submission-status.json',dict(host=host,phase='waiting_scheduler',error=str(error)))
                print(str(error),flush=True);time.sleep(30)


def snapshot(root):
    protocol=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0];rows=[]
    for t in tasks(protocol,host):
        folder=root/('case%02d'%t['case_id'])/t['method']
        result=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        state=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
        row=dict(case_id=t['case_id'],host=host,method='full6-'+t['method'],status=result.get('status',state.get('phase','queued')),
            epoch=result.get('epochs',state.get('epoch')),processed=state.get('processed'),error=result.get('error',state.get('error')),
            train_seconds=result.get('train_seconds',state.get('train_seconds')),metrics=state.get('metrics'))
        if result.get('status')=='complete':
            assert result['identity']['protocol_sha256']==digest(root/'protocol.json')
            assert result['poison_sha256']==protocol['cases'][t['case_id']]['poison_sha256']
            row.update(validation_accuracy=result['validation_accuracy'],attack_success=result['target']['attack_success'],cap_audit=result.get('cap_audit'))
        rows.append(row)
    return dict(host=host,rows=rows,benchmark=json.loads((root/'benchmark.json').read_text()) if (root/'benchmark.json').exists() else None,
        launch=json.loads((root/'launch.json').read_text()) if (root/'launch.json').exists() else None)


def merge(root,snapshots,full7):
    previous=json.loads((root/'previous-results.json').read_text());new=[r for s in snapshots for r in s['rows']]
    assert len(new)==len({(r['case_id'],r['method']) for r in new})==40
    rows=previous['rows']+[r for r in full7['rows'] if r['method'].startswith('full-')]+new;methods=['standard','gc','capped-gc','delayed-gc','full-capped-gc','full-delayed-gc','full6-capped-gc','full6-delayed-gc'];summary={};paired={}
    assert len(rows)==len({(r['case_id'],r['method']) for r in rows})==160
    for method in methods:
        subset=[r for r in rows if r['method']==method];done=[r for r in subset if r['status']=='complete']
        summary[method]=dict(completed=len(done),numerical_failures=sum(r['status']=='numerical_failure' for r in subset),
            other_failures=sum(r['status'] in ('failed','blocked') for r in subset),
            pending_or_training=sum(r['status'] not in ('complete','numerical_failure','failed','blocked') for r in subset),
            validation_accuracy=sum(r['validation_accuracy'] for r in done)/len(done) if done else None,
            attack_success_rate=sum(r['attack_success'] for r in done)/len(done) if done else None)
    for a,b in itertools.combinations(methods,2):
        pairs=[]
        for index in range(20):
            x=next(r for r in rows if r['case_id']==index and r['method']==a);y=next(r for r in rows if r['case_id']==index and r['method']==b)
            if x['status']==y['status']=='complete':pairs.append((x,y))
        paired[a+' -> '+b]=dict(completed_pairs=len(pairs),
            validation_change_pp=sum(100*(y['validation_accuracy']-x['validation_accuracy']) for x,y in pairs)/len(pairs) if pairs else None,
            first_attack_success_rate=sum(x['attack_success'] for x,y in pairs)/len(pairs) if pairs else None,
            second_attack_success_rate=sum(y['attack_success'] for x,y in pairs)/len(pairs) if pairs else None)
    terminal=sum(r['status'] in ('complete','numerical_failure','failed','blocked') for r in new)
    return dict(cases=20,new_outcomes=40,new_terminal_outcomes=terminal,finished=terminal==40 and full7.get('finished',False),lambda1e7_finished=full7.get('finished',False),methods=summary,paired=paired,rows=rows,
        benchmarks={s['host']:s['benchmark'] for s in snapshots},checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        interpretation='Numerical failures excluded from accuracy and attack-success denominators and reported separately. Comparisons pair the same completed cases.')


def watch(root):
    with (root/'monitor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            snapshots=[]
            try:
                for host in HOSTS:
                    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,
                        'python3 '+str(root)+'/code/manage_imagenette_fullgc20_lambda1e6.py snapshot --root '+str(root)]
                    s=json.loads(subprocess.check_output(command,text=True,timeout=35));snapshots.append(s);write(root/('snapshot-'+host+'.json'),s)
                full7=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','truite',
                    'cat /Data/anas-imagenette-fullgc20-20261129/comparison.json'],text=True,timeout=35))
                write(root/'lambda1e7-comparison.json',full7)
                result=merge(root,snapshots,full7);result['lambda1e7_checked_utc']=full7.get('checked_utc');write(root/'comparison.json',result)
                print(json.dumps(dict(checked_utc=result['checked_utc'],terminal=result['new_terminal_outcomes'],methods=result['methods'])),flush=True)
                if result['finished']:return
            except Exception as error:write(root/'monitor-error.json',dict(error=str(error)))
            time.sleep(60)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('action',choices=['prepare','submit','snapshot','watch']);p.add_argument('--root',required=True)
    a=p.parse_args();root=Path(a.root)
    if a.action=='snapshot':print(json.dumps(snapshot(root),allow_nan=False));return
    globals()[a.action](root)


if __name__=='__main__':main()
