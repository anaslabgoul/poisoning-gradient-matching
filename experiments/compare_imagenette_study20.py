"""Read per-case outcomes or combine host snapshots for the four-method study."""
import argparse
import itertools
import json
from pathlib import Path
import socket

METHODS=['standard','gc','capped-gc','delayed-gc']


def snapshot(root):
    p=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0];rows=[]
    for case in p['cases']:
        index=case['case_id']
        if case['host']!=host:continue
        for method in METHODS:
            if index<14 and method=='standard':
                rows.append(dict(case_id=index,host=host,method=method,status='complete',reused=True,epoch=60,
                    attack_success=case['baseline_attack_success'],validation_accuracy=case['baseline_validation_accuracy']));continue
            folder=root/'previous-gc'/f'case{index:02d}' if index<14 and method=='gc' else root/f'case{index:02d}'/method
            result=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
            state=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
            row=dict(case_id=index,host=host,method=method,reused=index<14 and method=='gc',
                status=result.get('status',state.get('phase','queued')),epoch=result.get('epochs',state.get('epoch')),
                processed=state.get('processed'),error=result.get('error',state.get('error')))
            if result.get('status')=='complete':
                row.update(attack_success=result['target']['attack_success'],target_correct=result['target']['target_correct'],
                    validation_accuracy=result['validation_accuracy'],poison_sha256=result['poison_sha256'],
                    cap_audit=result.get('cap_audit'))
            elif row['status']=='queued' and index>=14:
                source=root/f'case{index:02d}'/'source/result.json'
                if source.exists() and json.loads(source.read_text()).get('status')!='complete':row.update(status='blocked',error='Clean source failed; poison unavailable.')
                brew=root/f'case{index:02d}'/'brew/status.json'
                if brew.exists() and json.loads(brew.read_text()).get('phase') in ('failed','numerical_failure'):
                    row.update(status='blocked',error='Poison optimization failed; no valid shared poison.')
            rows.append(row)
    return dict(host=host,rows=rows)


def merge(snapshots):
    rows=sorted([r for d in snapshots for r in d['rows']],key=lambda r:(r['case_id'],METHODS.index(r['method'])))
    assert len(rows)==len({(r['case_id'],r['method']) for r in rows})==80
    summary={}
    for method in METHODS:
        subset=[r for r in rows if r['method']==method];done=[r for r in subset if r['status']=='complete']
        summary[method]=dict(completed=len(done),numerical_failures=sum(r['status']=='numerical_failure' for r in subset),
            other_failures=sum(r['status'] in ('failed','blocked') for r in subset),
            pending_or_training=sum(r['status'] not in ('complete','numerical_failure','failed','blocked') for r in subset),
            attack_success_rate=sum(r['attack_success'] for r in done)/len(done) if done else None,
            validation_accuracy=sum(r['validation_accuracy'] for r in done)/len(done) if done else None)
    paired={}
    for a,b in itertools.combinations(METHODS,2):
        pairs=[]
        for index in range(20):
            first=next(r for r in rows if r['case_id']==index and r['method']==a)
            second=next(r for r in rows if r['case_id']==index and r['method']==b)
            if first['status']==second['status']=='complete':pairs.append((first,second))
        paired[a+' -> '+b]=dict(completed_pairs=len(pairs),
            validation_change_pp=sum(100*(y['validation_accuracy']-x['validation_accuracy']) for x,y in pairs)/len(pairs) if pairs else None,
            first_attack_success_rate=sum(x['attack_success'] for x,y in pairs)/len(pairs) if pairs else None,
            second_attack_success_rate=sum(y['attack_success'] for x,y in pairs)/len(pairs) if pairs else None)
    terminal=sum(r['status'] in ('complete','numerical_failure','failed','blocked') for r in rows)
    return dict(cases=20,total_method_outcomes=80,terminal_outcomes=terminal,finished=terminal==80,
        methods=summary,paired=paired,rows=rows,
        interpretation='Only completed models enter accuracy and attack-success averages. Numerical failures remain separate and never count as successful defenses. Paired comparisons use the same completed case intersection.')


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root');parser.add_argument('--merge',nargs='+');parser.add_argument('--output')
    args=parser.parse_args();data=merge([json.loads(Path(p).read_text()) for p in args.merge]) if args.merge else snapshot(Path(args.root))
    text=json.dumps(data,indent=2,allow_nan=False)+'\n'
    if args.output:
        path=Path(args.output);temporary=path.with_suffix('.tmp');temporary.write_text(text);temporary.replace(path)
    print(text,end='',flush=True)


if __name__=='__main__':main()
