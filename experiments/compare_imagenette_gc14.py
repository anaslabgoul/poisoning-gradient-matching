"""Collect or merge per-host matched GC results without running any training."""
import argparse
import json
from pathlib import Path
import socket


def snapshot(root):
    protocol=json.loads((root/'protocol.json').read_text());host=socket.gethostname().split('.')[0]
    rows=[]
    for case in protocol['cases']:
        if case['host']!=host:continue
        directory=root/f'case{case["case_id"]:02d}'
        result=json.loads((directory/'result.json').read_text()) if (directory/'result.json').exists() else {}
        status=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {}
        row=dict(case_id=case['case_id'],host=host,target=case['target'],
            baseline_attack_success=case['baseline_attack_success'],
            baseline_validation_accuracy=case['baseline_validation_accuracy'],
            status=result.get('status',status.get('phase','queued')),epoch=status.get('epoch'),
            processed=status.get('processed'),metrics=status.get('metrics'),error=result.get('error',status.get('error')))
        if result.get('status')=='complete':
            row.update(attack_success=result['target']['attack_success'],
                target_correct=result['target']['target_correct'],
                validation_accuracy=result['validation_accuracy'],
                validation_change_pp=result['validation_change_pp'],poison_sha256=result['poison_sha256'])
        rows.append(row)
    return dict(host=host,baseline_attack_success_rate=protocol['baseline_attack_success_rate'],
        baseline_mean_validation_accuracy=protocol['baseline_mean_validation_accuracy'],rows=rows)


def merge(snapshots):
    rows=sorted([row for data in snapshots for row in data['rows']],key=lambda r:r['case_id'])
    assert len({r['case_id'] for r in rows})==len(rows)==14
    done=[r for r in rows if r['status']=='complete']
    failures=[r for r in rows if r['status'] in ('numerical_failure','failed')]
    mean=lambda key:sum(r[key] for r in done)/len(done) if done else None
    return dict(total=14,completed=len(done),failures=len(failures),
        baseline_attack_success_rate=10/14,
        baseline_mean_validation_accuracy=snapshots[0]['baseline_mean_validation_accuracy'],
        gc_attack_success_rate_among_completed=mean('attack_success'),
        baseline_attack_success_rate_on_same_completed_cases=mean('baseline_attack_success'),
        gc_mean_validation_accuracy=mean('validation_accuracy'),
        mean_paired_validation_change_pp=mean('validation_change_pp'),
        baseline_successes_blocked=sum(r['baseline_attack_success']==1 and r['attack_success']==0 for r in done),
        failure_policy='Failed training is retained and is never counted as an attack blocked.',rows=rows)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root');parser.add_argument('--merge',nargs='+');parser.add_argument('--output')
    args=parser.parse_args()
    if args.merge:data=merge([json.loads(Path(p).read_text()) for p in args.merge])
    else:data=snapshot(Path(args.root))
    text=json.dumps(data,indent=2,allow_nan=False)+'\n'
    if args.output:Path(args.output).write_text(text)
    print(text,end='',flush=True)


if __name__=='__main__':main()
