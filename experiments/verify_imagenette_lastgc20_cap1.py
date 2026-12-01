"""Verify the 80-case high-lambda extension and cap-1 optimizer configuration."""
import ast
import collections
import json
from pathlib import Path
import sys
from imagenette_fullgc20_lambda_schedule import lambda_at


def verify(root):
    p=json.loads((root/'protocol.json').read_text());plan=json.loads((root/'plan.json').read_text())
    assert p['epochs']==60 and p['defense']['gradient_scope']=='last-weight'
    assert p['defense']['chunk_size']==4 and p['defense']['regularizer_samples']==8
    combinations=[]
    for assignment in plan['assignments'].values():
        assert assignment['lambda_max'] in (1e-2,1e-1)
        assert assignment['update_cap']==(1. if assignment['method']=='capped-gc' else None)
        combinations.extend((i,assignment['method'],assignment['lambda_max']) for i in assignment['case_ids'])
    expected={(i,m,w) for i in range(20) for m in ['capped-gc','delayed-gc'] for w in [1e-2,1e-1]}
    assert len(combinations)==len(set(combinations))==80 and set(combinations)==expected
    assert p['methods'][p['assigned_method']]['update_cap']==p['update_cap']
    for weight in [1e-2,1e-1]:
        for epoch in range(1,61):assert lambda_at('capped-gc',epoch,weight)==weight
        for epoch,fraction in [(1,0),(30,0),(31,.1),(35,.5),(40,1),(60,1)]:
            assert abs(lambda_at('delayed-gc',epoch,weight)-weight*fraction)<1e-15
    tree=ast.parse((root/'code/run_imagenette_lastgc20_cap1.py').read_text())
    calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call)]
    regularizer=[x for x in calls if isinstance(x.func,ast.Name) and x.func.id=='bilevel_backward']
    assert len(regularizer)==1
    options={k.arg:ast.literal_eval(k.value) for k in regularizer[0].keywords if k.arg in ('gradient_scope','chunk_size','regularizer_samples')}
    assert options==dict(gradient_scope='last-weight',chunk_size=4,regularizer_samples=8)
    cap_keywords=[k for c in calls for k in c.keywords if k.arg=='max_update_norm']
    assert len(cap_keywords)==1 and ast.unparse(cap_keywords[0].value)=="protocol['update_cap']"
    # Three independent representations must agree: optimizer argument, state
    # identity and both the per-step/final assertions use the requested bound.
    bound_assertions=[x for x in ast.walk(tree) if isinstance(x,ast.Assert) and "protocol['update_cap']" in ast.unparse(x.test)]
    assert len(bound_assertions)>=3
    print('PASS: 80 distinct case/method/coefficient combinations; last-weight scope; cap 1 propagated to optimizer and audits; delayed warmup/ramp unchanged.')


if __name__=='__main__':verify(Path(sys.argv[1]))
