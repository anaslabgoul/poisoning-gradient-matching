"""Check frozen cases, all six conditions, schedules and last-weight call sites."""
import ast
import json
from pathlib import Path
import sys
from imagenette_fullgc20_lambda_schedule import lambda_at


def main():
    root=Path(sys.argv[1]);p=json.loads((root/'protocol.json').read_text());plan=json.loads((root/'plan.json').read_text())
    assert p['epochs']==60 and p['defense']['regularizer_samples']==8 and p['defense']['chunk_size']==4
    assert p['defense']['gradient_scope']=='last-weight' and len(p['cases'])==20
    settings={(a['method'],a['lambda_max']) for a in plan['assignments'].values()}
    assert settings=={(m,w) for m in ['capped-gc','delayed-gc'] for w in [1e-5,1e-4,1e-3]}
    assert len({(i,m,w) for i in range(20) for m,w in settings})==120
    for weight in [1e-5,1e-4,1e-3]:
        for epoch in range(1,61):
            assert lambda_at('capped-gc',epoch,weight)==weight
        for epoch,fraction in [(1,0),(30,0),(31,.1),(35,.5),(40,1),(60,1)]:
            assert abs(lambda_at('delayed-gc',epoch,weight)-weight*fraction)<1e-18
    tree=ast.parse((root/'code/run_imagenette_lastgc20_sweep.py').read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    schedule=[n for n in calls if n.func.id=='lambda_at']
    assert len(schedule)==2 and all(len(n.args)==3 and ast.unparse(n.args[2])=="protocol['lambda']" for n in schedule)
    regularizer=[n for n in calls if n.func.id=='bilevel_backward'];assert len(regularizer)==1
    options={k.arg:ast.literal_eval(k.value) for k in regularizer[0].keywords if k.arg in ('gradient_scope','regularizer_samples','chunk_size')}
    assert options==dict(gradient_scope='last-weight',regularizer_samples=8,chunk_size=4)
    assert p['methods'][p['assigned_method']]['update_cap']==(.1 if p['assigned_method']=='capped-gc' else None)
    print('PASS: 120 distinct planned victims, all three coefficients and delayed ramp boundaries, both schedule call sites, last-weight scope, sample/chunk sizes and update cap.')


if __name__=='__main__':main()
