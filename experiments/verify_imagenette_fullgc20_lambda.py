"""Coefficient, ramp, pairing, and objective checks for the lambda extension."""
import ast
import json
from pathlib import Path
import sys
from imagenette_fullgc20_lambda_schedule import lambda_at


def main():
    root=Path(sys.argv[1]);protocol=json.loads((root/'protocol.json').read_text())
    for epoch in range(1,61):
        assert lambda_at('capped-gc',epoch,1e-6)==1e-6
        assert abs(lambda_at('delayed-gc',epoch,1e-6)-10*lambda_at('delayed-gc',epoch,1e-7))<1e-20
    for epoch,value in [(1,0.),(30,0.),(31,1e-7),(35,5e-7),(40,1e-6),(60,1e-6)]:
        assert abs(lambda_at('delayed-gc',epoch,1e-6)-value)<1e-20
    tree=ast.parse((root/'code/run_imagenette_fullgc20_lambda1e6.py').read_text())
    calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='lambda_at']
    assert len(calls)==2 and all(len(x.args)==3 and ast.unparse(x.args[2])=="protocol['lambda']" for x in calls)
    regularizers=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='bilevel_backward']
    assert len(regularizers)==1
    assert any(k.arg=='gradient_scope' and isinstance(k.value,ast.Constant) and k.value.value=='all' for k in regularizers[0].keywords)
    assert protocol['lambda']==1e-6 and protocol['epochs']==60 and len(protocol['cases'])==20
    for method in ['capped-gc','delayed-gc']:
        assert protocol['methods'][method].get('lambda',protocol['methods'][method].get('lambda_max'))==1e-6
    print('PASS: all 60 epoch coefficients, delayed ramp boundaries, tenfold scaling, both runner call sites, full-network objective, and frozen protocol.')


if __name__=='__main__':main()
