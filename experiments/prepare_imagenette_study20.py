"""Freeze the additional six cases and verify the fourteen reused inputs."""
import argparse
import copy
import json
from pathlib import Path
import socket
import sys

from run_imagenette_gc14 import digest,write_json


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True)
    args=parser.parse_args();root=Path(args.root).resolve()
    template=json.loads((root/'code/imagenette-study20-four-methods.json').read_text())
    assert digest(root/'code/study20-code.tar.gz')==template['source_bundle_sha256']
    assert digest(root/'code/bilevel.py')=='de9f4b1ad51fe7e084fba194dd72c7b704cc86a5a975a72c48ec788f71795655'
    old=json.loads((root/'previous-gc/inputs/baseline-protocol.json').read_text())
    sys.path.insert(0,str(root/'code/reference/src'))
    from witchesbrew.config import Config
    from witchesbrew.data.datasets import build_datasets
    from witchesbrew.data.setup import build_case
    config=Config(**old['config']);config.cases=20
    config.data_path=str(root/'data/imagenette2-320')
    config.data_mean,config.data_std=old['normalization']['mean'],old['normalization']['std']
    config.overrides={**config.overrides,'cases':20}
    train,valid=build_datasets(config.dataset,config.data_path,config)
    assert len(train)==9469 and len(valid)==3925
    hosts=['truite','test-253','gardon','liparis'];selected=[]
    protocol=copy.deepcopy(template)
    for index in range(20):
        case=build_case(index,config,train,valid)
        path=Path(valid.base.samples[case.target_ids[0]][0]).relative_to(Path(config.data_path)).as_posix()
        resolved=dict(**case.to_dict(),target_path=path,surrogate_seed=case.seed,
            victim_seed=case.seed+7919,effective_surrogate_seed=case.seed%(2**32-1),
            effective_victim_seed=(case.seed+7919)%(2**32-1),
            host=old['cases'][index]['host'] if index<14 else hosts[index%4])
        assert len(case.poison_ids)==474 and case.target_class!=case.poison_class
        if index<14:
            assert resolved==old['cases'][index], 'An original target/poison identity changed.'
        else:
            protocol['cases'].append(dict(case_id=index,host=hosts[index%4],source_host=hosts[index%4],
                target=path,true_class=case.target_class_name,intended_class=case.poison_class_name,
                victim_seed=case.seed+7919,effective_victim_seed=(case.seed+7919)%(2**32-1),
                poison_sha256=None,result_sha256=None,gc_result_sha256=None,
                baseline_attack_success=None,baseline_validation_accuracy=None,
                gc_status=None,gc_attack_success=None,gc_validation_accuracy=None))
        selected.append(resolved)
    assert len({c['target_path'] for c in selected})==20
    assert len({c['victim_seed'] for c in selected})==20
    protocol['selection']='Keep original fourteen cases; extend the same predeclared case seed to six new distinct validation images and different intended labels, without inspecting predictions or outcomes.'
    frozen={**old,'config':config.to_dict(),'cases':selected,'victim_trainings_total':20,
            'surrogate_trainings_total':6}
    for path,value in [(root/'protocol.json',protocol),(root/'inputs/baseline-protocol.json',frozen)]:
        if path.exists():assert json.loads(path.read_text())==value
        else:write_json(path,value)
    host=socket.gethostname().split('.')[0]
    for case in protocol['cases']:
        if case['host']!=host:continue
        index=case['case_id'];folder=root/'inputs'/f'case{index:02d}'
        if index<14:
            if not folder.is_symlink():folder.symlink_to(root/'previous-gc/inputs'/f'case{index:02d}',target_is_directory=True)
            assert digest(folder/'poison.pt')==case['poison_sha256']
            assert digest(folder/'result.json')==case['result_sha256']
            assert digest(root/'previous-gc'/f'case{index:02d}'/'result.json')==case['gc_result_sha256']
        else:
            folder.mkdir(exist_ok=True)
            link=folder/'result.json'
            if not link.is_symlink():link.symlink_to(root/f'case{index:02d}'/'standard/result.json')
    print(json.dumps(dict(host=host,cases=20,assigned=[c['case_id'] for c in protocol['cases'] if c['host']==host],
        new_targets=[c['target'] for c in protocol['cases'][14:]],new_victims=52,reused_outcomes=28)),flush=True)


if __name__=='__main__':main()
