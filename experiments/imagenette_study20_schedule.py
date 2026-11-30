"""Fixed scientific settings for the matched twenty-case study."""


def lambda_at(method, epoch):
    if method in ('source', 'standard'):
        return 0.
    if method in ('gc', 'capped-gc'):
        return 1e-7
    if method == 'delayed-gc':
        return 1e-7*min(1.,max(0.,(epoch-30)/10.))
    raise ValueError('Unknown method: '+method)


def tasks_for(protocol, host):
    tasks=[]
    order=['delayed-gc','capped-gc'] if host in ('test-253','liparis') else ['capped-gc','delayed-gc']
    for case in protocol['cases']:
        if case['host'] != host:
            continue
        methods=order if case['case_id']<14 else ['source','brew','standard','gc']+order
        tasks.extend(dict(case_id=case['case_id'],method=method) for method in methods)
    return tasks
