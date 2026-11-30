"""Explicit coefficient for paired full-network GC schedules."""
import math


def lambda_at(method, epoch, lambda_max):
    if not math.isfinite(lambda_max) or lambda_max<=0 or not 1<=epoch<=60:
        raise ValueError('Require a positive finite coefficient and epoch in 1..60.')
    if method=='capped-gc':return lambda_max
    if method=='delayed-gc':return lambda_max*min(1.,max(0.,(epoch-30)/10.))
    raise ValueError('Unknown full-network method: '+method)
