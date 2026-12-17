"""Fault injection against real restored forecast and planning inputs."""
import copy
import numpy as np
import torch
from p3.v2.runtime import load
from p3.v2.grid import registered
from p3.v2.verify import exact,close,path_score
from p3.v2.milestone import Recurrent,Cohort
from p3.v2.loop import trajectory,Tracker
from p3.v2.adapter import Bank
from p3.v2.neural import net_for
from p3.v2.predict import predict

def reject(reason,fn):
    try:fn()
    except ValueError as ex:
        if str(ex)!=reason:raise
        print('rejected',reason,flush=True)
        return 1
    raise AssertionError('undetected '+reason)

def run():
    torch.set_num_threads(3)
    keys=list(registered())
    count=reject('missing cell',lambda:exact(keys[:-1],keys,'missing cell'))
    d=Cohort('panel')
    d.bank=Bank(d,17,True)
    net=net_for(load('refit-17',True)['model'])
    ids=d.val[:4]
    def forecasts():return np.asarray(predict(net,d,ids))[:,5]
    baseline=forecasts()
    count+=reject('constant model',lambda:close(np.full_like(baseline,baseline.mean()),baseline,'constant model'))
    for p in net.transition.represent.parameters():p.detach().zero_()
    count+=reject('backbone bypass',lambda:close(forecasts(),baseline,'backbone bypass'))
    d=Cohort('development');e=Cohort('devworld')
    world=Recurrent(load('development-4',True)['model'],e,'cpu',torch.float64)
    twin=Recurrent(load('development-5',True)['model'],d,'cpu',torch.float64)
    ids=list(map(int,d.val[[0,1,-1]]))
    record=trajectory(world,twin,ids)
    verify=lambda a:path_score(a,ids,1701,0)
    verify(record)
    count+=reject('duplicate or missing patient',lambda:verify(dict(record,people=ids[:2]+ids[:1])))
    count+=reject('wrong stream',lambda:verify(dict(record,seed=1702)))
    altered=dict(record,scores=dict(record['scores'],gain=record['scores']['gain']+1))
    count+=reject('falsified score',lambda:verify(altered))
    bypass=trajectory(world,twin,ids,mode='frozen')
    def compare():
        for u,v in zip(record['logs'],bypass['logs']):
            close(u['rounds'][0]['values'],v['rounds'][0]['values'],'online update bypass')
    count+=reject('online update bypass',compare)
    assert count==7
    print('Matched all',count,'failure reasons')
if __name__=='__main__':run()
