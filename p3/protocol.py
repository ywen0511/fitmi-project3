"""Shared clock, budget, score, and allocation helpers for simulation."""
import numpy as np
from .cohort import config
LAYERS=config("REWARD_SPEC_v3")["layers"]["reward_layer"]
TASKS=tuple(LAYERS["J"])
SD=np.array([LAYERS["s_j"][k] for k in TASKS])
MEAN=np.array([LAYERS["m_j"][k] for k in TASKS])
NOISE=np.array([config("test_noise")["sigma_pre_rounding_reps_per_s"][k] for k in TASKS])
P95=np.array([config("covariates_A")["dose_p95"][k] for k in TASKS])
TEST_DAYS=tuple(range(0,183,14))
def validate(minutes, *, integral=False):
    a=np.asarray(minutes)
    if a.shape!=(182,10) or not np.isfinite(a).all() or (a<0).any() or (integral and not np.equal(a,np.floor(a)).all()):
        raise ValueError("Expected finite nonnegative daily task minutes for days 0..181")
    if a[168:].any() or (a.sum(1)>60+1e-8).any() or (a.reshape(26,7,10).sum((1,2))>180+1e-8).any():
        raise ValueError("Training window or budget violation")
    return a

def weights(weighting):
    if weighting not in ('main', 'sensitivity'):
        raise ValueError(weighting)
    w = LAYERS['weights'][weighting]
    beta = w['beta_j']
    return w, np.array([beta[k] for k in TASKS]) if isinstance(beta, dict) else np.full(10, beta)

def score(test_mean,stroke_weeks,patient_offset=0.,*,weighting='main'):
    y=np.asarray(test_mean)
    if y.shape[-1]!=10 or not np.isfinite(y).all() or np.any(np.asarray(stroke_weeks)<0):
        raise ValueError("Invalid 10-task test means or stroke clock")
    w,beta=weights(weighting)
    return (w['zeta0']+patient_offset+(beta*(y-MEAN)/SD).sum(-1)
            +w['zetaT']*(np.log1p(stroke_weeks)-3.2441)/.9449)

def observe(y,stroke_weeks,patient_offset,rng,*,weighting='main'):
    """Noisy assessments returned to an agent, never the clean score."""
    ac=score(y,stroke_weeks,patient_offset,weighting=weighting)
    w,_=weights(weighting)
    return (np.maximum(0,np.rint(15*(y+rng.normal(size=np.shape(y))*NOISE)))/15,
            np.rint(np.clip(ac+w["sigma_e"]*rng.normal(size=np.shape(ac)),0,30)))

def gamma(variant):
    if variant=='main': return np.ones(10)
    if variant=='S1': return np.array([.12 if k=='Wrist Flexion' else 1. for k in TASKS])
    if variant=='S2':
        rows=config('jointobs_B0')['per_task']
        g={r['task']:r['slope_within_corrected'] if r['verdict']!='insufficient' else 1. for r in rows}
        return np.array([g[k] for k in TASKS])
    if variant=='S3': return np.full(10,.7)
    raise ValueError(variant)

def retained_gain(delta,variant='main',*,weighting='main'):
    """Schedule-dependent part only. delta is change in pre-test b+x, reps/s."""
    _,beta=weights(weighting)
    return (beta*np.asarray(delta)*gamma(variant)/SD).sum(-1)

def fixed(name,typical=None,focus=(0,1,2)):
    a=np.zeros((182,10))
    day=np.arange(182)
    if name=='P0': pass
    elif name=='P1':
        if typical is None: raise ValueError("Fit typical (active days, minutes/day) in training patients")
        days,minutes=typical
        if not (isinstance(days,(int,np.integer)) and 1<=days<=7 and minutes>=0): raise ValueError(typical)
        a[(day<168)&(day%7<days)]=min(minutes,60,180/days)/10
    elif name in ('P2','P6','P7'):
        a[(day<168)&(day%7<6)]=3.
        if name=='P6': a[84:]=0.
        if name=='P7': a[:84]=0.
    elif name=='P3': a[:168]=2.5
    elif name=='P4': a[(day<168)&(day%7<3)]=6.
    elif name=='P5':
        if len(set(focus))!=3 or min(focus)<0 or max(focus)>=10: raise ValueError(focus)
        a[np.ix_((day<168)&(day%7<6),list(focus))]=3.
    else: raise ValueError(name)
    return validate(a)

def dose(minutes,level,direct,limit=2.073):
    """Draft duration bridge. Return capped dose and the saturation indicator.
    For a nonpositive baseline choose the zero solution, and count such events.
    """
    scale=np.asarray(minutes)*60/P95
    if np.any(scale<0) or np.any(np.asarray(direct)<0): raise ValueError("negative time or direct gain")
    def residual(u): return scale*np.maximum(0,level+direct*u**.3)-u
    positive=(scale>0)&(np.asarray(level)>0)
    lo=np.zeros_like(scale+level+direct,dtype=float)
    hi=lo+limit
    hit=positive&(residual(hi)>0)
    for _ in range(42):
        mid=(lo+hi)/2
        left=positive&(residual(mid)>0)
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return np.where(positive,np.where(hit,limit,(lo+hi)/2),0.),hit

