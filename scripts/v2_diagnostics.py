"""Additional reference sampler analysis from four authenticated independent chains."""
import numpy as np
import torch,json
from p3.v2.runtime import load
from p3.v2.grid import DIR,CFG,ROOT,RUN
from p3.v2.selection import receipt
from p3.v2.rescore import check

def report():
    cfg=json.loads((DIR/'diagnostic_extension.json').read_text())
    chains=[]
    for seed in cfg['seeds']:
        name='nuts-'+str(seed)
        receipt(name)
        s=load(name,True)
        check(s['metrics']['seed']==seed,'chain mismatch')
        chains.append(s['draws'])
    x=np.asarray(chains)
    check(x.shape==(4,1500,25) and np.isfinite(x).all(),'sample coverage')
    original=load('posterior',True)
    ref=min(original['starts'],key=lambda v:v['curve'][-1][-1])
    idx=original['indices']
    a=x[:,:,:-3]
    import sys
    sys.path.insert(0,str(ROOT/"reference"))
    from nuts_bridge import rank_diagnostics
    stats=rank_diagnostics(a)
    sd=a.std((0,1))
    check((sd>0).all(),'degenerate chains')
    error=abs(ref['mu'].numpy()[idx]-a.mean((0,1)))/sd
    ratio=ref['sd'].numpy()[idx]/sd
    spread=np.ptp([v['mu'].numpy()[idx] for v in original['starts']],axis=0)/sd
    thresholds=CFG['vi']
    valid=np.isfinite(stats['rhat'])&np.isfinite(stats['bulk_ess'])&np.isfinite(stats['tail_ess'])
    passes=valid&(stats['rhat']<=thresholds['rhat'])&(stats['bulk_ess']>=100)&(stats['tail_ess']>=100)
    agrees=(error<=1)&(ratio>=.5)&(ratio<=2)&(spread<=2)
    rows=['# Posterior diagnostics','',
        'The original fixed-length HMC comparison failed. Eight tail ESS estimates were undefined. The verifier exited nonzero and issued no success receipt. No mechanistic anchor qualifies for an adaptive claim.',
        '', 'The follow-up uses four independent dense NUTS chains on the same training-only subset with 1,500 warmup and 1,500 saved draws per chain. It leaves the original eligibility decision intact.',
        '',f"Across 6,000 retained draws there were {int(x[:,:,-1].sum())} divergences. Mean acceptance was {x[:,:,-3].mean():.4f}. Of 22 coordinates, {int(passes.sum())} passed the reference mixing thresholds and {int((passes&agrees).sum())} also met the VI location, scale and multiple-start bounds.",
        '', 'Coordinates cover hierarchical scales, population slopes and personal slopes. The table aggregates by parameter family to protect individual estimates.',
        '', '| Coordinates | Count | Finite diagnostics | Worst R-hat | Minimum bulk ESS | Minimum tail ESS | Maximum location discrepancy in reference SDs | VI to reference SD range | Maximum start spread in reference SDs |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    from p3.v2.data import Cohort
    p,_=Cohort('diagnostic').problem('P4C')
    for name,subset in [('Scales',p.scale),('Population slopes',p.psl),('Personal slopes',p.ue[:3,6:].ravel())]:
        sel=np.isin(idx,np.arange(p.dim)[subset])
        check(sel.sum()>0,'missing parameter family')
        def fmt(v):return f'{v:.5g}' if np.isfinite(v) else 'undefined'
        rows.append('| '+name+' | '+' | '.join([str(sel.sum()),str(valid[sel].sum()),fmt(stats['rhat'][sel].max()),fmt(stats['bulk_ess'][sel].min()),fmt(stats['tail_ess'][sel].min()),fmt(error[sel].max()),fmt(ratio[sel].min())+' to '+fmt(ratio[sel].max()),fmt(spread[sel].max())])+' |')
    if not valid.all():
        rows+=['',f"The combined diagnostic failed. {int((~valid).sum())} of 22 coordinates have undefined mixing statistics. Individual replay receipts only establish correct draw counts, mean acceptance and divergence totals. The joint diagnostic exits nonzero and cannot qualify an adaptive model."]
    rows+=['','See [encrypted releases](COMPUTE.md) for posterior and nuts-27101 through nuts-27104.']
    (ROOT/'reports/v2/POSTERIOR.md').write_text('\n'.join(rows)+'\n')
    check(valid.all(),'undefined reference statistic')
if __name__=='__main__':report()
