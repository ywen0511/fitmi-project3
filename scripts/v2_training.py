"""Sanitized tables calculated solely from authenticated panel and inner evidence."""
from pathlib import Path
import json,os
import numpy as np
from p3.v2.grid import ROOT,DIR,NEURAL,NAMES
from p3.v2.selection import receipt
from p3.v2.runtime import load
from p3.v2.rescore import score,expand
from p3.v2.data import split_rows,Cohort
from p3.v2.analysis import forecast_intervals

def render():
    d=Cohort('panel')
    training=['# Neural fitting evidence','',
        'Both configurations were trained and scored on the same inner split. Each panel model fits on all 160 training patients for the epoch count selected inside that split. The refit has no early stopping on the 51 panel patients. The final two columns show the unnormalized small-batch squared error after 200 updates and the corresponding persistence error. These fitting checks use a separate small training batch.',
        '', '| Cell | Width | Context | Parameters | Windows | Targets 1–48 | Targets after 48 | Epochs | Selected | Updates | CPU preparation seconds | Provisional | Initial SSE | Final SSE | Persistence SSE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    curves=['# Inner learning curves','',
        'The loss and gradient norm refer to the final minibatch of each epoch. Validation RMSE and CRPS average the one-visit and five-visit patient-balanced scores.',
        '', '| Cell | Epoch | Loss | Validation RMSE | Validation CRPS | Gradient norm |','|---|---:|---:|---:|---:|---:|']
    for i in sorted(NEURAL):
        for k in [f'inner-{i}-0',f'inner-{i}-1',f'refit-{i}']:
            receipt(k)
            s=load(k,True);v=s['coverage'];width,window=s['model']['setting']
            training.append(f"| {k} | {width} | {window} | {s['parameters']} | {v['windows']} | {v['early']} | {v['late']} | {s['epoch']} | {s['selected']} | {s['step']} | {s['preprocess_seconds']:.3g} | {s['metrics']['provisional']} | {s['overfit'][0][2]:.5g} | {s['overfit'][-1][2]:.5g} | {s['overfit'][-1][3]:.5g} |")
            if k.startswith('inner'):
                for epoch,loss,rmse,crps,norm in s['curve']:
                    curves.append(f'| {k} | {epoch} | {loss:.6g} | {rmse:.6g} | {crps:.6g} | {norm:.6g} |')
    training.extend(['','See [all epoch values](CURVES.md) and [release and compute evidence](COMPUTE.md). The parameter counts cover the learned model, including the temporal adapter where applicable. They exclude the separate frozen pretrained backbones. The temporal head trains on continuous measured task rates, alternating four revealed updates and four recursive predictions. Neither pretrained backbone is fine-tuned.'])
    controls=['# Native and zero-history panel controls','',
        'The frozen controls use the measured prefix for each task with no future action. Their outcome is the corresponding task rate at visit six. The adapted predictions use the observed seconds proxy. These regimes have different information and cannot isolate the value of the backbone.',
        '', '| Model | Patients | Rows scored | RMSE | 95% cluster interval | MAE | CRPS | Coverage 90 | Width 90 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def line(label,rows):
        v=score(rows)['1']
        a,b=forecast_intervals(rows,2)['1']['rmse']
        return f"| {label} | {v['patients']} | {v['n']} | {v['rmse']:.5g} | {a:.5g} to {b:.5g} | {v['mae']:.5g} | {v['crps']:.5g} | {v['coverage90']:.5g} | {v['width90']:.5g} |"
    for i in [17,18]:
        k='native-'+str(i)
        receipt(k);data=load(k,True)
        controls.append(line('Frozen '+NAMES[i-1],data['rows']))
        adapted=[r for r in expand(d,load('screen-'+str(i),True)['rows'],d.val,True) if r[1]==1]
        assert {tuple(r[:4]) for r in data['rows']}=={tuple(r[:4]) for r in adapted}
        controls.append(line('Adapted '+NAMES[i-1],adapted))
    a=np.asarray(load('native-17',True)['rows'])
    controls+=['',f"Frozen Chronos-2 produced {int((a[:,5]<0).sum())} negative predictions among {len(a)} eligible rows, with {int((np.abs(a[:,5])>100).sum())} absolute values above 100 and {int((a[:,6]>100).sum())} spreads above 100. We retained all rows without clipping. The extreme predictions make its RMSE unstable. The frozen control summarizes its quantiles by their mean and sample standard deviation. Gaussian coverage and CRPS are approximations. The Qwen control uses next-digit probabilities and training-only decile means."]
    controls+=['','## No previous observation of the target task','',
        'Use the first five complete visits to determine whether that task has a measured response. The carry-forward model falls back to the task mean estimated on training patients. The intervals resample patient clusters 2,000 times on each eligible mask. A patient can appear in multiple horizons.','',
        '| Candidate | Horizon | People | Rows | RMSE | 95% cluster interval | MAE | CRPS | Coverage 90 | Width 90 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    history={}
    for i in d.val:
        prefix=split_rows(d.rows[i])[0]
        history[i]=set(prefix[prefix[:,8]>=0,1])
    for i,name in enumerate(NAMES,1):
        k='screen-'+str(i)
        receipt(k)
        x=expand(d,load(k,True)['rows'],d.val,True)
        cold=[r for r in x if r[3] not in history[r[0]]]
        ci=forecast_intervals(cold,2)
        for h,v in score(cold).items():
            a,b=ci[h]['rmse']
            controls.append(f"| {name} | {h} | {v['patients']} | {v['n']} | {v['rmse']:.5g} | {a:.5g} to {b:.5g} | {v['mae']:.5g} | {v['crps']:.5g} | {v['coverage90']:.5g} | {v['width90']:.5g} |")
    for name,rows in [('TRAINING',training),('CURVES',curves),('CONTROLS',controls)]:
        (ROOT/'reports/v2'/(name+'.md')).write_text('\n'.join(rows)+'\n')
if __name__=='__main__':render()
