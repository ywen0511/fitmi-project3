"""Compile aggregate tables from the restored stage manifests."""
from p3.study import *
from p3.analysis import analyze,stages,MODELS
from scipy.stats import spearmanr
import shutil
job=json.loads(Path(sys.argv[1]).read_text())
rec=Recovery(job);out=Path(os.environ['P3_EXPORT'])
stats,ranks=analyze(Path('runs'),out)
rec.save(dict(stages=len(stages())),lambda f:(f/'state.json').write_text(json.dumps(dict(stats=stats,ranks=ranks))))
for file in ['plans/selection.json','plans/freeze.json','plans/analysis.json','plans/evaluation.json','plans/capabilities.json','config/experiment.json']:
 shutil.copyfile(file,out/Path(file).name)
for file in ('runtime','bases'):
 shutil.copyfile('reports/'+file+'.lock',out/(file+'.txt'))
f=pd.read_csv(out/'forecasts.csv');s=pd.read_csv(out/'scheduling.csv');l=pd.read_csv(out/'learnability.csv')
t=s[s.comparison=='twin'];p=s[s.comparison=='policy']
def diff(method):
 a=s[s.method==method].iloc[0]
 return f"{a.difference:+.3f} [{a.paired_lower:+.3f}, {a.paired_upper:+.3f}]"
def rate(model,h):
 return f"{f[(f.model==model)&(f.horizon==h)].iloc[0].rmse:.3f}"
top=f[f.horizon==1].sort_values('rmse').iloc[0]
report=f"""# Does better forecasting lead to better scheduling?

Better forecasts did not consistently lead to higher simulated gains. At one visit P4D had lower patient-balanced RMSE than P4C ({rate('P4D',1)} versus {rate('P4C',1)} repetitions/s), yet its matched CEM difference was {diff('P4D')} ArmCAM points. That interval includes zero. At 30 days P40 outpredicted P4C ({rate('P40',30)} versus {rate('P4C',30)}) but its CEM difference was {diff('P40')}. The best one-visit forecast overall was {top.model} ({top.rmse:.3f}). Chronos-2 and Qwen3-8B have forecast-only interfaces, so their scheduling, response and regret cells are unsupported.

## Comparing schedulers

P4C-CEM averaged {p.iloc[0].gain:.3f} points. With P4C fixed, greedy changed the mean by {diff('greedy')}, equal allocation by {diff('equal')}, masked PPO by {diff('masked-PPO')} and recurrent PPO by {diff('recurrent-PPO')}. Freezing updates changed CEM by {diff('frozen')}. Differences are paired against P4C-CEM with 95% intervals from 1,000 patient bootstraps (1701). S1 and S2 reweight the same trajectories. The 30 case IDs, initial states, intervention clock and innovations were paired across methods. All 360 trajectories met minute and washout constraints. A full week here used six days of 30 minutes. Greedy and PPO selected whole weekly patterns, while CEM sampled multinomial allocations and used an equal continuation. This compares those implementations within their respective search spaces.

## How to interpret the results

The panel selected P4C. The environment and P4C twin share a training fit, so agreement in noise-free forks is expected. The test is conditional on that simulated world. The absolute time term assumes a hypothetical 52-week baseline. No clinical or causal conclusion follows. One fold, one seed and 30 A cases limit precision. Intervals omit refitting uncertainty. Forecast eligibility varies with horizon. Intervening durations come from observed histories and serve as proxies for planned actions. Missing measurements are excluded from scoring. The 26-person assessment cohort remains separate.

We used fixed-scale hierarchical MAP and a population-centered prior for unseen person effects. The prefix updates the latent level. Neural models encode per-task prefixes with a shared parametric action decoder. PatchTST uses masked event patches with gap and timing features. The residual model modifies log parameters. Qwen chooses a single training-decile digit. Chronos-2 uses sparse visit and daily grids. Distribution scores use Gaussian approximations, including for binned or quantile outputs. The eight-plan test measures regret within that set only. Forecast quality, controlled responses, adaptation and variation are separate outcomes. The fixed simulator favors methods sharing its assumptions.

## Reproduction

The index identifies source revisions for all 33 upstream stages. Restore each encrypted results release to runs/STAGE/restored on the coordinator, then call p3.analysis.analyze with the runs directory and an empty output directory. The script verifies outcomes, checkpoints, masks and paired feasibility and rebuilds the CSV tables. The first Chronos attempt failed before scoring due to a missing channel axis. Its replacement is fit-7-v2. No other folds or seeds were evaluated.
"""
(out/'report.md').write_text(report)
(out/'dictionary.md').write_text("""# Table guide

Forecast horizons 1 and 5 count visits. Horizons 14 and 30 count days, allowing up to seven days for observation. Rates and errors use repetitions per second. n counts patients and rows counts task observations. Forecast files contain project person, task, day, expected and observed rates and uncertainty. Actual dose and gap are descriptive strata only. The separate assessment cohort is never linked.

Scheduling rows report mean change from day 0 through day 182 in the unclipped expected index. Task excludes the time offset. Lower and upper give patient bootstrap bounds. Paired columns compare with P4C-CEM. Regret is the mean shortfall from the best realized policy per person in that comparison. Caps count normalized training dose limit events. Unused counts training minutes. Each evaluation JSON line contains a 182 by 10 daily minute array and 14 noisy assessments in v3 order. Noise contains seed and person. S1 and S2 denote the two bridge variants. The repeated reference row uses one shared evaluation.

Explainability compares task changes under 0, 1, 3 and 6 minutes at one day and 1, 7, 14 and 30 days of rest after 3 minutes. Intervenability compares eight equal-minute schedules. Rank is mean patient Spearman agreement. Regret and gain difference errors are in index points. Learnability uses next available visit targets on count and week axes. Frozen retains action-driven transitions without measurement correction. A count prefix may end within a visit. Cost is seconds for prefix processing. Diversability reports analytic Gaussian coverage, widths and CRPS. Draws files give 128-sample coverage and SD by latent and measurement noise. Rank agreement compares seven action-enabled models with CEM gains. Positive values favor concordance. Costs include dispatch time per stage cell. All calculations ran on CPU.
""")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,data,title in zip(axes,[t,p],['Vary the twin with CEM','Vary the scheduler with P4C']):
 a=data.iloc[1:].sort_values('difference')
 for k,row in enumerate(a.itertuples()):
  ax.plot([row.paired_lower,row.paired_upper],[k,k],lw=2,color='#196f73')
  ax.scatter(row.difference,k,color='#14385e',zorder=3,s=36)
 ax.set_yticks(range(len(a)),a.method);ax.axvline(0,color='#8c9098',ls='--')
 ax.set_title(title,loc='left',weight='bold');ax.set_xlabel('Paired change vs P4C-CEM (index points)')
 ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.2)
fig.suptitle('Simulated retained gain across 30 cases with 95% bootstrap intervals',weight='bold')
fig.savefig(out/'differences.png',dpi=180)
finish(out,rec,dict(stages=len(stages()),n=30,trajectories=360,rank_agreement=ranks), 'analysis')
