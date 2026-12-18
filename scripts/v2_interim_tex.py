"""Build a fixed interim appendix from two public, replay-backed reports."""
from pathlib import Path
import subprocess,re,math
revision='8db3e62939fe20aff0e5000512030c772d679ee1'
def rows(name):
    data=subprocess.check_output(['git','show',revision+':reports/v2/'+name+'.md'],text=True)
    return [[v.strip() for v in line.split('|')[1:-1]] for line in data.splitlines() if line.startswith('| ')]
dev=rows('DEVELOPMENT')
out=[r"""\documentclass[10pt]{article}
\usepackage[margin=0.7in]{geometry}
\begin{document}
\section*{FitMi V2.1 --- interim development evidence}
Snapshot 18 December 2026, 21:11 UTC. Source revision \texttt{8db3e62}.
No held-out outcomes are included. Simulated gains cannot establish clinical efficacy.
The development panel informed selection. Family labels denote project implementations.
Architectural validation and posterior limitations are detailed in SCREENING.md and POSTERIOR.md.
\subsection*{Conditional prediction}
Patient-balanced RMSE using observed duration as a proxy. Lower is better.
Columns include 40, 41, 37 and 32 eligible panel patients respectively.
The day columns refer to first complete visits in the locked calendar windows.
\begin{center}
\begin{tabular}{lrrrr}
Model & Visit $+1$ & Visit $+5$ & Days 14--21 & Days 30--37\\ \hline"""]
def line(items):
    assert all(re.fullmatch(r'[-a-zA-Z0-9., \[\]+]+',x) for x in items)
    out.append(' & '.join(items)+r'\\')
scores={}
for a in rows('SCREENING'):
    if len(a)==11 and a[1] in ('1','5','14','30'):
        group=scores.setdefault(a[0],{})
        assert a[1] not in group and math.isfinite(float(a[4]))
        group[a[1]]=a[4]
assert len(scores)==21
for name,d in scores.items():line([name]+[d[h] for h in ('1','5','14','30')])
end=r'\end{tabular}\end{center}'
out.append(end)
names=['P4C','P4D','P40','Qwen3-8B','Chronos-2','Boosting','GRU','Transformer','Mamba-2','ODE-RNN']
for history in ['validation warm','validation cold','training support']:
    out.append(r'\clearpage\section*{Paired continuations --- '+history+r'''}
Development only. Each row is one fold and training seed. Effects are updated minus frozen and updated minus shuffled simulated day-182 gain. The 95\% intervals use 2,000 patient-cluster bootstrap samples. Each person contributes three probes. Switches count probes with a change in delivered minutes at any subsequent week between the high and low branches. Missing fits have no replayed estimate in this snapshot.
\begin{center}\scriptsize\begin{tabular}{rrlrrll}
Fold & Seed & Model & People & Switches & Versus frozen & Versus shuffled\\ \hline''')
    subset=[a for a in dev if len(a)==8 and a[1]==history]
    assert subset
    for a in subset:
        f,s,t,_=a[0].split('-')
        line([f[1:],s[1:],names[int(t[1:])],a[2],a[4],a[6],a[7]])
    out.append(end)
for fold in ['1','0']:
    out.append(r'\clearpage\section*{Validation policies --- fold '+fold+r'''}
Original fits and validation-only prior and credit diagnostics. D and S denote deterministic and sampled gain. R is the matched random baseline. Modal is the fraction of deterministic weeks using the most frequent template. Checkpoint selection used validation performance. Compare within action space only.
\begin{center}\scriptsize\begin{tabular}{lrrrrrr}
Cell & Decisions & Selected batch & D & S & R & Modal\\ \hline''')
    subset=[a for a in dev if len(a)==11 and a[0].startswith('f'+fold+'-') and a[1].isdigit()]
    assert 0<len(subset)<=60
    for a in subset:line([a[i] for i in (0,2,4,5,6,7,9)])
    out.append(end)
out.append(r'\end{document}')
Path('reports/v2/INTERIM.tex').write_text('\n'.join(out)+'\n')
