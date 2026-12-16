"""Model-comparison baselines (cv/): P4C with fewer kappa practice terms. Everything else (likelihood, priors, Mundlak kappa terms,
user/task layers, centered personal slopes with half-normal .2 SD prior) is P4C.
  P4D : kappa dose only   - population kappa dose slope + personal dose slope; no kappa time slope (population or personal)
  P40 : no kappa slopes   - kappa constant over practice/time within a user-task (user/task levels and Mundlak terms kept)
P4G is the generic class (POP population kappa slopes, SLOPES personal slope mode of common.P2); P4G with P4C's settings equals
P4C exactly (cv/checks/baseline_selfcheck.json).
"""
import numpy as np
from r5_model import P4C

class P4G(P4C):
    POP=[(2,1),(2,2)];SLOPES='both'
    pop=property(lambda self:self.POP,lambda self,v:None)
    def __init__(self,eps,slopes=None,mundlak=(2,)):
        from common import P2
        P2.__init__(self,eps,self.SLOPES,mundlak)
        self.slopes_l=[l for l in self.layers if l['key']=='slope']
        for l in self.slopes_l:l['centered']=True

class P4D(P4G):
    POP=[(2,1)];SLOPES='dose'

class P40(P4G):
    POP=[];SLOPES='none'
