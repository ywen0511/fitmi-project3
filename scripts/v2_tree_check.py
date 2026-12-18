"""Check the exact tree reduction for all currently verified first-seed boosting fits."""
import numpy as np
from p3.v2.tree_inference import evaluate
from p3.v2.runtime import load
from p3.v2.selection import receipt
from p3.v2.statistical import predict
from time import perf_counter
for f in [1,0]:
    k=f'f{f}-s1701-t5-fit'
    receipt(k)
    m=load(k,True)['model']
    for n in (640,3200,5120):
        x=np.random.default_rng(n).normal(size=(n,36))
        a=predict(m,x)
        b=evaluate(x,m)
        assert np.array_equal(a,b)
        for fn in (lambda:predict(m,x),lambda:evaluate(x,m)):
            t=perf_counter()
            for i in range(60):fn()
            print(f,n,round(1000*(perf_counter()-t)/60,3),flush=True)
