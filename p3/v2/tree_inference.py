"""Distribute independent rows. Preserve the original summation order per tree."""
from numba import njit,prange,get_num_threads,set_num_threads
import numpy as np

@njit(parallel=True,cache=True)
def blocked(x,tree,offset):
    y=np.empty(len(x),np.float64)
    for part in prange((len(x)+127)//128):
        start=part*128
        stop=min(start+128,len(x))
        for i in range(start,stop):
            y[i]=offset
        for t in tree:
            for i in range(start,stop):
                k=0
                while t[k,0]>=0:
                    k=int(t[k,0]) if np.float32(x[i,int(t[k,2])])<=t[k,3] else int(t[k,1])
                y[i]+=t[k,4]
    return y

def evaluate(x,model):
    set_num_threads(min(12,get_num_threads()))
    return blocked(x,model['trees'].numpy(),model['offset'])
