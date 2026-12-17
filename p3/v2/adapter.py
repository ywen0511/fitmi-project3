"""The current response can change subsequent predictions only after assimilation."""
import torch
from torch import nn
from .runtime import load

class Adapter(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.represent=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,w),nn.Tanh())
        self.interact=nn.Linear(2*w,w)
        self.cell=nn.GRUCell(w,w)
    def forward(self,x,h,vector,mask):
        if vector is None:
            if mask.any():raise ValueError('missing history representation')
            token=x
        else:
            update=self.represent(vector)
            gate=torch.sigmoid(self.interact(torch.cat([x,update],1)))
            token=x+(gate*update)*mask[:,None]
        return self.cell(token,h)

class Bank:
    def __init__(self,d,m,restored=False):
        group=load('native-'+str(m),restored)[d.role]
        assert group['split']==d.signature
        self.index={k:i for i,k in enumerate(group['keys'])}
        self.x=torch.cat(group['vectors']).float()
        self.x[0].zero_()
    def training(self,keys,data):
        out=torch.zeros(data.shape[:2],dtype=torch.long)
        for j,(person,task,start) in enumerate(keys):
            for t in range(int(data[j,:,7].sum())):
                if t%8<4:out[j,t]=self.index[(person,task,start+t+1)]
        return out
    def validation(self,people,a):
        out=torch.zeros(a.shape[:2],dtype=torch.long)
        for j,i in enumerate(people):
            count=[0]*20
            for k,row in enumerate(a[j]):
                if row[9]==0:break
                if row[4]<0:continue
                task=int(row[0])
                count[task]+=1
                out[j,k]=self.index[(int(i),task,count[task])]
        return out
