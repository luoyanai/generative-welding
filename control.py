"""Measured joint-state observations and a learned incremental residual controller."""
import numpy as np,torch
from torch import nn
from torch.distributions import Normal
OBS_DIM=30;ACTION_DIM=6;CORRECTION_STEP=.002;CORRECTION_LIMIT=.035
class Policy(nn.Module):
 def __init__(self):
  super().__init__();self.actor=nn.Sequential(nn.Linear(OBS_DIM,96),nn.ELU(),nn.Linear(96,96),nn.ELU(),nn.Linear(96,6));self.critic=nn.Sequential(nn.Linear(OBS_DIM,96),nn.ELU(),nn.Linear(96,96),nn.ELU(),nn.Linear(96,1));self.log_std=nn.Parameter(torch.full((6,),-2.2));nn.init.zeros_(self.actor[-1].bias);nn.init.uniform_(self.actor[-1].weight,-.001,.001)
 def deterministic(self,x):return self.actor(x).tanh()
 def sample(self,x):
  dist=Normal(self.actor(x),self.log_std.exp());raw=dist.sample();a=raw.tanh();return a,(dist.log_prob(raw)-torch.log(1-a*a+1e-6)).sum(-1),self.critic(x).squeeze(-1)
 def evaluate(self,x,a):
  a=a.clamp(-.999999,.999999);raw=torch.atanh(a);dist=Normal(self.actor(x),self.log_std.exp());return (dist.log_prob(raw)-torch.log(1-a*a+1e-6)).sum(-1),self.critic(x).squeeze(-1)
def observation(q,velocity,qref,vref,correction):return np.c_[np.clip((qref-q)/.02,-4,4),np.clip((vref-velocity)/.2,-4,4),correction/CORRECTION_LIMIT,np.sin(qref),np.cos(qref)].astype(np.float32)
def expert(obs):return (1.2*obs[:,:6]+.12*obs[:,6:12]).clamp(-1,1)
def fk_batch(q,origins,axes,tool):
 n=len(q);T=np.broadcast_to(np.eye(4),(n,4,4)).copy()
 for i in range(6):
  ax=axes[i];K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);c=np.cos(q[:,i])[:,None,None];s=np.sin(q[:,i])[:,None,None];R=np.eye(3)+s*K+(1-c)*(K@K);M=np.broadcast_to(np.eye(4),(n,4,4)).copy();M[:,:3,:3]=R;T=T@origins[i]@M
 return T@tool
