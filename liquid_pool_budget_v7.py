"""Conservative quasi-static redistribution inside a connected molten pool.

A linearized capillary/gravity energy couples longitudinal sections. Original
root-void filling and frozen metal are locked; liquid reinforcement can flow.
No independent strands, no new mass, no momentum/MHD claim.
"""
import numpy as np


def _solve_tridiagonal(diagonal,off,rhs):
    d=diagonal.copy();b=np.asarray(rhs,float).copy();o=off
    for i in range(1,len(d)):
        factor=o[i-1]/d[i-1];d[i]-=factor*o[i-1];b[i]-=factor*b[i-1]
    result=b.copy();result[-1]/=d[-1]
    for i in range(len(d)-2,-1,-1):result[i]=(b[i]-o[i]*result[i+1])/d[i]
    return result


def _energy_minimum(width,volume,ds,gravity_normal,left_boundary=0.,right_boundary=0.,quadrature_weights=None):
    w=np.maximum(np.asarray(width,float),.00015);sigma=1.5;rho=7000.
    # Quartic C1 cap integrals give K=(15/14)sigma/w^3-(5/14)rho*g/w.
    K=np.maximum(.20*sigma/w**3,(15/14)*sigma/w**3-(5/14)*rho*gravity_normal/w)
    weights=np.ones(len(w)) if quadrature_weights is None else np.asarray(quadrature_weights,float)
    M=.7*sigma/w;face=.5*(M[:-1]+M[1:])/ds**2
    diagonal=K*weights;diagonal[:-1]+=face;diagonal[1:]+=face;off=-face
    rhs=np.zeros(len(w))
    diagonal[0]+=M[0]/ds**2;rhs[0]+=M[0]/ds**2*left_boundary
    diagonal[-1]+=M[-1]/ds**2;rhs[-1]+=M[-1]/ds**2*right_boundary
    fixed=np.zeros(len(w),bool)
    for _ in range(len(w)+1):
        b=np.zeros(len(w));c=b.copy();ids=np.flatnonzero(~fixed)
        if not len(ids):return np.full(len(w),volume/(ds*weights.sum()))
        groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        for group in groups:
            a,z=group[0],group[-1]+1
            b[a:z]=_solve_tridiagonal(diagonal[a:z],off[a:z-1],rhs[a:z])
            c[a:z]=_solve_tridiagonal(diagonal[a:z],off[a:z-1],weights[a:z])
        lagrange=(volume/ds-np.sum(weights*b))/max(np.sum(weights*c),1e-30);area=b+lagrange*c
        negative=(area<0)&~fixed
        if not np.any(negative):return np.maximum(area,0)
        fixed|=negative
    return np.maximum(area,0)*volume/max(np.sum(weights*np.maximum(area,0))*ds,1e-30)


class LiquidMassBudget:
    def __init__(self,count,ds,closed=False,quadrature_weights=None):
        self.count=count;self.ds=float(ds);self.closed=closed;self.time=None
        self.weights=np.ones(count) if quadrature_weights is None else np.asarray(quadrature_weights,float).copy()
        if quadrature_weights is None and not closed:self.weights[[0,-1]]=.5
        self.committed=np.zeros(count);self.allocated=np.zeros(count);self.previous_born=np.zeros(count);self.previous_active=np.zeros(count,bool)
    def update(self,time,born_surface,root_fill,active,width,gravity_normal):
        born=np.maximum(np.asarray(born_surface,float),0);active=np.asarray(active,bool).copy();width=np.asarray(width,float)
        if self.time is None or time<self.time-1e-8:
            self.committed=np.where(active,0,born);self.allocated=born.copy();self.previous_active=active.copy();self.previous_born=born.copy()
        # Frozen material keeps its last capillary allocation. A reheated
        # section re-enters the pool, which is relevant at ring closure.
        freezing=self.previous_active&~active
        self.committed[freezing]=self.allocated[freezing]
        self.committed[active]=0
        target=float(np.sum(self.weights*born)*self.ds);solid=float(np.sum(self.weights*self.committed)*self.ds)
        if solid>target+1e-15:
            # Only numerical/cache initialization can overcommit; adjust the
            # just-freezing cells first, never invent negative liquid mass.
            candidates=np.flatnonzero(freezing)
            if not len(candidates):candidates=np.flatnonzero(self.committed>0)
            if len(candidates):self.committed[candidates]*=max(0,1-(solid-target)/(np.sum(self.weights[candidates]*self.committed[candidates])*self.ds))
            solid=float(np.sum(self.weights*self.committed)*self.ds)
        liquid=max(0,target-solid);out=self.committed.copy();ids=np.flatnonzero(active)
        if len(ids):
            if self.closed and np.any(~active):
                gaps=(np.roll(ids,-1)-ids)%len(active);ids=np.r_[ids[np.argmax(gaps)+1:],ids[:np.argmax(gaps)+1]]
            # A single job has one connected pool; splitting also supports a
            # temporary phase-field break without drawing a bridging strand.
            split=np.flatnonzero((np.diff(ids)%self.count)>1)+1;groups=np.split(ids,split)
            weights=np.array([max(1e-20,float(np.sum(self.weights[g]*born[g])*self.ds)) for g in groups]);weights/=weights.sum()
            for group,fraction in zip(groups,weights):
                if not len(group):continue
                first,last=int(group[0]),int(group[-1]);before=(first-1)%self.count;after=(last+1)%self.count
                left=self.committed[before] if first>0 or self.closed else 0
                right=self.committed[after] if last+1<self.count or self.closed else 0
                value=_energy_minimum(width[group],liquid*fraction,self.ds,np.asarray(gravity_normal)[group],left,right,self.weights[group])
                out[group]=value
        elif liquid>1e-15:
            # At the final solidification event lock the remaining volume
            # into the last liquid cells, so no metal vanishes at shutdown.
            candidates=np.flatnonzero(self.previous_active)
            if not len(candidates):candidates=np.flatnonzero(born>0)
            if len(candidates):out[candidates]+=liquid/(self.ds*self.weights[candidates].sum());self.committed=out.copy()
        self.time=float(time);self.allocated=out.copy();self.previous_active=active;self.previous_born=born.copy()
        residual=abs(np.sum(self.weights*out)*self.ds-target)
        if residual>max(1e-14,target*1e-8):raise RuntimeError(('Liquid mass imbalance',residual,target))
        return out
