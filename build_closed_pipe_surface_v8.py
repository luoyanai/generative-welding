"""CPU-only V8 pipe contact-line/profile compiler; never edits thermal inputs.

python3 generative_welding/build_closed_pipe_surface_v8.py

Only recorded matching-time surface-cell scalars drive a tick. Final full-grid
peak data may be used by separate diagnostics but never build an earlier tick.
"""
from pathlib import Path
import argparse,hashlib,json,math,sys,time
import numpy as np
from scipy.spatial import Delaunay
from scipy.optimize import minimize

B=Path(__file__).resolve().parent
from closed_pipe_surface_v8 import sha
from phase_field_v7 import ThermalField
from showcase_welding_fx import _sample_path,_surface_basis
from showcase_fusion_surface_v7 import FusionSurfaceMixin
from liquid_pool_budget_v7 import LiquidMassBudget
from capillary_fusion_v7 import area_centroid
from weld_volume_geometry import nominal_seam


class CellSurfaceReconstruction:
    """Positive-weight, periodic linear reconstruction from actual cell centres.

    Nearest-probe half-grid ties duplicated/skipped voxels. The exact same
    recorded values are first returned to their true voxel-centre coordinates.
    Each mother face is triangulated independently; interpolation is local,
    bounded by its cell values, and gated by connected fusion depth. Skipped
    cells leave up-to1mm brackets: this is explicitly a subgrid estimate.
    """
    def __init__(self,field,meta,query_s,sign):
        params=field.params;dx=params['dx_m'];origin=np.asarray(params['volume_origin_m'])
        seam=nominal_seam(meta,ds=dx);p=seam['points'];n=seam['outward']
        side=np.cross(seam['tangent'],n);side/=np.linalg.norm(side,axis=1)[:,None]
        self.j=np.flatnonzero(field.y*sign>0);uu=abs(field.y[self.j])
        xyz=p[:,None,:]+(n[:,None,:]+sign*side[:,None,:])*uu[None,:,None]/np.sqrt(2)
        xyz-=(n[:,None,:]-sign*side[:,None,:])/np.sqrt(2)*(dx*.5)
        ijk=np.rint((xyz-origin)/dx).astype(int)
        cell=origin+ijk*dx
        geometry=meta['seam_definition'];radius=geometry['radius_m'];length=params['length_m']
        sc=((np.arctan2(cell[...,1],cell[...,0])-geometry['start_angle_rad'])%(2*np.pi))*radius
        uc=cell[...,2]-geometry['z_m'] if sign<0 else np.linalg.norm(cell[...,:2],axis=-1)-radius
        shape=tuple(params['volume_shape']);flat=np.ravel_multi_index(ijk.reshape(-1,3).T,shape)
        _,self.unique=np.unique(flat,return_index=True)
        coordinates=np.c_[sc.ravel()[self.unique],uc.ravel()[self.unique]]
        extended=np.r_[coordinates-[length,0],coordinates,coordinates+[length,0]]
        tri=Delaunay(extended*1000)
        self.yy=np.linspace(.0002,.007,273)
        query=np.stack(np.meshgrid(query_s,self.yy,indexing='ij'),axis=-1).reshape(-1,2)
        ids=tri.find_simplex(query*1000);self.valid=ids>=0;safe=np.maximum(ids,0)
        transform=tri.transform[safe]
        bary=np.einsum('nij,nj->ni',transform[:,:2,:],query*1000-transform[:,2,:])
        weights=np.c_[bary,1-bary.sum(axis=1)]
        # Qhull roundoff at a triangle edge can be ~1e-14 negative.
        weights=np.maximum(weights,0);weights/=weights.sum(axis=1)[:,None]
        self.weights=weights;self.vertices=tri.simplices[safe]%len(coordinates)
        self.query_shape=(len(query_s),len(self.yy))
        self.max_sample_displacement_m=float(np.linalg.norm(cell-xyz,axis=-1).max())

    def scalar(self,data):
        source=np.asarray(data)[:,self.j].ravel()[self.unique]
        result=np.sum(source[self.vertices]*self.weights,axis=1)
        result[~self.valid]=np.nan
        return result.reshape(self.query_shape)

    def front(self,peak,depth):
        temperature=self.scalar(peak);connected=self.scalar(depth)
        result=np.zeros(len(temperature))
        for i,(T,D) in enumerate(zip(temperature,connected)):
            hot=np.flatnonzero((T>=1720)&(D>15e-6))
            if not len(hot):continue
            k=hot[-1];value=self.yy[k]
            if k+1<len(self.yy) and np.isfinite(T[k+1]):
                fraction=1.
                if T[k+1]<1720:fraction=min(fraction,(T[k]-1720)/(T[k]-T[k+1]))
                if D[k+1]<=15e-6:fraction=min(fraction,(D[k]-15e-6)/max(D[k]-D[k+1],1e-20))
                value+=(self.yy[k+1]-self.yy[k])*np.clip(fraction,0,1)
            result[i]=value
        return result


def continuous_section(area,left,right,gravity,initial=None):
    """Continuous constrained version of the existing cubic/bubble family.

    Exact area fixes the crown analytically. Optimized toe positions remain
    inside the reconstructed thermal footprint. No quantized A/legs, stepped
    toe fractions, or discrete handle choices enter this branch.
    """
    A=max(float(area),0.)
    if A<1e-12:return np.zeros((25,2)),np.array([.1,.1,.38,.38]),0.
    ts=np.linspace(0,1,25);bubble=16*ts**2*(1-ts)**2
    limit=np.maximum([left,right],.0002)*1000;g=np.asarray(gravity,float)
    def make(v):
        l1,l2,h1,h2=v;aa=np.array([-1,1])/np.sqrt(2)*l1;bb=np.array([1,1])/np.sqrt(2)*l2
        t=ts[:,None]
        top=(1-t)**3*aa+3*(1-t)**2*t*aa*(1-h1)+3*(1-t)*t*t*bb*(1-h2)+t**3*bb
        a0,_=area_centroid(np.r_[top,[[0.,0.]]]);test=top.copy();test[:,1]+=bubble
        gain=area_centroid(np.r_[test,[[0.,0.]]])[0]-a0
        if gain<1e-12:return top,None,0.
        top[:,1]+=bubble*(A*1e6-a0)/gain
        actual,C=area_centroid(np.r_[top,[[0.,0.]]])
        length=np.linalg.norm(np.diff(top,axis=0),axis=1).sum()
        E=1.5*(length-l1-l2)*.001-7000*actual*1e-6*np.dot(g,C*.001)
        return top,float(E),actual
    def objective(v):
        _,E,_=make(v);return E*1000 if E is not None else 1e6
    def feasible(v):
        q,_,_=make(v);return q[:,1]-abs(q[:,0])+2e-5
    bounds=[(.1,limit[0]),(.1,limit[1]),(.02,.98),(.02,.98)]
    starts=[np.r_[limit,[.38,.38]],np.r_[limit,[.16,.16]]]
    if initial is not None:starts.append(np.clip(initial,[b[0] for b in bounds],[b[1] for b in bounds]))
    answers=[]
    for start in starts:
        fit=minimize(objective,start,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=feasible)],
                     options=dict(maxiter=80,ftol=1e-9))
        top,E,actual=make(fit.x)
        if E is not None and feasible(fit.x).min()>-1e-5:answers.append((E,top,fit.x,actual))
    if not answers:raise RuntimeError(('No feasible continuous pipe section',A,left,right))
    E,top,parameters,actual=min(answers,key=lambda value:value[0])
    return top*.001,parameters,abs(actual*1e-6-A)


def context(folder):
    meta=json.loads((folder/'part.json').read_text());field=ThermalField(folder/'thermal_3d_v7.npz')
    source=np.load(folder/'seam.npz');seam=source['points'];norm=source['outward']
    points,normals,s=_sample_path(seam,norm,.00045);length=float(s[-1])
    points,normals,s=points[:-1],normals[:-1],s[:-1]
    bases=np.asarray([_surface_basis(points[(i+1)%len(points)]-points[(i-1)%len(points)],normal) for i,normal in enumerate(normals)])
    curvature=(np.roll(bases[:,0],-1,axis=0)-np.roll(bases[:,0],1,axis=0))/(2*length/len(points))
    class Front:
        pass
    fx=Front();fx.s=s;fx.field=field;fx._mother_gap=0.;fx.card=meta['process_card']
    return meta,field,points,bases,curvature,s,length,fx


def build(folder,output,max_time=None):
    started=time.monotonic();meta,field,points,bases,curvature,s,length,fx=context(folder)
    if not field.params['periodic'] or meta['seam_definition']['kind']!='circle':raise ValueError('V8 is restricted to the closed pipe hero')
    reconstruction=[CellSurfaceReconstruction(field,meta,s,sign) for sign in (-1,1)]
    g=np.array([0.,0.,-9.81]);normal_g=bases[:,2]@g
    budget=LiquidMassBudget(len(s),length/len(s),True)
    times=field.times if max_time is None else field.times[field.times<=max_time]
    shape=(len(times),len(s));profiles=np.zeros(shape+(28,2));accounts=np.zeros(shape+(2,))
    areas=np.zeros(shape);new_widths=np.zeros(shape+(2,));raw_widths=np.zeros_like(new_widths)
    max_area_error=0.;recomputed=frozen=0;last_parameters=[None]*len(s)
    for k,t in enumerate(times):
        A=np.maximum(0,field.area(t,s));left,right,depth,_=FusionSurfaceMixin._fusion_front(fx,t)
        liquid=np.maximum(np.clip((field.sample(t,s,0)-1720)/60,0,1),field.wire_liquid_fraction(t,s))
        before=np.maximum(0,field.area(max(0,t-.05),s))
        active=((liquid>.04)|((A-before)>2e-10))&(A>1e-9)
        # Keep this expression/order identical to the V7 mass-budget call.
        allocation=budget.update(t,A,np.zeros_like(A),active,np.maximum((left+right)*.5,.0002),normal_g)
        areas[k]=allocation;raw_widths[k]=np.stack([left,right],axis=-1)
        widths=np.stack([r.front(field.peak[k],field.max_fusion[k]) for r in reconstruction],axis=-1)
        new_widths[k]=widths
        for i,area in enumerate(allocation):
            if k and abs(area-areas[k-1,i])<1e-12 and liquid[i]<.015:
                profiles[k,i]=profiles[k-1,i];accounts[k,i]=accounts[k-1,i];frozen+=1;continue
            if area<1e-12:
                profiles[k,i]=0.;accounts[k,i]=0.;continue
            gravity=(float(g@bases[i,1]),float(g@bases[i,2]))
            q,parameters,error=continuous_section(area,*widths[i],gravity,last_parameters[i])
            if np.linalg.norm(curvature[i])>1e-5 and area>1e-11:
                for _ in range(2):
                    _,C=area_centroid(np.r_[q,[[0.,0.]]]);offset=bases[i,1]*C[0]+bases[i,2]*C[1]
                    jac=max(.7,1-curvature[i]@offset)
                    q,parameters,error=continuous_section(area/jac,*widths[i],gravity,parameters)
            last_parameters[i]=parameters;max_area_error=max(max_area_error,error)
            d=max(.000035,min(float(depth[i]),.0015));root=np.array([[d*.25,-d],[0.,-d],[-d*.25,-d]])
            profiles[k,i]=np.r_[q,root];accounts[k,i]=[area_centroid(np.r_[q,[[0.,0.]]])[0],0.]
            recomputed+=1
        if k%20==0 or k==len(times)-1:print('PIPE_V8_BUILD',k,len(times),'t',round(float(t),3),'sections',recomputed,'wall_s',round(time.monotonic()-started,2),flush=True)
    params=dict(version=8,part_id=meta['id'],length_m=length,thermal_cache_sha256=sha(folder/'thermal_3d_v7.npz'),
        helper_sha256=sha(B/'closed_pipe_surface_v8.py'),builder_sha256=sha(__file__),
        baseline_surface_sha256=sha(B/'showcase_fusion_surface_v7.py'),budget_sha256=sha(B/'liquid_pool_budget_v7.py'),
        seam_sha256=sha(folder/'seam.npz'),part_json_sha256=sha(folder/'part.json'),
        reconstruction='causal cell-centre mother-surface linear interpolation + connected-depth-gated Ts contour; no future field use',
        unchanged='thermal cache, prescribed heat/mass, V7 original-width liquid area budget, solidification/freeze decisions',
        interface_uncertainty='up-to1mm sampled centre brackets after ties skipped cells; subgrid estimate, not full CFD or exact surface T',
        grid_pitch_m=field.params['dx_m'],sample_to_cell_centre_max_m=[r.max_sample_displacement_m for r in reconstruction],
        maximum_section_area_fit_error_m2=max_area_error,recomputed_sections=recomputed,frozen_section_copies=frozen,
        elapsed_s=time.monotonic()-started)
    np.savez_compressed(output,time_s=times,s=s,area=areas,profiles=profiles,accounts=accounts,
                        wet_width=new_widths,original_wet_width=raw_widths,params=json.dumps(params))
    report=output.with_suffix('.json');report.write_text(json.dumps(params,indent=2))
    print('PIPE_V8_READY',str(output),round(time.monotonic()-started,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',default='pipe_small_v5');parser.add_argument('--output',type=Path);parser.add_argument('--max-time',type=float)
    args=parser.parse_args();folder=B/'parts_v5'/args.part
    build(folder,args.output or folder/'surface_interface_v8.npz',args.max_time)
