"""CUDA finite-volume parent-metal melting and solidification calculation.

Actual CAD components occupy a Cartesian volume. Cell total enthalpy includes
sensible heat, latent heat and retained wire mass. Face heat fluxes are paired
and conservative. Wire deposition creates fractional material in connected
void cells, including the real root gap; it is not all added above the plates.

The electrical waveform is prescribed, not an arc-plasma solution. Deposition
uses a prescribed local mass-source kernel. Surface relaxation is a separate
quasi-static capillary model; this module does not solve Navier–Stokes, MHD,
Marangoni flow, evaporation or metallurgy. Generic low-carbon-steel parameters
are explicit modelling assumptions, not an identified material/WPS.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import taichi as ti

from thermal_process_v5 import MAGProcess

B=Path(__file__).resolve().parent
T0=293.15
TS=1720.
TL=1780.
LATENT=270000.
RHO=7850.
CP0=470.
CP_SLOPE=.15
SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def enthalpy(T):
    d=np.maximum(np.asarray(T)-T0,0.)
    return CP0*d+.5*CP_SLOPE*d*d+LATENT*np.clip((np.asarray(T)-TS)/(TL-TS),0,1)


@ti.data_oriented
class MeltVolume:
    def __init__(self,volume):
        self.shape=volume['labels'].shape
        self.dx=float(volume['dx']);self.dv=self.dx**3
        self.origin=np.asarray(volume['origin'],np.float32)
        self.heat_sigma=np.asarray(volume.get('heat_source_sigma_m',[.003,.0024,.0018]),np.float32)
        self.heat_depth_center=float(volume.get('heat_source_depth_center_m',-.00065))
        self.label=ti.field(ti.i32,shape=self.shape)
        self.base_fraction=ti.field(ti.f32,shape=self.shape)
        self.bonds=ti.field(ti.i32,shape=self.shape)
        self.deposition_allowed=ti.field(ti.i32,shape=self.shape)
        self.face_x=ti.field(ti.f32,shape=(self.shape[0]+1,self.shape[1],self.shape[2]))
        self.face_y=ti.field(ti.f32,shape=(self.shape[0],self.shape[1]+1,self.shape[2]))
        self.face_z=ti.field(ti.f32,shape=(self.shape[0],self.shape[1],self.shape[2]+1))
        self.ghosts=[ti.field(ti.f32,shape=tuple(self.shape[j] for j in range(3) if j!=axis)) for axis in range(3) for sign in range(2)]
        self.mass=ti.field(ti.f64,shape=self.shape)
        self.energy=ti.field(ti.f64,shape=self.shape)
        self.buffer=ti.field(ti.f64,shape=self.shape)
        self.temperature=ti.field(ti.f32,shape=self.shape)
        self.peak=ti.field(ti.f32,shape=self.shape)
        self.fused=ti.field(ti.i32,shape=self.shape)
        self.weight_heat=ti.field(ti.f64,shape=self.shape)
        self.weight_mass=ti.field(ti.f64,shape=self.shape)
        self.sums=ti.field(ti.f64,shape=10)
        self.face_heat=ti.Vector.field(3,ti.f64,shape=self.shape)
        labels=volume.get('owner_labels',volume['labels'])
        fraction=volume.get('base_fraction',(labels>0).astype(np.float32))
        self.label.from_numpy(labels.astype(np.int32));self.base_fraction.from_numpy(np.asarray(fraction,np.float32))
        faces=volume.get('base_face_fraction')
        if faces is None:
            faces={}
            for axis,key in enumerate('xyz'):
                padded=np.pad(fraction,[(1,1) if j==axis else (0,0) for j in range(3)])
                faces[key]=np.minimum(np.take(padded,np.arange(self.shape[axis]+1),axis=axis),np.take(padded,np.arange(1,self.shape[axis]+2),axis=axis))
        self.face_x.from_numpy(faces['x']);self.face_y.from_numpy(faces['y']);self.face_z.from_numpy(faces['z'])
        for i,key in enumerate(('x-','x+','y-','y+','z-','z+')):
            self.ghosts[i].from_numpy(volume.get('ghost_base_fraction',{}).get(key,np.zeros(self.ghosts[i].shape,np.float32)))
        self.initialize()

    @ti.func
    def alpha(self,I):
        a=self.base_fraction[I]+self.mass[I]/(RHO*self.dv)
        return ti.min(a,1.)

    @ti.func
    def filler_closes(self,I,J):
        fi=self.mass[I]/(RHO*self.dv);fj=self.mass[J]/(RHO*self.dv)
        vi=1-self.base_fraction[I];vj=1-self.base_fraction[J]
        return (vi<=1e-8 or fi>=.95*vi) and (vj<=1e-8 or fj>=.95*vj) and (fi>1e-8 or fj>1e-8)

    @ti.func
    def cell_mass(self,I):
        m=self.mass[I]+self.base_fraction[I]*RHO*self.dv
        return m

    @ti.func
    def inverse_h(self,h):
        hs=CP0*(TS-T0)+.5*CP_SLOPE*(TS-T0)**2
        hl=CP0*(TL-T0)+.5*CP_SLOPE*(TL-T0)**2+LATENT
        a=CP0;b=ti.max(h,0.)
        if h>hl:b=h-LATENT
        elif h>=hs:
            a=CP0+LATENT/(TL-TS)
            b=h+LATENT*(TS-T0)/(TL-TS)
        return T0+(-a+ti.sqrt(a*a+2*CP_SLOPE*b))/CP_SLOPE

    @ti.func
    def conductivity(self,T):
        return ti.max(27.,54.-.018*(T-T0))

    @ti.func
    def in_grid(self,I):
        ok=True
        for k in ti.static(range(3)):
            if I[k]<0 or I[k]>=self.shape[k]:ok=False
        return ok

    @ti.func
    def aperture(self,I,axis,sign):
        shift=0
        if sign>0:shift=1
        result=0.
        if axis==0:result=self.face_x[I[0]+shift,I[1],I[2]]
        elif axis==1:result=self.face_y[I[0],I[1]+shift,I[2]]
        else:result=self.face_z[I[0],I[1],I[2]+shift]
        return result

    @ti.func
    def ghost(self,I,axis,sign):
        result=0.
        if axis==0:
            if sign<0:result=self.ghosts[0][I[1],I[2]]
            else:result=self.ghosts[1][I[1],I[2]]
        elif axis==1:
            if sign<0:result=self.ghosts[2][I[0],I[2]]
            else:result=self.ghosts[3][I[0],I[2]]
        else:
            if sign<0:result=self.ghosts[4][I[0],I[1]]
            else:result=self.ghosts[5][I[0],I[1]]
        return result

    @ti.kernel
    def initialize(self):
        for I in ti.grouped(self.label):
            self.mass[I]=0.;self.energy[I]=0.;self.buffer[I]=0.
            self.temperature[I]=T0;self.peak[I]=T0;self.fused[I]=0
            self.bonds[I]=0;self.deposition_allowed[I]=1

    @ti.func
    def weights(self,I,p,tangent,normal):
        position=ti.Vector([self.origin[0],self.origin[1],self.origin[2]])+ti.cast(I,ti.f32)*self.dx
        d=position-p;along=d.dot(tangent);depth=d.dot(normal)
        side=d.dot(tangent.cross(normal))
        wh=ti.cast(0.,ti.f64);wm=ti.cast(0.,ti.f64)
        if ti.abs(along)<.009 and ti.abs(side)<.007 and ti.abs(depth)<.006:
            a=self.alpha(I)
            wh=a*ti.exp(-.5*((along/self.heat_sigma[0])**2+(side/self.heat_sigma[1])**2+((depth-self.heat_depth_center)/self.heat_sigma[2])**2))
            if a<.999999 and self.deposition_allowed[I]>0:
                attached=self.base_fraction[I]>0
                for axis in ti.static(range(3)):
                    for sign in ti.static((-1,1)):
                        J=I;J[axis]+=sign
                        if self.in_grid(J):
                            if self.aperture(I,axis,sign)>0 or self.alpha(J)>.95:attached=True
                if attached:
                    # Prefer filling the accessible root before reinforcement.
                    # This is a specified deposition source, not solved flow.
                    root_bias=1.
                    if depth<0:root_bias=3.
                    wm=(1-a)*RHO*self.dv*root_bias*ti.exp(-.5*((along/.0014)**2+(side/.00075)**2+((depth-.0001)/.0013)**2))
        return wh,wm

    @ti.kernel
    def source_norm(self,p:ti.types.vector(3,ti.f32),tangent:ti.types.vector(3,ti.f32),normal:ti.types.vector(3,ti.f32)):
        self.sums[0]=0.;self.sums[1]=0.
        for I in ti.grouped(self.label):
            wh,wm=self.weights(I,p,tangent,normal)
            self.weight_heat[I]=wh;self.weight_mass[I]=wm
            if wh>0:ti.atomic_add(self.sums[0],ti.cast(wh,ti.f64))
            if wm>0:ti.atomic_add(self.sums[1],ti.cast(wm,ti.f64))

    @ti.kernel
    def sources(self,E:ti.template(),p:ti.types.vector(3,ti.f32),tangent:ti.types.vector(3,ti.f32),normal:ti.types.vector(3,ti.f32),
                input_j:ti.f64,dm:ti.f64,wire_h:ti.f64):
        self.sums[8]=0.
        for I in ti.grouped(self.label):
            # Weights are frozen before any neighboring mass is changed.
            # Re-evaluating connectivity here would race parallel writes.
            wh,wm=self.weight_heat[I],self.weight_mass[I]
            added=ti.min(dm*wm/ti.max(self.sums[1],1e-30),ti.max(0.,(1-self.base_fraction[I])*RHO*self.dv-self.mass[I]))
            if added>0:
                self.mass[I]+=added
                E[I]+=added*wire_h
                ti.atomic_add(self.sums[8],added)
            if wh>0:
                E[I]+=(input_j-dm*wire_h)*wh/ti.max(self.sums[0],1e-30)

    @ti.kernel
    def phase(self,E:ti.template()):
        for I in ti.grouped(self.label):
            m=self.cell_mass(I)
            if m>0:
                temperature=self.inverse_h(E[I]/m)
                self.temperature[I]=ti.cast(temperature,ti.f32)
                self.peak[I]=ti.cast(ti.max(self.peak[I],temperature),ti.f32)
                if temperature>TS:self.fused[I]=1
            else:self.temperature[I]=T0

    @ti.kernel
    def join_liquid_faces(self):
        for I in ti.grouped(self.label):
            bits=self.bonds[I]
            if self.temperature[I]>TS:
                for axis in ti.static(range(3)):
                    J=I;J[axis]+=1
                    if self.in_grid(J):
                        if self.temperature[J]>TS:
                            if (self.aperture(I,axis,1)>0 and self.base_fraction[I]>0 and self.base_fraction[J]>0) or self.filler_closes(I,J):
                                bits=bits|(1<<axis)
            self.bonds[I]=bits

    @ti.kernel
    def shared_face_fluxes(self):
        # Compute each physical interface ONCE. Both incident cells consume
        # this same FP64 flux with opposite signs, avoiding GPU fast-math
        # reassociation differences from evaluating each direction separately.
        for I in ti.grouped(self.label):
            for axis in ti.static(range(3)):
                self.face_heat[I][axis]=0.
                J=I;J[axis]+=1
                if self.in_grid(J):
                    a=self.alpha(I);b=self.alpha(J)
                    face=ti.cast(0.,ti.f64)
                    if self.base_fraction[I]>0 and self.base_fraction[J]>0:face=self.aperture(I,axis,1)
                    fill_contact=ti.min(ti.min(a,b),(self.mass[I]+self.mass[J])/(RHO*self.dv))
                    face=ti.max(face,fill_contact)
                    if a<=0 or b<=0:face=0.
                    if face>0:
                        k=ti.cast(self.conductivity(self.temperature[I]),ti.f64)
                        kj=ti.cast(self.conductivity(self.temperature[J]),ti.f64)
                        conductance=2*k*kj/(k+kj)*face*self.dx
                        if self.label[I]>0 and self.label[J]>0 and self.label[I]!=self.label[J]:
                            if (self.bonds[I]&(1<<axis))==0:
                                conductance=1./(1./conductance+1./(10000.*self.dx*self.dx))
                        self.face_heat[I][axis]=conductance*(ti.cast(self.temperature[J],ti.f64)-ti.cast(self.temperature[I],ti.f64))

    def transport(self,E,Next,dt):
        self.shared_face_fluxes()
        self._transport(E,Next,dt)

    @ti.kernel
    def _transport(self,E:ti.template(),Next:ti.template(),dt:ti.f64):
        self.sums[2]=0.
        self.sums[9]=0.
        for I in ti.grouped(self.label):
            a=self.alpha(I)
            Next[I]=E[I]
            if a>0:
                T=self.temperature[I];k=ti.cast(self.conductivity(T),ti.f64)
                q=ti.cast(0.,ti.f64);area_exposed=ti.cast(0.,ti.f64)
                boundary_loss=ti.cast(0.,ti.f64)
                for axis in ti.static(range(3)):
                    for sign in ti.static((-1,1)):
                        J=I;J[axis]+=sign
                        neighbor_alpha=0.
                        if self.in_grid(J):neighbor_alpha=self.alpha(J)
                        face=ti.cast(0.,ti.f64)
                        if self.in_grid(J):
                            if self.base_fraction[I]>0 and self.base_fraction[J]>0:face=self.aperture(I,axis,sign)
                            fill_contact=ti.min(ti.min(a,neighbor_alpha),(self.mass[I]+self.mass[J])/(RHO*self.dv))
                            face=ti.max(face,fill_contact)
                        if neighbor_alpha<=0:face=0.
                        if self.in_grid(J):
                            if sign>0:q+=self.face_heat[I][axis]
                            else:q-=self.face_heat[J][axis]
                        if not self.in_grid(J):
                            continuation=ti.cast(0.,ti.f64)
                            if self.ghost(I,axis,sign)>1e-10:continuation=self.aperture(I,axis,sign)
                            if continuation>0:
                                boundary_loss+=2*k*54./(k+54.)*continuation*self.dx*(T-T0)
                                face=continuation
                        area_exposed+=ti.max(0.,a-face)*self.dx*self.dx
                loss=area_exposed*(20.*(T-T0)+.7*5.670374419e-8*(ti.cast(T,ti.f64)**4-T0**4))
                Next[I]=E[I]+dt*(q-loss-boundary_loss)
                ti.atomic_add(self.sums[2],dt*(loss+boundary_loss))
                ti.atomic_add(self.sums[9],dt*boundary_loss)

    @ti.kernel
    def totals(self,E:ti.template()):
        for j in range(3,8):self.sums[j]=0.
        for I in ti.grouped(self.label):
            m=self.cell_mass(I)
            if m>0:
                liquid=ti.min(1.,ti.max(0.,(self.temperature[I]-TS)/(TL-TS)))
                ti.atomic_add(self.sums[3],E[I])
                ti.atomic_add(self.sums[4],m*liquid)
                ti.atomic_add(self.sums[5],self.mass[I])
                if self.label[I]>0:ti.atomic_add(self.sums[6],self.base_fraction[I]*RHO*self.dv*liquid)
                ti.atomic_max(self.sums[7],ti.cast(self.temperature[I],ti.f64))

    def add_source(self,E,p,tangent,normal,input_j,dm,wire_h):
        """Conservative bounded source step, including capacity redistribution."""
        p=np.asarray(p,np.float32);tangent=np.asarray(tangent,np.float32);normal=np.asarray(normal,np.float32)
        self.source_norm(p,tangent,normal)
        norms=self.sums.to_numpy()
        if norms[0]<=0 or (dm>0 and norms[1]<=0):
            raise RuntimeError('Moving heat/mass source lost contact with actual material')
        self.sources(E,p,tangent,normal,float(input_j),float(dm),float(wire_h))
        remaining=max(0.,dm-self.sums[8])
        for _ in range(12):
            if remaining<=max(dm*1e-10,1e-16):break
            self.source_norm(p,tangent,normal)
            self.sources(E,p,tangent,normal,remaining*wire_h,remaining,wire_h)
            remaining=max(0.,remaining-self.sums[8])
        if remaining>max(dm*1e-7,1e-14):
            raise RuntimeError('Connected deposition volume has no remaining capacity')
        return {'added_mass':dm-remaining,'pending_mass':remaining}


def _json(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,(np.integer,np.floating)):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value))


def connected_fusion_depth(temperature_profiles,parent_mask,depth_centres,cell_width):
    """Current surface-connected melt only; never connect disparate past peaks."""
    connected=np.logical_and.accumulate(np.asarray(parent_mask,bool)&(np.asarray(temperature_profiles)>TS),axis=-1)
    return np.where(connected,np.asarray(depth_centres)+cell_width*.5,0.).max(axis=-1)


def run(part_id,dx=.0005,cool=35.,margin=.025,output=None,max_time=None):
    from weld_volume_geometry import build_volume,build_surface_probes
    from melt_connectivity_3d import current_melt_bridge,mother_probe_mask
    from scipy.spatial import cKDTree
    folder=B/'parts_v5'/part_id
    meta=json.loads((folder/'part.json').read_text());card=meta['process_card']
    schedule={key:value for key,value in np.load(folder/'source_schedule.npz').items()}
    process=MAGProcess(card)
    volume=build_volume(folder,dx=dx,margin=margin)
    probes=build_surface_probes(folder,volume,ds=dx,u_half=.012,depth_max=.004)
    ti.init(arch=ti.cuda,default_fp=ti.f32,default_ip=ti.i32,offline_cache=True,log_level=ti.WARN,device_memory_GB=4.)
    default_sigma=[.0030,.0024,.0018] if 'butt' in meta['family'] else [.0025,.0020,.0015]
    sigma=np.asarray(card.get('gaussian_heat_source_sigma_m',default_sigma),float)
    if sigma.shape!=(3,) or not np.isfinite(sigma).all() or np.any(sigma<dx*.5):
        raise ValueError('Gaussian heat-source sigma must contain three finite resolved positive lengths')
    volume['heat_source_sigma_m']=sigma.tolist()
    depth_center=float(card.get('gaussian_heat_source_depth_center_m',-.00065))
    if not np.isfinite(depth_center) or abs(depth_center)>margin:
        raise ValueError('Gaussian heat-source center must be finite and inside the modeled normal extent')
    volume['heat_source_depth_center_m']=depth_center
    model=MeltVolume(volume)
    data=np.load(folder/'seam.npz');seam=data['points'];ss=data['s'];normals=data['outward']
    length=float(ss[-1]);periodic=bool(np.linalg.norm(seam[0]-seam[-1])<1e-5)
    end=float(meta['schedule']['arc_end_s'])+cool
    if max_time is not None:end=min(end,max_time)
    # 1ms during welding resolves the prescribed electrical waveform by
    # quadrature; the Fourier limit also applies to empty/new material cells.
    basefrac_for_cfl=volume.get('base_fraction',(volume['labels']>0).astype(np.float32))
    face_sum=np.zeros_like(basefrac_for_cfl)
    for axis,key in enumerate('xyz'):
        faces=volume['base_face_fraction'][key]
        face_sum+=np.take(faces,np.arange(model.shape[axis]),axis=axis)+np.take(faces,np.arange(1,model.shape[axis]+1),axis=axis)
    cut_ratio=np.divide(basefrac_for_cfl,face_sum,out=np.full_like(face_sum,10.),where=(basefrac_for_cfl>0)&(face_sum>0))
    # Use REAL face areas, including small cut cells. Their mass/conductance
    # ratio limits dt; do not shrink real apertures merely to speed the solver.
    limit=min(.32/6,.72*float(cut_ratio.min()))*RHO*CP0*dx*dx/54.
    step_active=min(.001,limit);step_cool=min(.002,limit)
    print('VOLUME_READY',part_id,volume['labels'].shape,'dx',dx,'dt',step_active,flush=True)
    now=0.;next_save=0.;input_j=loss_j=expected_mass=0.
    E,Next=model.energy,model.buffer
    temperatures=[];peaks=[];depths=[];maxdepths=[];areas=[];ledger=[]
    root_areas=[];wire_temperatures=[];wire_liquids=[];bridge_ledger=[];boundary_loss_j=0.
    snapshot_targets=sorted(set(round(t/.05)*.05 for t in [float(meta['schedule']['weld_start_s'])+1.,
        (float(meta['schedule']['weld_start_s'])+float(meta['schedule']['weld_end_s']))/2,
        float(meta['schedule']['arc_end_s']),float(meta['schedule']['arc_end_s'])+.25,
        float(meta['schedule']['arc_end_s'])+1.,float(meta['schedule']['arc_end_s'])+3.,end] if t<=end))
    snapshots=[];snapshot_times=[]
    area=np.zeros_like(probes['s'],dtype=np.float64)
    max_depth=np.zeros((len(probes['s']),len(probes['u'])),np.float32)
    started=time.perf_counter();last_log=-10.
    indices=probes.get('centre_grid_indices',probes.get('grid_indices'))
    if indices is None:
        positions=probes['positions']+probes['inward'][:,:,None,:]*(dx*.25)
        indices=np.rint((positions-volume['origin'])/dx).astype(np.int32)
    indices=np.asarray(indices)
    valid=np.all((indices>=0)&(indices<np.asarray(volume['labels'].shape)),axis=-1)
    idx=np.clip(indices,0,np.asarray(volume['labels'].shape)-1)
    ii,jj,kk=idx[...,0],idx[...,1],idx[...,2]
    parent=mother_probe_mask(volume,probes,indices)
    depth_axis=probes.get('centre_depth',probes.get('depth'))
    if depth_axis is None:raise KeyError('surface probes need depth array')
    # Bin actual retained wire mass by nearest physical seam section. Section
    # quadrature preserves the 3D deposited volume, including the end bins.
    grid_xyz=volume['origin']+np.indices(model.shape).reshape(3,-1).T*dx
    seam_xyz=np.array([np.interp(probes['s'],ss,seam[:,k]) for k in range(3)]).T
    _,section=cKDTree(seam_xyz).query(grid_xyz)
    section_tangent=np.gradient(seam_xyz,axis=0)
    if periodic:
        section_tangent=np.roll(seam_xyz,-1,axis=0)-np.roll(seam_xyz,1,axis=0)
    section_tangent/=np.linalg.norm(section_tangent,axis=1)[:,None]
    projected_s=probes['s'][section]+np.sum((grid_xyz-seam_xyz[section])*section_tangent[section],axis=1)
    spacing=length/(len(probes['s']) if periodic else len(probes['s'])-1)
    raw_coordinate=projected_s/spacing
    if periodic:
        coordinate=raw_coordinate%len(probes['s']);bin0=np.floor(coordinate).astype(int);bin1=(bin0+1)%len(probes['s']);blend=coordinate-bin0
    else:
        coordinate=np.clip(raw_coordinate,0,len(probes['s'])-1);bin0=np.minimum(np.floor(coordinate).astype(int),len(probes['s'])-2);bin1=bin0+1;blend=coordinate-bin0
    normal_grid=np.array([np.interp(probes['s'],ss,normals[:,k]) for k in range(3)]).T
    signed_depth=np.sum((grid_xyz-seam_xyz[section])*normal_grid[section],axis=1)
    minimum_depth=-card['thickness_m'] if abs(float(normals[0,2]))>.96 else -dx*.25
    allowed=signed_depth>=minimum_depth
    if not periodic:allowed&=(projected_s>=0)&(projected_s<=length)
    model.deposition_allowed.from_numpy(allowed.reshape(model.shape).astype(np.int32))
    widths=np.full(len(probes['s']),length/len(probes['s']) if periodic else length/(len(probes['s'])-1))
    if not periodic:widths[[0,-1]]*=.5
    basefrac=volume.get('base_fraction',(volume['labels']>0).astype(np.float32))
    owners=volume.get('owner_labels',volume['labels'])
    root_ratio=np.zeros(len(grid_xyz))
    if abs(float(normals[0,2]))>.96:
        # Exact rectangular root-gap intersection, as a share of available
        # void in each cut cell. Do not count above-surface reinforcement.
        components=volume['components'];lo0,hi0=components[0]['bounds_min'],components[0]['bounds_max']
        lo1,hi1=components[1]['bounds_min'],components[1]['bounds_max']
        gap_axis=int(np.argmax(np.maximum(lo1-hi0,lo0-hi1)))
        gap_lo=min(hi0[gap_axis],hi1[gap_axis]);gap_hi=max(lo0[gap_axis],lo1[gap_axis])
        frac=np.clip((np.minimum(grid_xyz[:,gap_axis]+dx/2,gap_hi)-np.maximum(grid_xyz[:,gap_axis]-dx/2,gap_lo))/dx,0,1)
        frac*=np.clip((np.minimum(grid_xyz[:,2]+dx/2,min(hi0[2],hi1[2]))-np.maximum(grid_xyz[:,2]-dx/2,max(lo0[2],lo1[2])))/dx,0,1)
        root_ratio=np.minimum(1,frac/np.maximum(1-basefrac.ravel(),1e-15))
    def section_sum(values):
        values=values.ravel()
        return np.bincount(bin0,weights=values*(1-blend),minlength=len(widths))+np.bincount(bin1,weights=values*blend,minlength=len(widths))
    while now<=end+1e-10:
        if now>=next_save-1e-9 or now>=end-1e-9:
            model.totals(E);sums=model.sums.to_numpy()
            T=model.temperature.to_numpy();peak=model.peak.to_numpy()
            mf=model.mass.to_numpy();wire_by_s=section_sum(mf)
            if snapshot_targets and now>=snapshot_targets[0]-1e-8:
                snapshots.append(T.astype(np.float16));snapshot_times.append(now);snapshot_targets.pop(0)
            area=wire_by_s/RHO/widths
            root_areas.append((section_sum(mf.ravel()*root_ratio)/RHO/widths).astype(np.float32))
            wire_temperatures.append(np.divide(section_sum(mf*T),wire_by_s,out=np.full(len(widths),T0),where=wire_by_s>1e-15).astype(np.float32))
            wire_liquids.append(np.divide(section_sum(mf*np.clip((T-TS)/(TL-TS),0,1)),wire_by_s,out=np.zeros(len(widths)),where=wire_by_s>1e-15).astype(np.float32))
            bridge=current_melt_bridge(T,basefrac,owners,mf/(RHO*dx**3),volume.get('base_face_fraction'),cell_volume_m3=dx**3)
            bridge_ledger.append([now,int(bridge['bridge_any']),sum(bridge['parent_molten_mass_kg'].values())])
            probe_T=T[ii,jj,kk];probe_peak=peak[ii,jj,kk]
            probe_T=np.where(valid,probe_T,T0);probe_peak=np.where(valid,probe_peak,T0)
            # The first real parent-metal cell is used at a surface. Voids
            # such as the unfilled butt root are never counted as fusion.
            current=connected_fusion_depth(probe_T,parent,depth_axis,dx)
            max_depth=np.maximum(max_depth,current)
            temperatures.append(probe_T[:,:,0].astype(np.float16));peaks.append(probe_peak[:,:,0].astype(np.float16))
            depths.append(current.astype(np.float16));maxdepths.append(max_depth.astype(np.float16));areas.append(area.astype(np.float32).copy())
            ledger.append([now,input_j,sums[3],loss_j,sums[7],sums[4],sums[5]])
            historical_max=float(peak.max())
            if historical_max>3100:
                ip=np.unravel_index(peak.argmax(),peak.shape)
                print('THERMAL_GUARD',now,ip,'base',basefrac[ip],'mass_kg',mf[ip],'Tnow',T[ip],'minE',E.to_numpy().min(),flush=True)
                np.savez_compressed('/tmp/weld_thermal_guard.npz',T=T,peak=peak,mass=mf,base=basefrac,E=E.to_numpy(),origin=volume['origin'],dx=dx)
                raise RuntimeError(f'{part_id}: peak T={historical_max:.1f} K exceeds no-evaporation model; review source/material parameters')
            if now-last_log>=1.:
                print('MELT_STEP',part_id,round(now,3),'Tmax',round(sums[7],1),'base_liquid_g',round(sums[6]*1000,4),'wall_s',round(time.perf_counter()-started,1),flush=True);last_log=now
            next_save+=.05
        if now>=end-1e-9:break
        active=now<float(meta['schedule']['arc_end_s'])
        dt=min(step_active if active else step_cool,end-now,max(1e-8,next_save-now))
        mid=now+dt*.5
        progress=float(np.interp(mid,schedule['time_s'],schedule['progress']))
        power=float(np.interp(mid,schedule['time_s'],schedule['power_fraction']))
        wf=float(np.interp(mid,schedule['time_s'],schedule['wfs_fraction']))
        across=float(np.interp(mid,schedule['time_s'],schedule.get('across_m',np.zeros_like(schedule['time_s']))))
        if power>0 or wf>0:
            position=np.array([np.interp(progress*length,ss,seam[:,k]) for k in range(3)])
            normal=np.array([np.interp(progress*length,ss,normals[:,k]) for k in range(3)]);normal/=np.linalg.norm(normal)
            segment=min(len(ss)-2,max(0,int(np.searchsorted(ss,progress*length)-1)))
            tangent=seam[segment+1]-seam[segment];tangent/=np.linalg.norm(tangent)
            side=np.cross(tangent,normal);side/=np.linalg.norm(side)
            if abs(normal[2])>.96:position+=side*across
            else:position+=(normal+np.sign(across)*side)*abs(across)/np.sqrt(2)
            electrical=process.integrate(now,now+dt,16)
            energy=float(electrical['energy_J'])*process.efficiency*power
            dm=process.mass_rate*wf*dt
            hot_h=min(float(enthalpy(1850.)),energy*.45/max(dm,1e-30))
            model.add_source(E,position,tangent,normal,energy,dm,hot_h)
            model.phase(E)
            model.join_liquid_faces()
            input_j+=energy;expected_mass+=dm
        if input_j>0:
            model.transport(E,Next,dt);loss_j+=model.sums[2];boundary_loss_j+=model.sums[9]
            E,Next=Next,E;model.phase(E);model.join_liquid_faces()
        now+=dt
    ledger=np.asarray(ledger)
    residual=float(np.max(np.abs(ledger[:,1]-ledger[:,2]-ledger[:,3]))/max(input_j,1.))
    mass_error=float(abs(ledger[-1,6]-expected_mass)/max(expected_mass,1e-30))
    if residual>2e-4 or mass_error>1e-4:raise RuntimeError(('Conservation check failed',residual,mass_error))
    params=dict(model_version=7,model='3D Cartesian conservative finite-volume parent metal + connected fractional wire deposition, enthalpy latent phase change; prescribed heat/mass sources; no liquid momentum/MHD',
                dx_m=dx,dt_s=step_active,dt_cool_s=step_cool,cut_cell_min_volume_to_face_ratio=float(cut_ratio.min()),thickness_m=card['thickness_m'],physical_plate_thickness_m=card['thickness_m'],
                length_m=length,periodic=periodic,solidus_K=TS,liquidus_K=TL,latent_J_kg=LATENT,rho_kg_m3=RHO,
                specific_heat_J_kgK=f'{CP0}+{CP_SLOPE}*(T-{T0})',conductivity_W_mK='max(27,54-0.018*(T-293.15))',
                unmelted_interface_conductance_W_m2K=10000.,efficiency=process.efficiency,
                partial_filler_contact='unresolved volume-fraction closure: area/dx²=min(alphaI,alphaJ,fillerI+fillerJ); real parent-parent faces retain actual CAD aperture',
                gaussian_heat_source_sigma_m=volume['heat_source_sigma_m'],
                gaussian_heat_source_depth_center_m=depth_center,source_depth_offset_m=-depth_center,
                source_calibration='prescribed finite volumetric Gaussian source; dimensions not fitted to measured coupons',
                deposition_domain='connected local void, clipped to full seam start/end and physical root depth; prescribed kernel, no solved liquid flow',
                energy_balance_relative_residual=residual,mass_balance_relative_residual=mass_error,
                input_energy_J=input_j,deposited_mass_g=float(ledger[-1,6]*1000),maximum_temperature_K=float(model.peak.to_numpy().max()),
                root_gap_wire_volume_m3=float(np.dot(root_areas[-1],widths)),
                current_melt_bridge_observed=bool(np.asarray(bridge_ledger)[:,1].max()),
                bridge_diagnostic='simultaneous six-face liquid/mushy connectivity between both actual parents, sampled every50ms; not metallurgical qualification',
                cold_reservoir_boundary_energy_J=boundary_loss_j,
                roi_boundary='actual CAD continuation to293.15K far field; convergence with increasing margin must be checked',
                geometry_source_sha256=volume.get('source_sha256'),voxelizer_source_sha256=volume.get('voxelizer_source_sha256'),
                schedule_sha256=hashlib.sha256((folder/'source_schedule.npz').read_bytes()).hexdigest(),
                peak_liquid_mass_g=float(ledger[:,5].max()*1000),maximum_fusion_depth_m=float(max_depth.max()),
                volume_shape=list(volume['labels'].shape),volume_origin_m=volume['origin'].tolist(),
                generic_material_assumptions=True,material_model_sources=['https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=924924',
                'https://ntrs.nasa.gov/api/citations/20210022016/downloads/Updated%20ARC_WELDING_DGL_102021.pdf'],
                source_sha256=SOURCE_SHA256,elapsed_s=time.perf_counter()-started)
    output=Path(output or folder/'thermal_3d_v7.npz');output.parent.mkdir(parents=True,exist_ok=True)
    schedule_out={key:value.tolist() for key,value in schedule.items()}
    np.savez_compressed(output,temperature=np.asarray(temperatures),peak=np.asarray(peaks),fusion_depth_m=np.asarray(depths),
                        max_fusion_depth_m=np.asarray(maxdepths),area_profile=np.asarray(areas),root_fill_area_profile=np.asarray(root_areas),
                        wire_temperature_profile=np.asarray(wire_temperatures),wire_liquid_fraction_profile=np.asarray(wire_liquids),
                        melt_bridge_ledger=np.asarray(bridge_ledger),ledger=ledger,x=probes['s'],y=probes['u'],
                        params=json.dumps(params),schedule=json.dumps(schedule_out),grid_peak_K=model.peak.to_numpy().astype(np.float16),
                        grid_parent_labels=volume['labels'],grid_filler_fraction=(model.mass.to_numpy()/(RHO*dx**3)).astype(np.float16))
    np.savez_compressed(output.with_suffix('.fields.npz'),time_s=np.asarray(snapshot_times),temperature_K=np.asarray(snapshots),
                        base_fraction=basefrac.astype(np.float16),parent_labels=owners.astype(np.uint8),origin_m=volume['origin'],dx_m=dx,solidus_K=TS,liquidus_K=TL)
    output.with_suffix('.json').write_text(json.dumps(params,indent=2))
    print('MELT_COMPLETE',output,'energy_error',residual,'mass_error',mass_error,flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part_id');parser.add_argument('--dx',type=float,default=.0005)
    parser.add_argument('--cool',type=float,default=35.);parser.add_argument('--margin',type=float,default=.025)
    parser.add_argument('--output',type=Path);parser.add_argument('--max-time',type=float)
    a=parser.parse_args();run(a.part_id,a.dx,a.cool,a.margin,a.output,a.max_time)
