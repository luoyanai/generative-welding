"""Independent analytic/unit checks for the3D enthalpy finite-volume solver.

Examples:
  venv/bin/python generative_welding/validate_weld_pool_3d.py --arch cpu --quick
  venv/bin/python generative_welding/validate_weld_pool_3d.py --arch cuda

Checks use analytic face balances, a continuum3D Gaussian diffusion solution,
thermodynamic quadrature, deliberately blocked interfaces and capacity stress
cases. They do not compare the solver to another copy of its update loop.
Passing establishes numerical properties of the declared model, not measured
weld-pool calibration, liquid-flow CFD, metallurgy or a qualified WPS.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
import taichi as ti
import weld_pool_3d as pool
from melt_connectivity_3d import current_melt_bridge,mother_probe_mask

ROOT=Path(__file__).resolve().parent
SOURCE_HASHES_AT_START={
    "solver":hashlib.sha256(Path(pool.__file__).read_bytes()).hexdigest(),
    "validation":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "connectivity":hashlib.sha256((ROOT/"melt_connectivity_3d.py").read_bytes()).hexdigest(),
}


def require(condition,message):
    if not condition:raise AssertionError(message)


def h_quadrature(temperature):
    """Independent Gauss integration of declared cp plus latent phase budget."""
    temperature=np.asarray(temperature,dtype=float)
    interval=np.maximum(temperature-pool.T0,0.)
    nodes,weights=np.polynomial.legendre.leggauss(8)
    sample=pool.T0+interval[...,None]*(nodes+1)*.5
    cp=pool.CP0+pool.CP_SLOPE*(sample-pool.T0)
    sensible=interval*.5*np.sum(cp*weights,axis=-1)
    latent=pool.LATENT*np.clip((temperature-pool.TS)/(pool.TL-pool.TS),0.,1.)
    return sensible+latent


def volume(labels,dx=.001,origin=None,base_fraction=None,faces=None,ghosts=None):
    labels=np.asarray(labels,np.int32)
    result=dict(labels=labels,dx=float(dx),origin=np.zeros(3) if origin is None else np.asarray(origin,dtype=float))
    if base_fraction is not None:result["base_fraction"]=np.asarray(base_fraction,np.float32)
    if faces is not None:result["base_face_fraction"]=faces
    if ghosts is not None:result["ghost_base_fraction"]=ghosts
    return result


def set_temperature(model,target,base_fraction=None,filler=None):
    target=np.broadcast_to(np.asarray(target,dtype=float),model.shape)
    base=(model.label.to_numpy()>0).astype(float) if base_fraction is None else np.asarray(base_fraction,dtype=float)
    fill=np.zeros(model.shape) if filler is None else np.asarray(filler,dtype=float)
    model.mass.from_numpy(fill*pool.RHO*model.dv)
    model.energy.from_numpy((base+fill)*pool.RHO*model.dv*h_quadrature(target))
    model.phase(model.energy)


def blank_faces(shape):
    return {key:np.zeros(tuple(n+int(k==axis) for k,n in enumerate(shape)),np.float32)
            for axis,key in enumerate("xyz")}


def thermo_inverse():
    target=np.unique(np.r_[np.linspace(pool.T0,3250.,1001),
                           [pool.TS-.001,pool.TS,pool.TS+.001,pool.TL-.001,pool.TL,pool.TL+.001]])
    model=pool.MeltVolume(volume(np.ones((len(target),1,1),np.int32)))
    set_temperature(model,target[:,None,None])
    measured=model.temperature.to_numpy().ravel()
    error=float(np.max(abs(measured-target)))
    require(error<.005,f"Enthalpy inverse error {error}K")
    nodes,weights=np.polynomial.legendre.leggauss(8)
    x=pool.TS+(nodes+1)*.5*(pool.TL-pool.TS)
    sensible=float(np.sum((pool.CP0+pool.CP_SLOPE*(x-pool.T0))*weights)*(pool.TL-pool.TS)*.5)
    latent=float(h_quadrature(pool.TL)-h_quadrature(pool.TS)-sensible)
    require(abs(latent-pool.LATENT)<1e-6,"Wrong latent energy between solidus/liquidus")
    # Resolidification returns the correct sensible energy; melt history stays.
    set_temperature(model,np.full(model.shape,300.))
    require(np.max(abs(model.temperature.to_numpy()-300.))<.005,"Cooling inverse is hysteretic")
    return dict(max_inverse_error_K=error,latent_budget_J_kg=latent,samples=len(target))


def _surface_loss(T,area):
    return area*(20.*(T-pool.T0)+.7*5.670374419e-8*(T**4-pool.T0**4))


def two_cell_face_balance():
    model=pool.MeltVolume(volume(np.ones((2,1,1),np.int32),dx=.001))
    set_temperature(model,np.array([600.,300.])[:,None,None])
    before=model.energy.to_numpy().ravel();T=model.temperature.to_numpy().ravel().astype(float)
    k=np.maximum(27.,54.-.018*(T-pool.T0));G=2*k[0]*k[1]/k.sum()*model.dx
    dt=1e-4;loss=np.array([_surface_loss(t,5*model.dx**2) for t in T])
    expected=before+dt*np.array([G*(T[1]-T[0])-loss[0],G*(T[0]-T[1])-loss[1]])
    model.transport(model.energy,model.buffer,dt)
    after=model.buffer.to_numpy().ravel();measured_loss=float(model.sums[2])
    error=float(np.max(abs(after-expected)))
    residual=float(abs(after.sum()-before.sum()+measured_loss))
    require(error<2e-8,f"Wrong harmonic face flux or exposed-face balance:{error}J")
    require(residual<1e-12,"Internal face heat does not cancel")
    return dict(max_cell_energy_error_J=error,total_energy_residual_J=residual,conductance_W_K=float(G))


def blocked_partial_parent_gap():
    """99%mother cells with a real closed aperture must NOT short across air."""
    shape=(2,1,1);base=np.full(shape,.99,np.float32);faces=blank_faces(shape)
    model=pool.MeltVolume(volume(np.array([1,2]).reshape(shape),base_fraction=base,faces=faces))
    set_temperature(model,np.array([600.,300.]).reshape(shape),base_fraction=base)
    before=model.energy.to_numpy().ravel();T=model.temperature.to_numpy().ravel().astype(float)
    dt=1e-4
    expected=before-dt*np.array([_surface_loss(T[i],6*float(base.ravel()[i])*model.dx**2) for i in range(2)])
    model.transport(model.energy,model.buffer,dt)
    after=model.buffer.to_numpy().ravel();error=float(np.max(abs(after-expected)))
    require(error<2e-8,f"Pure99%parent cells spuriously conduct across aperture0:{error}J")
    set_temperature(model,np.full(shape,1800.),base_fraction=base)
    if hasattr(model,"join_liquid_faces"):
        model.join_liquid_faces()
        require(int(model.bonds.to_numpy()[0,0,0])&1==0,"Unfilled air gap becomes a permanent metal bond")
    return dict(max_forbidden_gap_flux_energy_J=error,base_fraction=.99,filler_fraction=0.)


def ghost_boundary_balance():
    shape=(1,1,1);faces=blank_faces(shape);faces["x"][-1]=1.
    ghost={"x+":np.ones((1,1),np.float32)}
    model=pool.MeltVolume(volume(np.ones(shape,np.int32),faces=faces,ghosts=ghost))
    set_temperature(model,np.full(shape,600.));T=float(model.temperature.to_numpy().item())
    before=float(model.energy.to_numpy().item());dt=1e-5;k=max(27.,54.-.018*(T-pool.T0))
    conducted=2*k*54./(k+54.)*model.dx*(T-pool.T0)*dt
    surface=_surface_loss(T,5*model.dx**2)*dt
    model.transport(model.energy,model.buffer,dt)
    after=float(model.buffer.to_numpy().item())
    error=abs(after-(before-conducted-surface))
    require(error<2e-8,f"Ghost continuation/real-air surfaces confused:{error}J")
    require(abs(float(model.sums[9])-conducted)<2e-8,"Ghost heat sink omitted from reservoir ledger")
    return dict(energy_error_J=error,conducted_to_excluded_parent_J=conducted,radiation_convection_J=surface)


def actual_partial_parent_face_flux():
    """A small material volume may still have one FULL physical metal face."""
    shape=(2,1,1);base=np.array([.4,1.],np.float32).reshape(shape);faces=blank_faces(shape)
    faces["x"][1]=1.
    model=pool.MeltVolume(volume(np.ones(shape,np.int32),base_fraction=base,faces=faces))
    set_temperature(model,np.array([600.,300.]).reshape(shape),base_fraction=base)
    T=model.temperature.to_numpy().ravel().astype(float);k=np.maximum(27.,54.-.018*(T-pool.T0))
    expected=2*k[0]*k[1]/k.sum()*model.dx*(T[1]-T[0])
    require(hasattr(model,"shared_face_fluxes"),"Single shared physical-face flux API required")
    model.shared_face_fluxes();measured=float(model.face_heat.to_numpy()[0,0,0,0])
    error=abs(measured-expected)/abs(expected)
    require(error<2e-6,f"Actual aperture1 incorrectly scaled by parent volume.4: ratio={measured/expected}")
    return dict(parent_fraction=.4,actual_shared_aperture=1.,face_flux_W=measured,
                analytic_face_flux_W=float(expected),relative_error=error,
                note="Tests Cartesian-centre face transmission; does not validate unresolved cut-cell centroid geometry")


def cut_cell_local_cfl():
    shape=(2,1,1);base=np.array([.01,1.],np.float32).reshape(shape);faces=blank_faces(shape);faces["x"][1]=1.
    model=pool.MeltVolume(volume(np.ones(shape,np.int32),base_fraction=base,faces=faces))
    set_temperature(model,np.array([1000.,pool.T0]).reshape(shape),base_fraction=base)
    # Analytic monotonicity requirement C_i/sum(G_if), using minimum cp and
    # maximum conductivity. The cut cell is100xsmaller, not a full-voxel mass.
    minimum_capacity=float(base.min())*pool.RHO*pool.CP0*model.dv
    maximum_G=54.*model.dx
    dt=.72*minimum_capacity/maximum_G
    full_cell_dt=.32*pool.RHO*pool.CP0*model.dx**2/(6*54.)
    require(dt<full_cell_dt/3,"Stress cell is not restrictive enough to test localCFL")
    E,Next=model.energy,model.buffer;start=float(E.to_numpy().sum());loss=0.
    for _ in range(20):
        model.transport(E,Next,dt);loss+=float(model.sums[2]);E,Next=Next,E;model.phase(E)
        T=model.temperature.to_numpy()
        require(T.min()>=pool.T0-.002 and T.max()<=1000.002,"Cut-cell localCFL violates temperature bounds")
        require(float(E.to_numpy().min())>=-1e-10,"Actual aperture caused negative cut-cell enthalpy at localCFL")
    residual=abs(float(E.to_numpy().sum())+loss-start)/max(start,1.)
    require(residual<1e-10,f"Cut-cell shared-face energy residual:{residual}")
    return dict(cut_fraction=.01,dt_s=dt,unsafe_full_cell_dt_s=full_cell_dt,
                local_to_global_dt_ratio=dt/full_cell_dt,energy_relative_residual=residual)


def fractional_filler_heat_contact():
    """Tiny added metal conducts by its fraction, never by the full CAD face."""
    shape=(2,1,1);base=np.array([1.,0.],np.float32).reshape(shape);fill=np.array([0.,1e-6]).reshape(shape)
    faces=blank_faces(shape);faces["x"][1]=1. # parent exterior face, NOT a full filler face
    model=pool.MeltVolume(volume(np.array([1,0]).reshape(shape),base_fraction=base,faces=faces))
    set_temperature(model,np.array([300.,1000.]).reshape(shape),base_fraction=base,filler=fill)
    T=model.temperature.to_numpy().ravel().astype(float);k=np.maximum(27.,54.-.018*(T-pool.T0))
    full=2*k[0]*k[1]/k.sum()*model.dx*(T[1]-T[0]);expected=full*1e-6
    model.shared_face_fluxes();measured=float(model.face_heat.to_numpy()[0,0,0,0])
    ratio=measured/full
    require(measured>0,"Attached sub-voxel filler is artificially thermally insulated")
    require(abs(measured-expected)/abs(expected)<2e-6,f"Tiny filler gets full-face conductance:{ratio}")
    # Heat exchange is allowed; a full fusion/bond topology flag is not.
    set_temperature(model,np.full(shape,1800.),base_fraction=base,filler=fill)
    model.join_liquid_faces()
    require((int(model.bonds.to_numpy()[0,0,0])&1)==0,"Tiny hot filler invents a full fusion bond")
    return dict(filler_cell_fraction=1e-6,actual_to_fullface_flux_ratio=ratio,
                thermal_contact=True,full_bond_flag=False,
                closure_scope="unresolved VOF contact area proportional to added fraction; not resolved droplet wetting/flow")


def prescribed_heat_source_center():
    """An offset heat footprint shifts absorption, without adding energy."""
    dx=.0005;count=29;origin=np.full(3,-.007)
    results=[]
    for center in (-.00065,.0012):
        domain=volume(np.ones((count,count,count),np.int32),dx=dx,origin=origin)
        domain.update(heat_source_sigma_m=[.003,.0032,.0012],heat_source_depth_center_m=center)
        model=pool.MeltVolume(domain)
        model.source_norm([0,0,0],[1,0,0],[0,0,1])
        weights=model.weight_heat.to_numpy()
        z=origin[2]+np.arange(count)*dx
        measured=float(np.sum(weights*z[None,None,:])/weights.sum())
        require(abs(measured-center)<1e-5,f"Heat source normal center sign/position incorrect: {measured}")
        model.sources(model.energy,[0,0,0],[1,0,0],[0,0,1],10.,0.,0.)
        energy=float(model.energy.to_numpy().sum())
        require(abs(energy-10)<1e-9,"Shifted Gaussian changed prescribed energy")
        results.append(dict(center_m=center,absorption_centroid_m=measured,input_energy_J=energy))
    return dict(cases=results,scope='Resolved Gaussian geometry and normalization; not experimental heat-source calibration')


def source_mass_energy_capacity():
    # A nearly full central void competes with one distant, weakly weighted
    # void. There is ample TOTAL capacity; normalized weights alone overfill A.
    shape=(13,3,3);labels=np.ones(shape,np.int32);labels[6,1,1]=0;labels[11,1,1]=0
    model=pool.MeltVolume(volume(labels,origin=[-.006,-.001,-.001]))
    initial_fill=np.zeros(shape);initial_fill[6,1,1]=.999
    model.mass.from_numpy(initial_fill*pool.RHO*model.dv)
    initial_mass=float(model.mass.to_numpy().sum());initial_energy=float(model.energy.to_numpy().sum())
    dm=.1*pool.RHO*model.dv;wire_h=float(h_quadrature(1850.));input_j=dm*wire_h/.4
    require(hasattr(model,"add_source"),"Production add_source API is required for bounded-source integration test")
    result=model.add_source(model.energy,np.array([0,0,0],np.float32),np.array([1,0,0],np.float32),np.array([0,0,1],np.float32),input_j,dm,wire_h)
    mass=model.mass.to_numpy();E=model.energy.to_numpy();fraction=mass/(pool.RHO*model.dv)
    mass_error=abs(float(mass.sum())-initial_mass-dm)/dm
    energy_error=abs(float(E.sum())-initial_energy-input_j)/input_j
    require(fraction.max()<=1+1e-10,f"Fractional filler exceeds available cell volume:{fraction.max()}")
    require(mass_error<1e-7,f"Source loses wire while redistributing:{mass_error}")
    require(energy_error<1e-9,f"Wire enthalpy counted twice/lost on redistribution:{energy_error}")
    require(fraction[11,1,1]>.09,"Available remote capacity was not used")
    return dict(mass_relative_error=mass_error,energy_relative_error=energy_error,max_filler_fraction=float(fraction.max()),
                remote_filler_fraction=float(fraction[11,1,1]),driver_result=result)


def connected_source_growth():
    shape=(7,7,7);labels=np.zeros(shape,np.int32);labels[:,:,0:3]=1
    model=pool.MeltVolume(volume(labels,origin=[-.003,-.003,-.0025]))
    before=(labels>0);near=np.zeros(shape,bool)
    for axis in range(3):
        source=[slice(None)]*3;dest=[slice(None)]*3;source[axis]=slice(None,-1);dest[axis]=slice(1,None)
        near[tuple(dest)]|=before[tuple(source)];near[tuple(source)]|=before[tuple(dest)]
    dm=.25*pool.RHO*model.dv;h=float(h_quadrature(1850.));energy=dm*h/.4
    model.add_source(model.energy,[0,0,0],[0,1,0],[0,0,1],energy,dm,h)
    added=model.mass.to_numpy()>1e-18
    require(np.any(added),"No deposited metal")
    require(not np.any(added&~before&~near),"Source creates detached metal beyond one connected face")
    require(not np.any(added&before),"Source adds volume inside an already full parent cell")
    return dict(new_filler_cells=int(added.sum()),detached_cells=int(np.count_nonzero(added&~before&~near)))


def fusion_depth_current_not_peaks():
    dx=.0005;centres=(np.arange(3)+.5)*dx;parent=np.ones((2,3),bool)
    sequence=np.array([[1800.,1600.,1800.],[1600.,1800.,1800.]])
    expected=np.array([dx,0.])
    require(hasattr(pool,"connected_fusion_depth"),"Production current-depth helper is required")
    measured=pool.connected_fusion_depth(sequence,parent,centres,dx)
    require(np.allclose(measured,expected,atol=1e-12),f"Disconnected hot depth counted:{measured}")
    physical_history=float(measured.max())
    fake_history=float(pool.connected_fusion_depth(sequence.max(0),np.ones(3,bool),centres,dx))
    require(physical_history==dx and fake_history>physical_history,"Temporal-disjoint counterexample is invalid")
    empty=pool.connected_fusion_depth(np.full(3,1800.),np.array([False,True,True]),centres,dx)
    require(float(empty)==0.,"Air/root gap is silently clamped into parent metal")
    return dict(max_true_current_connected_depth_m=physical_history,invalid_peak_union_depth_m=fake_history)


def current_bridge_topology():
    shape=(3,1,1);base=np.array([1.,0.,1.]).reshape(shape);owner=np.array([1,0,2]).reshape(shape)
    faces=blank_faces(shape);T=np.full(shape,1800.);fill=np.zeros(shape)
    require(not current_melt_bridge(T,base,owner,fill,faces)["bridge_any"],"Empty gap falsely bridges")
    fill[1]=1.
    connected=current_melt_bridge(T,base,owner,fill,faces,cell_volume_m3=1e-9)
    require(connected["bridge_pairs"]==[[1,2]],"Hot connected wire does not join both actual parents")
    T[1]=1700.
    require(not current_melt_bridge(T,base,owner,fill,faces)["bridge_any"],"Cold filler falsely counts as current liquid bridge")
    shape=(2,1,1);base=np.full(shape,.99);owner=np.array([1,2]).reshape(shape);T=np.full(shape,1800.);fill=np.zeros(shape)
    require(not current_melt_bridge(T,base,owner,fill,blank_faces(shape))["bridge_any"],"99%base totaloccupancy closes a real aperture0 gap")
    fill[:]=.001
    require(not current_melt_bridge(T,base,owner,fill,blank_faces(shape))["bridge_any"],"10%ofvoid filled wrongly means closed")
    fill[:]=.0096
    require(current_melt_bridge(T,base,owner,fill,blank_faces(shape))["bridge_any"],"Declared95%available-void closure is inconsistent")
    return dict(empty_gap=False,hot_wire_bridge=True,cold_bridge=False,partial_parent_air_gap=False,
                interpretation="simultaneous thermal bridge candidate, never metallurgical quality proof")


def fractional_mother_probe_membership():
    # The cell centre is in the .6mm root gap, while40%ofits volume and the
    # actual physical probe at the plate edge belong to mother component1.
    v=dict(labels=np.zeros((1,1,1),np.uint8),owner_labels=np.ones((1,1,1),np.uint8),
           base_fraction=np.full((1,1,1),.4))
    probes=dict(centre_grid_indices=np.array([[0,0,0],[0,0,0],[0,0,0],[-1,0,0]]),
                centre_exact_labels=np.array([1,0,2,1]))
    measured=mother_probe_mask(v,probes)
    expected=np.array([True,False,False,False])
    require(np.array_equal(measured,expected),f"Cut-cell mother probes are lost or air is clamped:{measured}")
    return dict(partial_parent_retained=True,actual_air_rejected=True,wrong_component_rejected=True,outside_roi_rejected=True)


def positive_mass_temperature_scaling():
    """No temperature/transport gate may depend on an arbitrary tiny mass.

    Isolated fractional cells have exposed area proportional to volume
    fraction. Both energy and convection/radiation therefore scale with mass,
    giving the SAME source-free temperature history for every positive mass.
    Air cells separate the specimens so their heat capacities cannot interact.
    """
    shape=(10,1,1);indices=np.array([0,3,6,9]);masses=np.array([1e-6,1e-12,1e-18,1e-24])
    model=pool.MeltVolume(volume(np.zeros(shape,np.int32),dx=.001))
    mass=np.zeros(shape);mass[indices,0,0]=masses;model.mass.from_numpy(mass)
    initial_T=2000.;model.energy.from_numpy(mass*float(h_quadrature(initial_T)))
    model.phase(model.energy)
    initial=model.temperature.to_numpy()[indices,0,0].astype(float)
    require(np.max(abs(initial-initial_T))<.005,f"Positive mass is assigned ambient temperature:{initial}")
    E,Next=model.energy,model.buffer;history=[initial];expected_loss=np.zeros(len(masses));dt=.001
    for _ in range(20):
        measured=model.temperature.to_numpy()[indices,0,0].astype(float)
        alpha=masses/(pool.RHO*model.dv)
        expected_loss+=dt*np.asarray([_surface_loss(T,6*a*model.dx**2) for T,a in zip(measured,alpha)])
        model.transport(E,Next,dt);E,Next=Next,E;model.phase(E)
        history.append(model.temperature.to_numpy()[indices,0,0].astype(float))
    history=np.asarray(history);spread=float(np.max(np.ptp(history,axis=1)))
    require(spread<.005,f"Mass/alpha threshold changes source-free cooling:{spread}K")
    require(np.all(history[-1]<initial_T-.1),"Some positive-mass specimens never transport heat")
    final_energy=E.to_numpy()[indices,0,0]
    residual=np.abs(final_energy+expected_loss-masses*float(h_quadrature(initial_T)))/(masses*float(h_quadrature(initial_T)))
    require(float(residual.max())<2e-6,f"Tiny-mass energy does not obey the same boundary balance:{residual}")
    peak=model.peak.to_numpy()[indices,0,0]
    require(np.max(abs(peak-initial_T))<.005,"Threshold crossing invents a historical temperature peak")
    return dict(masses_kg=masses.tolist(),initial_temperature_K=initial.tolist(),final_temperature_K=history[-1].tolist(),
                maximum_temperature_spread_K=spread,per_specimen_energy_relative_residual=residual.tolist(),
                smallest_tested_mass_kg=float(masses.min()),
                interpretation="positive-mass scale invariance of the declared fractional-area closure; zero-mass air still has no material temperature")


def maximum_principle():
    shape=(8,8,8);indices=np.indices(shape).sum(0)
    initial=np.where(indices%2,1200.,pool.T0)
    model=pool.MeltVolume(volume(np.ones(shape,np.int32)))
    set_temperature(model,initial)
    E,Next=model.energy,model.buffer;loss=0.;start=float(E.to_numpy().sum())
    dt=.32*pool.RHO*pool.CP0*model.dx**2/(6*54.)
    for _ in range(12):
        model.transport(E,Next,dt);loss+=float(model.sums[2]);E,Next=Next,E;model.phase(E)
    T=model.temperature.to_numpy();final=float(E.to_numpy().sum())
    require(np.isfinite(T).all() and T.min()>=pool.T0-.002 and T.max()<=1200.002,"Explicit update violates maximum principle at declaredCFL")
    require(float(E.to_numpy().min())>=-1e-10,"Explicit update creates negative enthalpy")
    residual=abs(final+loss-start)/max(start,1.)
    require(residual<1e-10,f"Transport energy relative residual at stableCFL:{residual:.12g}")
    return dict(dt_s=dt,temperature_range_K=[float(T.min()),float(T.max())],energy_relative_residual=residual)


def gaussian_diffusion(levels):
    results=[];half=.018;sigma=.003;amplitude=1.;end=.06
    diffusivity=54./(pool.RHO*pool.CP0)
    for dx in levels:
        count=int(round(2*half/dx));dx=2*half/count
        x=-half+(np.arange(count)+.5)*dx;coordinates=np.meshgrid(x,x,x,indexing="ij")
        radius2=sum(c*c for c in coordinates)
        initial=pool.T0+amplitude*np.exp(-radius2/(2*sigma*sigma))
        model=pool.MeltVolume(volume(np.ones(initial.shape,np.int32),dx=dx,origin=[x[0]]*3))
        set_temperature(model,initial)
        E,Next=model.energy,model.buffer;loss=0.;start=float(E.to_numpy().sum());now=0.
        limit=.16*pool.RHO*pool.CP0*dx*dx/(6*54.)
        while now<end-1e-12:
            dt=min(limit,end-now);model.transport(E,Next,dt);loss+=float(model.sums[2]);E,Next=Next,E;model.phase(E);now+=dt
        measured=model.temperature.to_numpy().astype(float)
        variance=sigma*sigma+2*diffusivity*end
        analytic=pool.T0+amplitude*(sigma*sigma/variance)**1.5*np.exp(-radius2/(2*variance))
        interior=radius2<.012**2
        l2=float(np.sqrt(np.mean((measured[interior]-analytic[interior])**2))/amplitude)
        residual=abs(float(E.to_numpy().sum())+loss-start)/max(start,1.)
        results.append(dict(dx_m=dx,cells=count**3,relative_amplitude_L2_error=l2,energy_relative_residual=residual))
        require(residual<1e-9,"Gaussian run violates finite-volume energy accounting")
    for coarse,fine in zip(results[:-1],results[1:]):
        require(fine["relative_amplitude_L2_error"]<coarse["relative_amplitude_L2_error"]*.85,
                f"3D diffusion does not converge under refinement:{results}")
    rates=[float(np.log(a["relative_amplitude_L2_error"]/b["relative_amplitude_L2_error"])/np.log(a["dx_m"]/b["dx_m"])) for a,b in zip(results[:-1],results[1:])]
    return dict(levels=results,observed_orders=rates,analytic_model="infinite-domain3DGaussian with constantcp/k;1K perturbation keeps nonlinear-material error small",boundary_influence="initial boundary perturbation <2e-8K; interior norm excludes boundary layer")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--quick",action="store_true",help="Two diffusion grids instead of three")
    parser.add_argument("--tests",nargs="*")
    parser.add_argument("--output",type=Path,default=ROOT/"visuals/v5/physics_numerical_validation_v7.json")
    args=parser.parse_args()
    arch=ti.cpu if args.arch=="cpu" else ti.cuda
    ti.init(arch=arch,enable_fallback=False,default_fp=ti.f32,default_ip=ti.i32,offline_cache=False,
            log_level=ti.ERROR,**({"cpu_max_num_threads":4} if args.arch=="cpu" else {"device_memory_GB":3.}))
    require(ti.lang.impl.current_cfg().arch==arch,"Requested GPU silently fell back to CPU")
    cases=[("enthalpy_inverse_latent_budget",thermo_inverse),("two_cell_face_balance",two_cell_face_balance),
           ("blocked_partial_parent_gap",blocked_partial_parent_gap),("ghost_boundary_balance",ghost_boundary_balance),
           ("actual_partial_parent_face_flux",actual_partial_parent_face_flux),("cut_cell_local_cfl",cut_cell_local_cfl),
           ("fractional_filler_heat_contact",fractional_filler_heat_contact),
           ("prescribed_heat_source_center",prescribed_heat_source_center),
           ("source_mass_energy_capacity",source_mass_energy_capacity),("connected_source_growth",connected_source_growth),
           ("fusion_depth_current_not_peaks",fusion_depth_current_not_peaks),("current_3d_bridge_topology",current_bridge_topology),
           ("fractional_mother_probe_membership",fractional_mother_probe_membership),
           ("positive_mass_temperature_scaling",positive_mass_temperature_scaling),
           ("explicit_cfl_maximum_principle",maximum_principle),
           ("manufactured_3d_diffusion_refinement",lambda:gaussian_diffusion([.002,.001] if args.quick else [.002,.001,.0005]))]
    results=[]
    for name,fn in cases:
        if args.tests and name not in args.tests:continue
        began=time.perf_counter()
        try:
            metrics=fn();status="pass";error=None
        except Exception as exc:
            metrics={};status="fail";error=str(exc);traceback.print_exc()
        results.append(dict(test=name,status=status,metrics=metrics,error=error,elapsed_s=time.perf_counter()-began))
        print("PHYSICS_NUMERICAL",name,status,error or "",flush=True)
    final_hashes={"solver":hashlib.sha256(Path(pool.__file__).read_bytes()).hexdigest(),
                  "validation":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "connectivity":hashlib.sha256((ROOT/"melt_connectivity_3d.py").read_bytes()).hexdigest()}
    frozen=final_hashes==SOURCE_HASHES_AT_START
    if not frozen:
        results.append(dict(test="source_version_frozen",status="fail",metrics={},
                            error="Solver/validator/connectivity changed while tests ran; repeat on one frozen revision",elapsed_s=0.))
    report=dict(arch=args.arch,taichi_version=".".join(map(str,ti.__version__)),tests=len(results),passed=sum(r["status"]=="pass" for r in results),
                failed=sum(r["status"]=="fail" for r in results),results=results,
                solver_sha256=SOURCE_HASHES_AT_START["solver"],
                validation_sha256=SOURCE_HASHES_AT_START["validation"],
                connectivity_sha256=SOURCE_HASHES_AT_START["connectivity"],sources_unchanged_during_test=frozen,
                scope="independent analytic/microcase verification of the declared numerical model; no source-size calibration, actual-weld validation, liquid-flow solution or WPS qualification")
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("PHYSICS_NUMERICAL_COMPLETE",args.output,report["passed"],"/",report["tests"],flush=True)
    if report["failed"]:raise SystemExit(1)


if __name__=="__main__":main()
