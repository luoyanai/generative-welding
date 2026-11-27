"""Substepped metal-droplet flight, heat loss and continuous surface impacts.

Adapts the temporal particle pool, quadratic drag, support impacts and post-arc
life semantics of single-pass-reproduction/effects/welding_effects.py. Both
families are METAL, not free-space lightning. Heat is lumped steel enthalpy with
latent heat + convection/radiation; contact restitution/friction are explicit
engineering assumptions. Particle forces do not drive the robot.
"""
from collections import deque
import math
import numpy as np
from thermal_process_v5 import steel_enthalpy

T_TABLE=np.linspace(293.15,3000.,8192);H_TABLE=steel_enthalpy(T_TABLE)

def temperature(h):return float(np.interp(max(0,float(h)),H_TABLE,T_TABLE))

def advance(p,time,trace=None,part_world=None):
    age=float(time-p['birth'])
    if age<0 or age>p['life']:return None
    state=p.get('sim')
    if state is None or state['birth']!=p['birth'] or time<state['time']-1e-8:
        state=dict(birth=p['birth'],time=p['birth'],position=np.array(p['origin'],float),velocity=np.array(p['velocity'],float),
         enthalpy=float(steel_enthalpy(p.get('temperature0',2050.))),bounces=0,stuck=False,attached_local=None,
         history=deque([(p['birth'],np.array(p['origin'],float))],maxlen=128),absorbed=False)
        p['sim']=state
    radius=float(p['radius']);rho=7850.;area_mass=3/(rho*radius)
    while state['time']<time-1e-10:
        dt=min(1/720,time-state['time']);pos=state['position'];vel=state['velocity'];T=temperature(state['enthalpy'])
        if state['stuck']:
            if state['attached_local'] is not None and part_world is not None:
                pos=(part_world@np.r_[state['attached_local'],1])[:3]
            candidate=pos;acceleration=np.zeros(3)
        else:
            speed=float(np.linalg.norm(vel));Re=max(.01,1.2*speed*2*radius/1.8e-5)
            Cd=24/Re*(1+.15*Re**.687) if Re<1000 else .44
            drag=3*1.2*Cd/(8*rho*radius)
            acceleration=np.array([0.,0.,-9.81])-drag*speed*vel
            candidate=pos+vel*dt+.5*acceleration*dt*dt
        hit=trace(pos,candidate,radius,state['time']+dt) if trace is not None and not state['stuck'] else None
        consumed=dt
        if hit is not None:
            consumed=dt*float(np.clip(hit.get('fraction',1.),.03,1.))
            vel=vel+acceleration*consumed
            normal=np.asarray(hit['normal'],float);surface_v=np.asarray(hit.get('velocity',[0,0,0]),float)
            relative=vel-surface_v;vn=float(relative@normal)
            if vn>0:normal=-normal;vn=-vn
            tangent=relative-vn*normal
            # Molten substrate absorbs a returning grain; cold/oxidized steel
            # permits a small dissipative rebound, as in the reference clip.
            surface_T=float(hit.get('temperature_K',293.15))
            restitution=.11 if T>1720 else .23
            tangent*=max(0.,1-.30*(1+restitution)*abs(vn)/max(np.linalg.norm(tangent),1e-12))
            vel=surface_v+tangent-restitution*vn*normal
            candidate=np.asarray(hit['point'],float)+normal*2e-6
            state['bounces']+=1
            if surface_T>=1720 or state['bounces']>=3 or np.linalg.norm(vel-surface_v)<.08:
                state['stuck']=True;vel=surface_v
                state['attached_local']=hit.get('local_point')
                state['surface_temperature_K']=surface_T
                state['absorbed']=surface_T>=1720
        elif not state['stuck']:
            vel=vel+acceleration*dt
        # Physical thermal loss includes latent heat through H(T) inversion.
        loss=area_mass*(22*(T-293.15)+.7*5.670374419e-8*(T**4-293.15**4))
        if state['stuck']:
            contact=3*35*.0625/(4*rho*radius*radius)
            loss+=contact*(T-state.get('surface_temperature_K',293.15))
        state['enthalpy']=max(0.,state['enthalpy']-loss*consumed)
        state['time']+=consumed;state['position']=candidate;state['velocity']=vel
        state['history'].append((state['time'],candidate.copy()))
    state['temperature_K']=temperature(state['enthalpy'])
    return state

def shutter_positions(state,time,exposure,samples=9):
    history=list(state['history']);times=np.array([q[0] for q in history]);positions=np.array([q[1] for q in history])
    query=np.linspace(max(times[0],time-exposure),time,samples)
    return np.stack([np.interp(query,times,positions[:,i]) for i in range(3)],axis=1)
