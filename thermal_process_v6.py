"""Resolved MAG electrical cycle + mass-conserving 2D enthalpy field caches.

Model scope: prescribed current/voltage waveform family, empirical CV operating
point, moving Gaussian arc/metal heat sources, temperature-dependent steel cp/k,
latent heat, mass addition, conduction, radiation and convection. No arc plasma
PDE, liquid momentum, Marangoni flow, shielding-gas transport or quality claim.
Sources describe the process topology; waveform values/material data remain
explicit generic assumptions until measured on the actual source/material.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import zipfile
import numpy as np

B=Path(__file__).resolve().parent
SOURCES={
 'miller_transfer':'https://www.millerwelds.com/-/media/miller-electric/files/pdf/resources/mig_handbook.pdf',
 'fronius_pulsed':'https://www.fronius.com/~/downloads/Perfect%20Welding/Training%20Documents/PW_TD_MIG_MAG_EN.pdf',
 'cv_current_wfs':'https://www.twi-global.com/technical-knowledge/faqs/faq-why-is-there-no-amperage-control-on-a-mig-welding-powersource',
 'ccwj_highspeed':'https://sites.ualberta.ca/~ccwj/research/videos.html',
}

def steel_enthalpy(T):
 T=np.asarray(T,float);d=np.clip(T-293.15,0,1720-293.15);h=470*d+.075*d*d
 h+=np.clip(T-1720,0,60)*(470+.15*(1720-293.15))+ .075*np.clip(T-1720,0,60)**2
 h+=270000*np.clip((T-1720)/60,0,1)+760*np.maximum(T-1780,0)
 return h

def _plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.integer,np.floating)):return v.item()
 if isinstance(v,Path):return str(v)
 if isinstance(v,dict):return {k:_plain(w) for k,w in v.items()}
 if isinstance(v,(list,tuple)):return [_plain(w) for w in v]
 return v

class MAGProcess:
 """Prescribed CV short-cycle or pulse cycle with resolved I*V integration."""
 def __init__(self,card=None):
  self.card=dict(card or {})
  c=self.card
  mode=c.get('transfer_mode','short_circuit').lower().replace('-','_')
  self.mode='pulsed' if mode in ('pulsed','pulse','pulsed_mag','gmaw_p') else 'short_circuit'
  self.wire_diameter=float(c.get('wire_diameter_mm',.9))/1000
  self.wfs=float(c.get('wfs_m_min',5.7))/60
  self.voltage=float(c.get('voltage_V',21. if self.mode=='short_circuit' else 24.))
  calibrated=float(c.get('reference_current_A',c.get('current_A_approx',c.get('current_A',160.))))
  reference_wfs=float(c.get('reference_wfs_m_min',5.7))/60
  # CV current is calibrated at the card WFS; changing WFS changes the
  # operating current rather than leaving an unrelated fixed visual slider.
  self.current=calibrated*(self.wfs/max(reference_wfs,1e-8))**.70
  self.frequency=float(c.get('transfer_frequency_Hz',110. if self.mode=='short_circuit' else 95.))
  self.efficiency=float(c.get('efficiency',.78))
  self.retention=float(c.get('metal_retention',.992 if self.mode=='short_circuit' else .998))
  self.travel_speed=float(c.get('simulation_travel_speed_m_s',float(c.get('travel_m_min',.5))/60))
  self.raw_volume_rate=math.pi*(self.wire_diameter/2)**2*self.wfs
  self.volume_rate=self.raw_volume_rate*self.retention
  self.mass_rate=7850*self.volume_rate
  self.cross_section=self.volume_rate/max(self.travel_speed,1e-7)
  # Normalize waveform means to the operating point. Mean(VI) is still NOT
  # product(mean(V),mean(I)), which is exactly why the cycle is resolved.
  phase=(np.arange(8192)+.5)/8192
  ir,vr,_=self._raw(phase)
  self.i_scale=self.current/ir.mean();self.v_scale=self.voltage/vr.mean()
  self.mean_power=float(np.mean(ir*vr)*self.i_scale*self.v_scale)
  self.heat_per_m=self.efficiency*self.mean_power/max(self.travel_speed,1e-7)
  self.drop_volume=self.volume_rate/self.frequency
  self.drop_radius=(3*self.drop_volume/(4*math.pi))**(1/3)
  self.spatter_fraction=1-self.retention
  self.detachment_phase=.245 if self.mode=='short_circuit' else float(c.get('pulse_duty_fraction',.3461538))+.035
  if min(self.wire_diameter,self.wfs,self.frequency,self.voltage,self.current)<=0 or not 0<self.efficiency<=1:
   raise ValueError('Process values must be positive; efficiency must be <=1')
 def _raw(self,phase):
  p=np.asarray(phase)
  if self.mode=='short_circuit':
   short=p<.22
   i=np.where(short, .68+1.05*p/.22,np.where(p<.29,1.73-(p-.22)/.07*.45,1.28-.55*(p-.29)/.71))
   v=np.where(short,.09+.025*p/.22,np.where(p<.29,1.55-(p-.22)/.07*.32,1.23-.18*(p-.29)/.71))
   return i,v,~short
  # One scheduled detachment on falling edge of each pulse; base current
  # maintains an arc. No arbitrary high-rate decorative sparks.
  duty=float(self.card.get('pulse_duty_fraction',.3461538));rise_width=.04
  rise=np.clip(p/rise_width,0,1);fall=np.clip((duty+rise_width-p)/rise_width,0,1)
  pulse=np.minimum(rise,fall)
  base=float(self.card.get('pulse_base_current_A',60));peak=float(self.card.get('pulse_peak_current_A',320))
  return base+(peak-base)*pulse,.79+.46*pulse,np.ones_like(p,dtype=bool)
 def waveform(self,time):
  i,v,arc=self._raw(np.mod(np.asarray(time)*self.frequency,1))
  return i*self.i_scale,v*self.v_scale,arc
 def integrate(self,start,end,substeps=32):
  a=np.asarray(start,float);b=np.asarray(end,float)
  q=(np.arange(substeps)+.5)/substeps
  t=a[...,None]+(b-a)[...,None]*q
  i,v,arc=self.waveform(t)
  return {'energy_J':np.mean(i*v,axis=-1)*(b-a),'arc_energy_J':np.mean(i*v*arc,axis=-1)*(b-a),
          'current_A':np.mean(i,axis=-1),'voltage_V':np.mean(v,axis=-1),'arc_fraction':np.mean(arc,axis=-1)}
 def summary(self):
  return dict(mode=self.mode,current_A=self.current,voltage_V=self.voltage,frequency_Hz=self.frequency,
   mean_resolved_VI_W=self.mean_power,product_mean_V_mean_I_W=self.current*self.voltage,
   efficiency=self.efficiency,heat_input_J_mm=self.heat_per_m/1000,
   wire_volume_mm3_s=self.volume_rate*1e9,wire_mass_g_s=self.mass_rate*1000,
   bead_area_mm2=self.cross_section*1e6,drop_diameter_mm=self.drop_radius*2000,
   spatter_mass_fraction=self.spatter_fraction,scope='prescribed waveform proxy calibrated at the supplied CV operating point',sources=SOURCES)


def _schedule(card,length,speed):
 s=card.get('thermal_schedule')
 if isinstance(s,(str,Path)):
  with np.load(s) as z:
   result={k:np.asarray(z[k],float) for k in ('time_s','progress','power_fraction','wfs_fraction')}
   result['across_m']=np.asarray(z['across_m'],float) if 'across_m' in z else np.zeros_like(result['time_s'])
   return result
 if s:
  result={k:np.asarray(s[k],float) for k in ('time_s','progress','power_fraction','wfs_fraction')}
  result['across_m']=np.asarray(s.get('across_m',np.zeros_like(result['time_s'])),float)
  return result
 start=float(card.get('weld_start_s',0));duration=float(card.get('weld_duration_s',length/speed))
 ignition=float(card.get('ignition_start_s',start));arcend=float(card.get('arc_end_s',start+duration))
 times=np.array([0,max(0,ignition-1e-5),ignition,start,start+duration,arcend,arcend+4.])
 progress=np.array([0,0,0,0,1,1,1.])
 power=np.array([0,0,.15,1,1,0,0.])
 if ignition==start:power[1:4]=[0,1,1]
 # Remove coincident knots while preferring the final value.
 unique=np.unique(times)
 return {k:np.interp(unique,times,v) for k,v in [('time_s',times),('progress',progress),('power_fraction',power),('wfs_fraction',power),('across_m',np.zeros_like(times))]}

def build_field(seam,card=None,cache_dir=None,force=False):
 card=dict(card or {});process=MAGProcess(card)
 seam=np.asarray(seam,float);length=float(np.linalg.norm(np.diff(seam,axis=0),axis=1).sum())
 periodic=bool(card.get('closed_seam',np.linalg.norm(seam[-1]-seam[0])<1e-5))
 schedule=_schedule(card,length,process.travel_speed)
 cool_end=max(float(schedule['time_s'][-1]),float(card.get('arc_end_s',schedule['time_s'][-1]-3))+float(card.get('cooldown_duration_s',50.)))
 if cool_end>schedule['time_s'][-1]+1e-8:
  schedule={k:np.r_[v,cool_end if k=='time_s' else v[-1]] for k,v in schedule.items()}
 keydata=dict(version=6,card=card,length=length,periodic=periodic,schedule=schedule,solver_hash=hashlib.sha256((B/'thermal_enthalpy_v6.cpp').read_bytes()+Path(__file__).read_bytes()).hexdigest())
 key=hashlib.sha256(json.dumps(_plain(keydata),sort_keys=True).encode()).hexdigest()[:18]
 out=Path(cache_dir or B/'thermal_v6');out.mkdir(parents=True,exist_ok=True)
 path=out/('field_'+key+'.npz')
 if path.exists() and not force:
  try:
   with zipfile.ZipFile(path) as archive:
    if archive.testzip() is None:return path
  except (OSError,zipfile.BadZipFile):pass
 libpath=out/'thermal_enthalpy_v6.so'
 src=B/'thermal_enthalpy_v6.cpp'
 if not libpath.exists() or libpath.stat().st_mtime<src.stat().st_mtime:
  subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(libpath)],check=True)
 dx=float(card.get('thermal_grid_m',.0006));dt=float(card.get('thermal_dt_s',.001))
 nx=max(8,int(math.ceil(length/dx))+1)
 if periodic:dx=length/nx
 ny=max(25,int(math.ceil(float(card.get('thermal_domain_width_m',.064))/dx))|1)
 end=float(schedule['time_s'][-1]);steps=int(math.ceil(end/dt))
 times=(np.arange(steps)+.5)*dt
 centers=np.interp(times,schedule['time_s'],schedule['progress'])*length
 across_centers=np.ascontiguousarray(np.interp(times,schedule['time_s'],schedule['across_m']),dtype=np.float64)
 pf=np.interp(times,schedule['time_s'],schedule['power_fraction'])
 wf=np.interp(times,schedule['time_s'],schedule['wfs_fraction'])
 # 16-point quadrature within every thermal millisecond resolves transfer
 # cycles and integrates V*I before the thermal update.
 integral=process.integrate(times-dt/2,times+dt/2,16)
 powers=np.ascontiguousarray(process.efficiency*integral['energy_J']/dt*pf,dtype=np.float64)
 mdots=np.ascontiguousarray(process.mass_rate*wf,dtype=np.float64)
 stride=max(1,round(.05/dt));ns=1+steps//stride+(1 if steps%stride else 0)
 temperatures=np.empty((ns,nx,ny),np.float32);peaks=np.empty_like(temperatures);areas=np.empty((ns,nx),np.float32);moments=np.empty((ns,nx,2),np.float32);ledger=np.empty((ns,8),np.float64)
 fn=ctypes.CDLL(str(libpath)).solve_v6
 ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
 fptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
 fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,ptr,ptr,ptr,ptr,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,fptr,fptr,fptr,fptr,ptr]
 fn.restype=ctypes.c_int
 physical_thickness=float(card.get('physical_plate_thickness_m',card.get('thickness_m',float(card.get('thickness_mm',3))/1000)))
 thickness=float(card.get('thermal_effective_thickness_m',physical_thickness))
 count=fn(nx,ny,dx,thickness,dt,steps,np.ascontiguousarray(centers),across_centers,powers,mdots,float(card.get('source_sigma_x_m',.0022 if process.mode=='pulsed' else .0018)),float(card.get('source_sigma_y_m',.0019 if process.mode=='pulsed' else .0016)),int(periodic),stride,ns,temperatures,peaks,areas,moments,ledger)
 if count!=ns or not np.isfinite(temperatures).all():raise RuntimeError(('Thermal solver failed',count,ns))
 residual=float(np.max(abs(ledger[:,1]-ledger[:,2]-ledger[:,3]))/max(1,ledger[-1,1]))
 if residual>1e-7:raise RuntimeError(('Thermal energy imbalance',residual))
 if temperatures.max()>5000:raise RuntimeError('Thermal field exceeds 5000K: outside reduced-model validity; adjust source parameters')
 params=dict(model_version=6,process=process.summary(),physical_plate_thickness_m=physical_thickness,thermal_effective_thickness_m=thickness,thermal_branch_factor=thickness/physical_thickness,
  source_motion_model='nominal-joint shared grid with resolved transverse weave; integrated transverse wire mass centroid and width',length_m=length,periodic=periodic,dx_m=dx,dt_s=dt,thickness_m=thickness,
  domain_width_m=float(ny*dx),cooling_end_s=float(end),source_schedule_sha256=hashlib.sha256(Path(card['thermal_schedule']).read_bytes()).hexdigest() if isinstance(card.get('thermal_schedule'),(str,Path)) else None,
  solver_sha256=hashlib.sha256((B/'thermal_enthalpy_v6.cpp').read_bytes()).hexdigest(),process_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  solidus_K=1720.,liquidus_K=1780.,latent_J_kg=270000.,rho_kg_m3=7850.,
  source_sigma_x_m=float(card.get('source_sigma_x_m',.0022 if process.mode=='pulsed' else .0018)),source_sigma_y_m=float(card.get('source_sigma_y_m',.0019 if process.mode=='pulsed' else .0016)),
  energy_balance_relative_residual=residual,input_energy_J=float(ledger[-1,1]),deposited_mass_g=float(ledger[-1,6]*1000),
  edge_arc_energy_loss_J=float(ledger[-1,7]),maximum_temperature_K=float(temperatures.max()),peak_liquid_mass_g=float(ledger[:,5].max()*1000),
  model='2D unfolded depth-averaged conduction; temperature-dependent cp/k; enthalpy latent heat; wire mass growth; radiation/convection; no liquid-flow CFD')
 np.savez_compressed(path,temperature=temperatures.astype(np.float16),peak=peaks.astype(np.float16),area_profile=areas,mass_centroid=moments[:,:,0],mass_sigma=moments[:,:,1],ledger=ledger,
   x=np.arange(nx)*dx,y=(np.arange(ny)-(ny-1)/2)*dx,params=json.dumps(params),schedule=json.dumps(_plain(schedule)))
 return path

class ThermalField:
 def __init__(self,path):
  with np.load(path) as z:
   self.T=z['temperature'];self.peak=z['peak'];self.ledger=z['ledger'];self.area_profile=z['area_profile'];self.mass_centroid=z['mass_centroid'];self.mass_sigma=z['mass_sigma'];self.x=z['x'];self.y=z['y'];self.params=json.loads(str(z['params']));self.schedule=json.loads(str(z['schedule']))
  self.times=self.ledger[:,0]
 def area(self,time,along):
  k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
  return np.interp(along,self.x,self.area_profile[k]*(1-w)+self.area_profile[k+1]*w,period=self.params['length_m'] if self.params['periodic'] else None)
 def section(self,time,along):
  k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
  period=self.params['length_m'] if self.params['periodic'] else None
  center=np.interp(along,self.x,self.mass_centroid[k]*(1-w)+self.mass_centroid[k+1]*w,period=period)
  sigma=np.interp(along,self.x,self.mass_sigma[k]*(1-w)+self.mass_sigma[k+1]*w,period=period)
  return self.area(time,along),center,sigma
 def sample(self,time,along,across=0,peak=False):
  a,b=np.broadcast_arrays(np.asarray(along,float),np.asarray(across,float))
  ix=(a-self.x[0])/(self.x[1]-self.x[0]);iy=(b-self.y[0])/(self.y[1]-self.y[0])
  if self.params['periodic']:ix%=len(self.x)
  else:ix=np.clip(ix,0,len(self.x)-1.00001)
  iy=np.clip(iy,0,len(self.y)-1.00001)
  i=np.floor(ix).astype(int);j=np.floor(iy).astype(int);u=ix-i;v=iy-j
  i1=(i+1)%len(self.x) if self.params['periodic'] else np.minimum(i+1,len(self.x)-1)
  k=int(np.clip(np.searchsorted(self.times,time)-1,0,len(self.times)-2));w=float(np.clip((time-self.times[k])/(self.times[k+1]-self.times[k]),0,1))
  data=self.peak if peak else self.T
  def at(k):return data[k,i,j]*(1-u)*(1-v)+data[k,i1,j]*u*(1-v)+data[k,i,j+1]*(1-u)*v+data[k,i1,j+1]*u*v
  return at(k)*(1-w)+at(k+1)*w


def validate(output):
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 seam=np.array([[0,0,0],[.024,0,0]])
 base=dict(wire_diameter_mm=.9,wfs_m_min=5.7,current_A_approx=160,voltage_V=21,travel_m_min=.5,
  weld_start_s=.15,ignition_start_s=0,weld_duration_s=2.88,arc_end_s=3.33,thickness_m=.003)
 reports=[]
 for label,change in [('short_circuit',{}),('pulsed',dict(transfer_mode='pulsed',voltage_V=23,current_A_approx=150,transfer_frequency_Hz=150)),('low_energy',dict(reference_current_A=100,voltage_V=17)),('higher_feed',dict(wfs_m_min=7.2,reference_wfs_m_min=5.7))]:
  card=dict(base,**change);p=MAGProcess(card);path=build_field(seam,card,output)
  f=ThermalField(path);reports.append(dict(label=label,path=str(path),**f.params))
 # Explicit tests distinguish physical changes from a reskinned effect.
 assert reports[1]['process']['mean_resolved_VI_W']>reports[0]['process']['mean_resolved_VI_W']
 assert reports[2]['maximum_temperature_K']<reports[0]['maximum_temperature_K']
 assert reports[3]['deposited_mass_g']>reports[0]['deposited_mass_g']*1.2
 assert all(r['energy_balance_relative_residual']<1e-7 for r in reports)
 f=ThermalField(reports[0]['path']);cool=f.ledger[f.ledger[:,0]>3.34]
 assert np.all(np.diff(cool[:,3])<0),'stored energy must fall after arc shutdown'
 waveform=MAGProcess(base);s=waveform.summary();assert abs(s['mean_resolved_VI_W']-s['product_mean_V_mean_I_W'])>20
 expected=waveform.mass_rate*np.trapz(np.interp(f.ledger[:,0],np.array(f.schedule['time_s']),np.array(f.schedule['wfs_fraction'])),f.ledger[:,0])
 actual=f.ledger[-1,6];assert abs(actual-expected)/actual<.005
 result=dict(cases=reports,cooldown_energy_monotonic=True,mass_integral_relative_error=float(abs(actual-expected)/actual),
  note='Numerical balance and parameter-sensitivity tests. Not experimental validation, measured WPS qualification or CFD validation.',sources=SOURCES)
 (output/'validation.json').write_text(json.dumps(result,indent=2))
 print(json.dumps({r['label']:{'Tmax_K':r['maximum_temperature_K'],'liquid_g':r['peak_liquid_mass_g'],'mass_g':r['deposited_mass_g'],'J_mm':r['process']['heat_input_J_mm']} for r in reports},indent=2))
 return result

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--validate',action='store_true');parser.add_argument('--output',type=Path,default=B/'thermal_v6'/'validation');args=parser.parse_args()
 if args.validate:validate(args.output)
