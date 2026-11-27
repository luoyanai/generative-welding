"""Constraint-guided parametric generation of weldable assemblies and semantic weld paths."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np,trimesh
parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=20261028);parser.add_argument('--variants',type=int,default=4);parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);args=parser.parse_args();B=args.output.resolve();B.mkdir(parents=True,exist_ok=True);OUT=B/'parts';OUT.mkdir(exist_ok=True);rng=np.random.default_rng(args.seed)
FAMILIES=[('butt_coupon','平板对接'),('lap_joint','搭接板'),('tee_joint','T形接头'),('corner_bracket','L形支架'),('u_channel','槽形构件'),('cross_stiffener','交叉加强筋'),('stiffened_panel','多筋加强板'),('grid_frame','格栅框架'),('box_corner','箱体角部'),('pipe_flange','管板连接')]
LINCOLN='https://ch-delivery.lincolnelectric.com/api/public/content/3966f03d7d874608a20d73baf0795626?v=f6ebcd4e'
MILLER='https://www.millerwelds.com/en-us/resources/knowledge-hub/mig-welding/how-to/mig-welding-tips-and-techniques-for-beginners'
# Four selected reference conditions, not a qualified WPS. Guide printed page 67.
PROFILES={3:dict(wire_diameter_mm=.9,wfs_m_min=5.7,current_A_approx=160,voltage_V=21,travel_m_min=.50),4:dict(wire_diameter_mm=1.1,wfs_m_min=3.2,current_A_approx=145,voltage_V=19,travel_m_min=.45),5:dict(wire_diameter_mm=1.1,wfs_m_min=3.8,current_A_approx=165,voltage_V=20,travel_m_min=.38),6:dict(wire_diameter_mm=1.1,wfs_m_min=5.,current_A_approx=200,voltage_V=21,travel_m_min=.33)}
manifest=[]
for fi,(family,label) in enumerate(FAMILIES):
 for variant in range(args.variants):
  ident=f'{family}_{variant:02}';folder=OUT/ident;folder.mkdir(exist_ok=True);t_mm=3+variant%4;t=t_mm/1000;w=round(rng.uniform(.24,.36),3);l=round(rng.uniform(.20,.32),3);h=round(rng.uniform(.085,.17),3);parts=[]
  def box(name,size,center):
   mesh=trimesh.creation.box(size);mesh.apply_translation(center);parts.append((name,mesh))
  def ring(name,ri,ro,height,z):
   mesh=trimesh.creation.annulus(ri,ro,height,sections=96);mesh.apply_translation([0,0,z]);parts.append((name,mesh))
  def line(a,c,n):return np.linspace(a,c,max(21,int(np.linalg.norm(np.array(c)-a)/.0025))),np.broadcast_to(n,(max(21,int(np.linalg.norm(np.array(c)-a)/.0025)),3)).copy()
  typ='horizontal_fillet';kind='line';note='one selected accessible weld per generated assembly';references=[]
  if family=='butt_coupon':
   t_mm=3+variant%2;t=t_mm/1000;gap=.001;box('left_plate',[w/2-gap/2,l,t],[-w/4-gap/4,0,t/2]);box('right_plate',[w/2-gap/2,l,t],[w/4+gap/4,0,t/2]);p,away=line([0,-l/2+.015,t],[0,l/2-.015,t],[0,-np.sin(np.deg2rad(10)),np.cos(np.deg2rad(10))]);typ='flat_square_butt';root_gap=gap
  elif family=='lap_joint':
   box('lower_plate',[w,l,t],[0,0,t/2]);box('overlap_plate',[w*.60,l,t],[w*.16,0,t*1.5]);x=w*.16-w*.30;p,away=line([x,-l/2+.015,t],[x,l/2-.015,t],[-np.sin(np.deg2rad(25)),0,np.cos(np.deg2rad(25))]);typ='horizontal_lap';root_gap=0
  elif family in ['tee_joint','corner_bracket','u_channel','cross_stiffener','stiffened_panel','box_corner']:
   box('base_plate',[w,l,t],[0,0,t/2]);x=-w*.17 if family not in ['corner_bracket','u_channel','box_corner'] else -w*.30
   box('main_web',[t,l*.86,h],[x+t/2,0,t+h/2]);p,away=line([x,-l*.43+.015,t],[x,l*.43-.015,t],[-2**-.5,0,2**-.5]);root_gap=0
   if family in ['cross_stiffener','box_corner']:box('transverse_web',[w*.65,t,h*.90],[x+w*.325+t,0 if family=='cross_stiffener' else l*.43-t/2,t+h*.45])
   if family=='u_channel':box('opposite_web',[t,l*.86,h],[w*.30,0,t+h/2])
   if family=='stiffened_panel':
    for k,yy in enumerate(np.linspace(-l*.32,l*.32,3)):box(f'rib_{k}',[w*.60,t,h*.70],[x+w*.30+t/2,yy,t+h*.35])
   references=[4,5] if family in ['tee_joint','corner_bracket'] else ([6] if family=='u_channel' else [1,7])
  elif family=='grid_frame':
   h=round(rng.uniform(.036,.062),3)
   for side in [-1,1]:box(f'side_{side}',[t,l,h],[side*(w/2-t/2),0,h/2]);box(f'end_{side}',[w-2*t,t,h],[0,side*(l/2-t/2),h/2])
   for k,y in enumerate(np.linspace(-l*.3,l*.3,3)):box(f'crossbar_{k}',[w-2*t,t,h],[0,y,h/2])
   box('center_stringer',[t,l-2*t,h*.75],[0,0,h*.375]);p,away=line([-w/2+t,-l/2,h-.004],[-w/2+t,-l/2,.004],[-.683,-.683,.259]);typ='vertical_down_corner';root_gap=0;references=[2,3]
  elif family=='pipe_flange':
   ro=round(rng.uniform(.042,.065),3);ring('flange',ro-t,ro+.045,t,t/2);ring('pipe',ro-t,ro,h,t+h/2);theta=np.linspace(np.deg2rad(135),np.deg2rad(225),65);p=np.c_[ro*np.cos(theta),ro*np.sin(theta),np.full(len(theta),t)];away=np.c_[np.cos(theta)/np.sqrt(2),np.sin(theta)/np.sqrt(2),np.full(len(theta),1/np.sqrt(2))];kind='circular_arc';root_gap=0;references=[8];note='accessible 90-degree sector of a circumferential fillet; remaining sectors require another setup/positioner'
  away/=np.linalg.norm(away,axis=1)[:,None]
  profile=dict(PROFILES[t_mm]);profile.update({'process':'GMAW-S / MAG short-circuit transfer','base_material':'carbon/low-alloy steel generic simulation class; grade not certified','polarity':'DCEP','shielding_gas':'100% CO2','gas_flow_L_min_reference':[12,17],'ctwd_mm_reference':13,'status':'manufacturer-guideline-derived simulation process card, NOT a qualified WPS','source_url':LINCOLN,'source_printed_page':67,'joint_class':typ,'work_angle_reference_deg':90 if family=='butt_coupon' else (65 if family=='lap_joint' else 45),'travel_angle_reference_deg':10,'torch_angle_source':MILLER,'ctwd_application':'reference only; supplied CAD contact-tip location is uncalibrated','sim_tcp_standoff_mm':6,'preheat_interpass':'not assigned; requires certified material, restraint and qualified procedure','qualification':'pending material verification, coupon welding, inspection and process qualification'})
  if typ=='vertical_down_corner':profile['travel_m_min']=.50 if t_mm in [3,4] else .43;profile['geometry_adaptation']='outside corner; vertical-down chart conditions are a simulation prior, not qualified for this joint'
  if family=='pipe_flange' and variant==0:profile['sim_tcp_standoff_mm']=9
  profile['simulation_travel_speed_m_s']=profile['travel_m_min']/60
  combined=trimesh.util.concatenate([mesh for _,mesh in parts]);combined.export(folder/'assembly.ply');combined.export(folder/'assembly.stl');arrays={}
  for i,(name,mesh) in enumerate(parts):arrays[f'v{i}']=mesh.vertices.astype(np.float32);arrays[f'f{i}']=mesh.faces.astype(np.int32)
  np.savez_compressed(folder/'geometry.npz',**arrays);np.savez(folder/'seam.npz',points=p,outward=away)
  valid=all(mesh.is_watertight and mesh.volume>0 for _,mesh in parts)
  if not valid:raise RuntimeError(ident+' has invalid solid components')
  # Geometric seam provenance: sampled weld locus is within 0.2 mm of assembly surfaces.
  _,distance,_=trimesh.proximity.closest_point_naive(combined,p);maximum=float(distance.max())
  if maximum>.0006:raise RuntimeError((ident,'seam not on joint',maximum))
  entry={'id':ident,'family':family,'label_zh':label,'variant':variant,'split':'heldout' if variant%4==3 else 'train','generator':'engineering-grammar constrained procedural generation, not a learned text-to-3D model','seed':args.seed,'dimensions_m':{'width':w,'length':l,'height':h,'thickness':t},'root_gap_m':root_gap,'component_names':[name for name,_ in parts],'components':len(parts),'closed_components':valid,'mesh_volume_m3':float(combined.volume),'seam_surface_max_distance_m':maximum,'seam_kind':kind,'seam_length_m':float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),'seam_scope':note,'reference_photo_folders':references,'process_card':profile,'robot_planning_status':'pending','thermal_process_validation':False};(folder/'part.json').write_text(json.dumps(entry,indent=2,ensure_ascii=False));manifest.append(entry)
(B/'catalog.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False));print('GENERATED',len(manifest),'assemblies',len(FAMILIES),'families',flush=True)
