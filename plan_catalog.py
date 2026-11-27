"""Find continuous collision-checked joint trajectories for generated weld tasks."""
from project_paths import WELDING_CELL_ROOT
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from concurrent.futures import ProcessPoolExecutor,as_completed
B=Path(__file__).resolve().parent;sys.path.insert(0,str(WELDING_CELL_ROOT))
from iimt_kinematics import IIMT5
import mplib
from mplib.collision_detection import fcl

def plan_one(ident):
 d=B/'parts'/ident
 cfg=json.loads((d/'part.json').read_text());h=hashlib.sha256()
 for name in ['geometry.npz','seam.npz']:h.update((d/name).read_bytes())
 h.update(json.dumps([cfg['process_card']['sim_tcp_standoff_mm'],cfg['process_card']['simulation_travel_speed_m_s']]).encode());fingerprint=h.hexdigest()
 if (d/'trajectory.npz').exists() and cfg.get('planning',{}).get('input_sha256')==fingerprint:return ident,'cached'
 seam=np.load(d/'seam.npz');metal=seam['points'];away=seam['outward'];kin=IIMT5();tool=np.array(json.loads((WELDING_CELL_ROOT / 'robot/tool_report.json').read_text())['flange_to_tcp']);rng=np.random.default_rng(531+sum(ident.encode()));speed=cfg['process_card']['simulation_travel_speed_m_s'];length=cfg['seam_length_m'];weldtime=length/speed
 tangent=np.gradient(metal,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None];rots=[]
 for z,x in zip(-away,tangent):x=x-z*np.dot(x,z);x/=np.linalg.norm(x);y=np.cross(z,x);rots.append(np.stack([x,y,z],axis=1))
 rots=np.array(rots);tcp=metal+away*(cfg['process_card']['sim_tcp_standoff_mm']/1000);lift=np.array([0,0,.09]);pre=np.linspace(tcp[0]+lift,tcp[0],25,endpoint=False);post=np.linspace(tcp[-1],tcp[-1]+lift,25);pos=np.r_[pre,tcp,post[1:]];r=np.concatenate([np.repeat(rots[:1],len(pre),0),rots,np.repeat(rots[-1:],len(post)-1,0)]);times=np.r_[np.linspace(0,2.5,len(pre),endpoint=False),2.5+np.linspace(0,weldtime,len(tcp)),2.5+weldtime+np.linspace(0,2.5,len(post))[1:]];arc=np.r_[np.zeros(len(pre),bool),np.ones(len(tcp),bool),np.zeros(len(post)-1,bool)]
 mesh=fcl.load_mesh_as_BVH(str(d/'assembly.ply'),np.ones(3));old=np.load(WELDING_CELL_ROOT / 'demo/trajectory.npz')['q'][0];failures={};found=False
 for basexy in [[-.5,0],[-.5,-.28],[-.5,.28],[-.62,0]]:
  base=np.array([*basexy,.018]);T=np.eye(4);T[:3,3]=-base;objects=[fcl.FCLObject('workpiece',mplib.Pose(T),[fcl.CollisionObject(mesh)],[mplib.Pose()])];T=np.eye(4);T[:3,3]=np.array([0,0,-.045])-base;objects.append(fcl.FCLObject('table',mplib.Pose(T),[fcl.CollisionObject(fcl.Box(1.8,1.6,.09))],[mplib.Pose()]))
  planner=mplib.Planner(urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),move_group='welding_tcp',objects=objects)
  for roll in [0,np.pi,-np.pi/2,np.pi/2]:
   rotations=r@Rotation.from_euler('z',roll).as_matrix();target=np.eye(4);target[:3,:3]=rotations[0];target[:3,3]=pos[0]-base
   seeds=[old,np.array([.2,-1.2,1.4,-1.1,1.,.3])]+[rng.uniform(np.maximum(kin.lower,-2.8),np.minimum(kin.upper,2.8)) for _ in range(15)]
   for seed in seeds:
    q,ep,er=kin.ik(target,seed,tool)
    if ep>1e-4 or er>1e-3:continue
    if planner.check_for_self_collision(q)+planner.check_for_env_collision(q):continue
    qs=[];errors=[];ok=True
    for xyz,R in zip(pos,rotations):
     target[:3,3]=xyz-base;target[:3,:3]=R;qn,ep,er=kin.ik(target,q,tool)
     if ep>1e-4 or er>1e-3 or (qs and np.max(abs(qn-q))>.25):ok=False;break
     col=planner.check_for_self_collision(qn)+planner.check_for_env_collision(qn)
     if col:
      key=str([(c.link_name1,c.link_name2) for c in col]);failures[key]=failures.get(key,0)+1;ok=False;break
     qs.append(qn);errors.append(ep);q=qn
    if ok:
     qs=np.array(qs);dq=np.diff(qs,axis=0)/np.diff(times)[:,None]
     if np.any(np.max(abs(dq),axis=0)>kin.velocity):continue
     if any(planner.check_for_self_collision(x)+planner.check_for_env_collision(x) for x in (qs[1:]+qs[:-1])/2):continue
     found=True;break
   if found:break
  if found:break
 if not found:
  (d/'planning_failure.json').write_text(json.dumps(failures,indent=2));return ident,'NO_BRANCH'
 # Jacobian pseudoinverses supply a local Cartesian-to-joint reference for training diagnostics.
 jac=[]
 for q in qs:
  f=kin.fk(q,tool);cols=[]
  for j in range(6):qp=q.copy();qp[j]+=1e-5;g=kin.fk(qp,tool);cols.append((g[:3,3]-f[:3,3])/1e-5)
  jac.append(np.stack(cols,axis=1))
 np.savez(d/'trajectory.npz',q=qs,time=times,tcp=pos,rotation=rotations,arc=arc,base_position=base,metal=metal,outward=away,jacobian=np.array(jac),weld_start=2.5,weld_end=2.5+weldtime)
 cfg['robot_planning_status']='sampled collision checks passed';cfg['planning']={'input_sha256':fingerprint,'samples':len(qs),'checked_configurations':2*len(qs)-1,'max_ik_position_error_m':max(errors),'max_joint_velocity_rad_s':np.max(abs(dq),axis=0).tolist(),'robot_base_m':base.tolist(),'torch_roll_rad':roll,'weld_duration_s':weldtime,'collision_geometry':'full user robot and torch + generated solid assembly + table proxy','continuous_collision_proof':False};(d/'part.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2));return ident,'PLANNED'
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();catalog=json.loads((B/'catalog.json').read_text())
 with ProcessPoolExecutor(args.workers) as pool:
  tasks=[pool.submit(plan_one,c['id']) for c in catalog]
  for task in as_completed(tasks):print(*task.result(),flush=True)
 rows=[json.loads((B/'parts'/c['id']/'part.json').read_text()) for c in catalog];(B/'catalog.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));print('PLANNED TOTAL',sum((B/'parts'/c['id']/'trajectory.npz').exists() for c in rows),flush=True)
