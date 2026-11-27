"""Check recorded physical joint states against full planning collision meshes."""
from project_paths import WELDING_CELL_ROOT
from pathlib import Path
import json,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
import mplib
from mplib.collision_detection import fcl
B=Path(__file__).resolve().parent

def check(ident):
 d=dict(np.load(B/'parts'/ident/'trajectory.npz'));base=d['base_position'];T=np.eye(4);T[:3,3]=-base;mesh=fcl.load_mesh_as_BVH(str(B/'parts'/ident/'assembly.ply'),np.ones(3));objects=[fcl.FCLObject('workpiece',mplib.Pose(T),[fcl.CollisionObject(mesh)],[mplib.Pose()])];T=np.eye(4);T[:3,3]=np.array([0,0,-.045])-base;objects.append(fcl.FCLObject('table',mplib.Pose(T),[fcl.CollisionObject(fcl.Box(1.8,1.6,.09))],[mplib.Pose()]));planner=mplib.Planner(urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),move_group='welding_tcp',objects=objects);tr=np.load(B/'training_release/evaluation_traces.npz');i=list(tr['part_ids']).index(ident);modes={}
 for mode in ['nominal','expert','learned']:
  q=tr[mode+'_q'][:,i];collisions=[]
  for k,state in enumerate(q):
   col=planner.check_for_self_collision(state)+planner.check_for_env_collision(state)
   if col:collisions.append({'frame':k,'pairs':[(c.link_name1,c.link_name2) for c in col]})
  modes[mode]={'checked_states':len(q),'colliding_states':len(collisions),'collisions':collisions}
 return {'part':ident,'results':modes}
if __name__=='__main__':
 ids=[r['id'] for r in json.loads((B/'catalog.json').read_text())];results=[]
 with ProcessPoolExecutor(4) as pool:
  for future in as_completed([pool.submit(check,i) for i in ids]):
   row=future.result();results.append(row);print(row['part'],{k:v['colliding_states'] for k,v in row['results'].items()},flush=True)
 (B/'training_release/rollout_collision_check.json').write_text(json.dumps({'scope':'sampled recorded joint states against full user robot/torch meshes, workpiece and table; not a continuous collision proof','results':sorted(results,key=lambda r:r['part'])},indent=2))
