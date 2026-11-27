"""Multi-assembly learning in Isaac PhysX; joint drives only, no per-step state teleporting."""
from project_paths import WELDING_CELL_ROOT
from pathlib import Path
import sys,argparse,json,time
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--bc',type=int,default=32);parser.add_argument('--ppo',type=int,default=48);parser.add_argument('--steps',type=int,default=24);parser.add_argument('--pilot',action='store_true');parser.add_argument('--gui',action='store_true');parser.add_argument('--resume',type=str);parser.add_argument('--output',default='training');parser.add_argument('--hold',action='store_true');parser.add_argument('--record',action='store_true');args=parser.parse_args()
import isaacsim
from isaacsim import SimulationApp
app=SimulationApp({'headless':not args.gui,'width':1600 if args.gui else 640,'height':1000 if args.gui else 480})
import torch
from pxr import UsdGeom,Usd,UsdPhysics,Gf,PhysxSchema
import omni.usd
from omni.isaac.core import World
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.types import ArticulationAction
from control import Policy,observation,expert,fk_batch,CORRECTION_STEP,CORRECTION_LIMIT
B=Path(__file__).resolve().parent;O=B/args.output;O.mkdir(exist_ok=True);sys.path.insert(0,str(WELDING_CELL_ROOT));from iimt_kinematics import IIMT5
kin=IIMT5();origins=np.stack([j['origin'] for j in kin.joints]);axes=np.stack([j['axis'] for j in kin.joints]);tool=np.array(json.loads((WELDING_CELL_ROOT / 'robot/tool_report.json').read_text())['flange_to_tcp']);rows=json.loads((B/'catalog.json').read_text());rows=[r for r in rows if (B/'parts'/r['id']/'trajectory.npz').exists()]
if args.pilot:rows=[r for r in rows if r['variant']==0]
torch.set_num_threads(4);torch.manual_seed(17);rng=np.random.default_rng(17);N=len(rows);world=World(stage_units_in_meters=1,physics_dt=1/120,rendering_dt=1/30);stage=omni.usd.get_context().get_stage();robots=[];data=[];offsets=[]
for i,cfg in enumerate(rows):
 path=f'/World/Cells/Cell{i:02}';off=np.array([(i%8)*2.8,(i//8)*2.8,0.]);offsets.append(off);d=dict(np.load(B/'parts'/cfg['id']/'trajectory.npz'));d['qdot']=np.gradient(d['q'],d['time'],axis=0);data.append(d);asset=add_reference_to_stage(str(B/'parts'/cfg['id']/'assembly.usdc'),path+'/Part');UsdGeom.Xformable(asset).AddTranslateOp().Set(Gf.Vec3d(*off));UsdGeom.Imageable(stage.GetPrimAtPath(path+'/Part/Seams')).MakeInvisible();add_reference_to_stage(str(B/'robot/iimt5_torch.usd'),path+'/Robot');robots.append(world.scene.add(Articulation(path+'/Robot',name=f'robot_{i}')))
 table=UsdGeom.Cube.Define(stage,path+'/Table');table.CreateSizeAttr(1);xf=UsdGeom.Xformable(table);xf.AddTranslateOp().Set(Gf.Vec3d(*(off+[0,0,-.045])));xf.AddScaleOp().Set(Gf.Vec3f(1.8,1.6,.09));UsdPhysics.CollisionAPI.Apply(table.GetPrim());table.CreateVisibilityAttr('inherited' if args.gui else 'invisible');table.CreateDisplayColorAttr([(0.20,0.23,0.27)])
for prim in stage.Traverse():
 if prim.HasAPI(UsdPhysics.CollisionAPI):
  contact=PhysxSchema.PhysxCollisionAPI.Apply(prim);contact.CreateContactOffsetAttr(.001);contact.CreateRestOffsetAttr(0.)
if args.gui:
 from pxr import UsdLux
 from omni.isaac.core.utils.viewports import set_camera_view
 import omni.ui as ui
 UsdLux.DomeLight.Define(stage,'/World/TrainingDome').CreateIntensityAttr(900)
 light=UsdLux.DistantLight.Define(stage,'/World/TrainingKey');light.CreateIntensityAttr(1800);UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-35,-25,20))
 from workcell_visuals import setup
 setup(stage,[-.5,0,.018])
 set_camera_view(eye=np.array([-1.15,-1.3,.95]),target=np.array([-.18,0,.25]))
 status_window=ui.Window('LIVE PHYSX TRAINING',width=540,height=180,position_x=35,position_y=70)
 with status_window.frame:
  with ui.VStack(spacing=8):
   status_label=ui.Label('INITIALIZING PHYSX...',word_wrap=True)
   metric_label=ui.Label('Measured joint states / physical drives',word_wrap=True)
   scope_label=ui.Label('30 training assemblies + 10 held-out assemblies\nMotion tracking only; no thermal welding model',word_wrap=True)
recorder=None
if args.record:
 from training_film import TrainingFilm
 recorder=TrainingFilm(world,stage,rows,offsets,args.steps*(args.bc+args.ppo),B/'visuals'/'release')
world.reset();offsets=np.array(offsets);bases=np.array([d['base_position'] for d in data]);controllers=[]
for i,robot in enumerate(robots):
 robot.set_world_pose(position=offsets[i]+bases[i],orientation=np.array([1.,0,0,0]));robot.set_default_state(position=offsets[i]+bases[i],orientation=np.array([1.,0,0,0]));controller=robot.get_articulation_controller();controller.set_gains(kps=np.full(6,16000.),kds=np.full(6,550.));controllers.append(controller)
class Environment:
 def __init__(self):
  self.clock=np.zeros(N);self.age=np.zeros(N,int);self.correction=np.zeros((N,6));self.bias=np.zeros((N,6));self.targets=np.zeros((N,6));self.vel_targets=np.zeros((N,6));self.goal=np.zeros((N,3));self.rng=np.random.default_rng(17);self.ids=np.arange(N)
 def reference(self):
  for i,d in enumerate(data):
   self.targets[i]=[np.interp(self.clock[i],d['time'],d['q'][:,j]) for j in range(6)];self.vel_targets[i]=[np.interp(self.clock[i],d['time'],d['qdot'][:,j]) for j in range(6)];self.goal[i]=[np.interp(self.clock[i],d['time'],d['tcp'][:,j]) for j in range(3)]
 def states(self):return np.stack([r.get_joint_positions() for r in robots]),np.stack([r.get_joint_velocities() for r in robots])
 def obs(self,noise=True):
  q,v=self.states()
  if noise:q=q+self.rng.normal(0,.00015,q.shape)
  return observation(q,v,self.targets,self.vel_targets,self.correction)
 def reset(self,ids=None,seed=None):
  ids=self.ids if ids is None else np.asarray(ids)
  if seed is not None:self.rng=np.random.default_rng(seed)
  for i in ids:
   d=data[i];self.clock[i]=self.rng.uniform(float(d['weld_start']),max(float(d['weld_start'])+.001,float(d['weld_end'])-2.7));self.age[i]=0;self.correction[i]=0;self.bias[i]=self.rng.uniform(-.004,.004,6)
  self.reference()
  for i in ids:robots[i].set_joint_positions(self.targets[i]);robots[i].set_joint_velocities(self.vel_targets[i]);robots[i].apply_action(ArticulationAction(joint_positions=self.targets[i],joint_velocities=self.vel_targets[i]))
  for _ in range(8):world.step(render=False)
  return self.obs()
 def step(self,actions,auto_reset=True):
  self.correction=np.clip(self.correction+CORRECTION_STEP*np.asarray(actions),-CORRECTION_LIMIT,CORRECTION_LIMIT);self.clock+=1/30;self.age+=1
  for i,d in enumerate(data):self.clock[i]=min(self.clock[i],float(d['weld_end'])-.01)
  self.reference()
  for i in range(N):robots[i].apply_action(ArticulationAction(joint_positions=self.targets[i]+self.correction[i]+self.bias[i],joint_velocities=self.vel_targets[i]))
  for substep in range(4):world.step(render=args.gui and not args.record and substep==3)
  q,v=self.states();pose=fk_batch(q,origins,axes,tool);tcp=pose[:,:3,3]+bases;err=np.linalg.norm(tcp-self.goal,axis=1);reward=np.exp(-err/.004)-err/.025-.006*np.mean(np.asarray(actions)**2,axis=1);terminal=self.obs();failure=(err>.035)|(tcp[:,2]<.0005);done=(self.age>=75)|failure;self.last={'error':err,'q':q,'tcp':tcp,'target':self.goal.copy(),'failure':failure,'clock':self.clock.copy()}
  if recorder is not None and recorder.enabled:recorder.record(self.last)
  obs=terminal
  if auto_reset and done.any():obs=self.reset(np.flatnonzero(done))
  return obs,reward.astype(np.float32),done,failure,terminal
E=Environment();train_ids=np.array([i for i,r in enumerate(rows) if r['split']=='train']);policy=Policy();
if args.resume:policy.load_state_dict(torch.load(args.resume,map_location='cpu')['model'])
optimizer=torch.optim.Adam(policy.parameters(),lr=4e-4);obs=E.reset(seed=17);history=[];started=time.perf_counter();best_score=-1e9;best_state=None
if recorder is not None:recorder.initialize()
print('PHYSX_TRAINING_READY',N,'assemblies;',len(train_ids),'train;',N-len(train_ids),'held-out',flush=True)
for iteration in range(args.bc+args.ppo):
 phase='imitation' if iteration<args.bc else 'ppo'
 if args.gui:status_window.visible=True;status_label.text=f'RUNNING: {phase.upper()} | iteration {iteration+1}/{args.bc+args.ppo}';metric_label.text=f'30 Hz control / 120 Hz PhysX | trained transitions: {iteration*args.steps*len(train_ids):,}'
 store={k:[] for k in ['obs','act','logp','value','reward','done','failure','nextvalue','expert']};errors=[]
 for _ in range(args.steps):
  x=torch.from_numpy(obs[train_ids]);teacher=expert(x).detach()
  with torch.no_grad():
   if phase=='imitation':a=teacher;lp=torch.zeros(len(train_ids));value=policy.critic(x).squeeze(-1)
   else:a,lp,value=policy.sample(x)
  actions=np.zeros((N,6));actions[train_ids]=a.numpy();new,reward,done,failure,terminal=E.step(actions)
  with torch.no_grad():nv=policy.critic(torch.from_numpy(terminal[train_ids])).squeeze(-1)
  for k,v in [('obs',x),('act',a),('logp',lp),('value',value),('reward',torch.from_numpy(reward[train_ids])),('done',torch.from_numpy(done[train_ids])),('failure',torch.from_numpy(failure[train_ids])),('nextvalue',nv),('expert',teacher)]:store[k].append(v)
  errors.append(float(E.last['error'][train_ids].mean()));obs=new
 batch={k:torch.stack(v).detach() for k,v in store.items()};xb=batch['obs'].reshape(-1,30);teacher=batch['expert'].reshape(-1,6)
 if phase=='imitation':
  for _ in range(10):
   pred=policy.deterministic(xb);loss=(pred-teacher).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1);optimizer.step()
 else:
  adv=torch.zeros_like(batch['reward']);running=torch.zeros(len(train_ids))
  for j in reversed(range(args.steps)):
   delta=batch['reward'][j]+.99*batch['nextvalue'][j]*(~batch['failure'][j])-batch['value'][j];running=delta+.99*.95*(~batch['done'][j])*running;adv[j]=running
  ret=(adv+batch['value']).reshape(-1);adv=adv.reshape(-1);adv=(adv-adv.mean())/(adv.std()+1e-8);ab=batch['act'].reshape(-1,6);old=batch['logp'].reshape(-1)
  for _ in range(4):
   for ids in torch.randperm(len(xb)).split(max(64,len(xb)//4)):
    lp,value=policy.evaluate(xb[ids],ab[ids]);ratio=(lp-old[ids]).exp();surrogate=torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]);bc=(policy.deterministic(xb[ids])-teacher[ids]).square().mean();loss=-surrogate.mean()+.4*(value-ret[ids]).square().mean()+.4*bc;optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.7);optimizer.step()
 row={'iteration':iteration,'phase':phase,'mean_tcp_error_m':float(np.mean(errors)),'mean_reward':float(batch['reward'].mean()),'loss':float(loss.detach()),'transitions':(iteration+1)*args.steps*len(train_ids),'elapsed_s':time.perf_counter()-started};history.append(row);
 if args.gui:metric_label.text=f"Measured mean TCP error: {row['mean_tcp_error_m']*1000:.2f} mm | transitions: {row['transitions']:,}"
 print('LEARNING',json.dumps(row),flush=True);torch.save({'model':policy.state_dict(),'obs_dim':30,'act_dim':6,'train_parts':[rows[i]['id'] for i in train_ids],'controller':'incremental joint residual over planned reference; PhysX drives only','seed':17},O/('pilot_policy.pt' if args.pilot else 'policy.pt'));(O/('pilot_history.json' if args.pilot else 'history.json')).write_text(json.dumps(history,indent=2))
if recorder is not None:recorder.close()
# Paired evaluation on exactly the same physical perturbations for all controllers.
eval_rows=[];traces={}
for mode in ['nominal','expert','learned']:
 if args.gui:status_label.text='EVALUATING: '+mode.upper()+' / identical perturbations'
 obs=E.reset(seed=9041);err=[];actual_q=[];actual_tcp=[];targets=[];usd_discrepancies=[];fail=[]
 for frame in range(75):
  with torch.no_grad():a=policy.deterministic(torch.from_numpy(obs)).numpy() if mode=='learned' else (expert(torch.from_numpy(obs)).numpy() if mode=='expert' else np.zeros((N,6)))
  obs,_,_,_,_=E.step(a,auto_reset=False);err.append(E.last['error'].copy());actual_q.append(E.last['q'].copy());actual_tcp.append(E.last['tcp'].copy());targets.append(E.last['target'].copy());fail.append(E.last['failure'].copy())
  if frame%15==0:
   for i in range(N):
    prim=stage.GetPrimAtPath(f'/World/Cells/Cell{i:02}/Robot/welding_tcp');pose=np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T;usd_discrepancies.append(float(np.linalg.norm(pose[:3,3]-offsets[i]-E.last['tcp'][i])))
 err=np.array(err);traces[mode+'_q']=np.array(actual_q);traces[mode+'_tcp']=np.array(actual_tcp);traces[mode+'_target']=np.array(targets)
 for i,cfg in enumerate(rows):eval_rows.append({'part':cfg['id'],'family':cfg['family'],'split':cfg['split'],'controller':mode,'rms_tcp_error_mm':float(np.sqrt(np.mean(err[:,i]**2))*1000),'steady_rms_tcp_error_mm':float(np.sqrt(np.mean(err[30:,i]**2))*1000),'maximum_tcp_error_mm':float(err[:,i].max()*1000),'failure_steps':int(np.array(fail)[:,i].sum())})
 print('EVALUATION',mode,'RMS mm',float(np.sqrt(np.mean(err**2))*1000),'USD/FK discrepancy',max(usd_discrepancies),flush=True)
 if max(usd_discrepancies)>.0001:raise RuntimeError('Physical TCP pose disagrees with joint-state kinematics')
traces['part_ids']=np.array([r['id'] for r in rows]);traces['bias']=E.bias;np.savez_compressed(O/('pilot_traces.npz' if args.pilot else 'evaluation_traces.npz'),**traces)
report={'training_environment':'Isaac Sim 4.0 / PhysX, supplied IIMT5 + supplied torch + generated solid collision meshes','state_teleportation':'episode initialization only; all rollout motion uses joint position/velocity drives','learning':'teacher-guided imitation followed by clipped PPO with teacher regularization','training_transitions':len(train_ids)*args.steps*(args.bc+args.ppo),'train_parts':len(train_ids),'heldout_parts':N-len(train_ids),'domain_randomization':'constant unknown joint command bias +/-0.004 rad per episode, 0.00015 rad measurement noise, random weld phase','evaluated_seconds_per_part_per_controller':2.5,'process_physics':'no thermal, metallurgical or weld-quality model; learning is motion tracking only','results':eval_rows};(O/('pilot_evaluation.json' if args.pilot else 'evaluation.json')).write_text(json.dumps(report,indent=2))
if args.gui and args.hold:
 status_label.text='TRAINING COMPLETE — VIEW ONLY';metric_label.text='Policy and evaluation saved. Simulation is paused.'
 while app.is_running():world.render()
app.close()
