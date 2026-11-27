"""Camera-only recording of real learning rollouts, from one cell to forty."""
from pathlib import Path
import json,numpy as np
from pxr import UsdGeom,UsdShade,UsdLux,Gf,Sdf,Vt
from omni.isaac.sensor import Camera
from omni.kit.viewport.utility import get_active_viewport
from scipy.interpolate import PchipInterpolator
from workcell_visuals import look_at
import imageio.v2 as imageio
from PIL import Image
class TrainingFilm:
 def __init__(self,world,stage,rows,offsets,total_frames,out):
  self.world=world;self.stage=stage;self.rows=rows;self.offsets=np.array(offsets);self.total=total_frames;self.frame=0;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.enabled=True;self.error_history=[];self.q_history=[];self.clock_history=[]
  def mat(name,color,metal=0,rough=.4,emission=(0,0,0)):
   m=UsdShade.Material.Define(stage,'/Looks/'+name);s=UsdShade.Shader.Define(stage,m.GetPath().AppendChild('Surface'));s.CreateIdAttr('UsdPreviewSurface');s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));s.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission));s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough);s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal);m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface');return m
  steel=mat('TrainingTable',(.18,.21,.25),.7,.38);dark=mat('TrainingFrame',(.025,.035,.05),.5);floor=mat('TrainingFloor',(.15,.16,.17),.0,.83);blue=mat('TrainingBlue',(.015,.12,.17),.4,.4,(.01,.4,.65));arc=mat('TrainingArc',(.4,.65,1),0,.3,(6,11,18))
  def cube(path,pos,size,material):
   c=UsdGeom.Cube.Define(stage,path);c.CreateSizeAttr(1);xf=UsdGeom.Xformable(c);xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)));xf.AddScaleOp().Set(Gf.Vec3f(*map(float,size)));UsdShade.MaterialBindingAPI(c).Bind(material)
  cube('/World/FilmFloor',[9,5,-.85],[100,100,.08],floor);self.arcs=[]
  for i,off in enumerate(self.offsets):
   table=stage.GetPrimAtPath(f'/World/Cells/Cell{i:02}/Table');UsdShade.MaterialBindingAPI(table).Bind(steel);UsdGeom.Imageable(table).MakeVisible()
   for j,(x,y) in enumerate([[-.70,-.6],[-.70,.6],[.70,-.6],[.70,.6]]):cube(f'/World/Decor/Cell{i}/Leg{j}',off+[x,y,-.44],[.065,.065,.78],dark)
   cube(f'/World/Decor/Cell{i}/Apron',off+[0,-.79,-.10],[1.70,.03,.12],dark)
   s=UsdGeom.Sphere.Define(stage,f'/World/FilmArc/A{i}');s.CreateRadiusAttr(.0014);UsdShade.MaterialBindingAPI(s).Bind(arc);self.arcs.append(UsdGeom.Xformable(s).AddTranslateOp())
  # Local workbench at cell 0 and global soft industrial lighting.
  for path in ['/World/TrainingDome','/World/Dome']:
   p=stage.GetPrimAtPath(path)
   if p:p.GetAttribute('inputs:intensity').Set(300.)
  p=stage.GetPrimAtPath('/World/TrainingKey')
  if p:p.GetAttribute('inputs:intensity').Set(150.)
  for name,eye,target,color,intensity in [('TrainingSoftbox',[9,-2,11],[9,5,0],(1.,.94,.86),2200),('TrainingRim',[9,13,8],[9,5,.3],(.76,.85,1.),1800)]:
   l=UsdLux.RectLight.Define(stage,'/World/'+name);l.CreateIntensityAttr(intensity);l.CreateColorAttr(Gf.Vec3f(*color));l.CreateWidthAttr(18);l.CreateHeightAttr(5);UsdGeom.Xformable(l).MakeMatrixXform().Set(Gf.Matrix4d(look_at(eye,target).T.tolist()))
  wall=mat('FactoryWall',(.34,.37,.40),.05,.8);seam_mat=mat('FloorJoint',(.055,.06,.065),0,.9);yellow=mat('AisleMarking',(.65,.43,.07),0,.7)
  cube('/World/Factory/BackWall',[9.5,16,3.5],[32,.16,8.6],wall)
  cube('/World/Factory/LeftWall',[-5,6,3.5],[.16,20,8.6],wall)
  for j,x in enumerate(np.arange(-4,30,2.8)):cube(f'/World/Factory/FloorSeamX{j}',[x,5,-.805],[.007,28,.001],seam_mat)
  for j,y in enumerate(np.arange(-6,17,2.8)):cube(f'/World/Factory/FloorSeamY{j}',[10,y,-.805],[34,.007,.001],seam_mat)
  for j,y in enumerate(np.arange(-1.1,13,2.8)):cube(f'/World/Factory/Aisle{j}',[9.8,y,-.803],[22,.045,.001],yellow)
  for j,x in enumerate(np.arange(-4,28,5.6)):
   cube(f'/World/Factory/Column{j}',[x,15.8,2.7],[.2,.28,7],dark)
   cube(f'/World/Factory/WallTrim{j}',[x,15.69,1.25],[.09,.015,2],yellow)
  # Strong contact shadows and soft highlights from large sources.
  import carb
  settings=carb.settings.get_settings();settings.set('/rtx/post/aa/op',4);settings.set('/rtx/ambientOcclusion/enabled',True);settings.set('/rtx/ambientOcclusion/rayLength',1.0);settings.set('/rtx/post/lensFlares/enabled',False)
  self.camera=world.scene.add(Camera('/World/TrainingFilmCamera',name='training_film_camera',resolution=(1920,1080),frequency=30));self.writer=imageio.get_writer(str(self.out/'parallel_training.mp4'),fps=30,codec='libx264',quality=9,macro_block_size=1,ffmpeg_params=['-preset','medium','-movflags','+faststart']);self.duration=total_frames/30
  times=np.array([0,.10,.25,.43,.65,.85,1.])*self.duration
  self.eyes=PchipInterpolator(times,[[-1.15,-1.35,.9],[-1.3,-1.5,1.1],[-2.4,-3.8,2.6],[2.,-6.,6.0],[9.5,-12.,13.5],[21.,-9.5,14.5],[26.,-7.0,16.0]])
  self.targets=PchipInterpolator(times,[[-.18,0,.25],[-.12,0,.25],[1.2,1.2,.25],[6.,3.5,.25],[9.5,5.5,.2],[9.5,5.5,.2],[10.,5.5,.2]])
  self.lenses=PchipInterpolator(times,[33,33,30,28,27,27,28])
 def initialize(self):
  self.camera.initialize();self.cam=UsdGeom.Camera(self.stage.GetPrimAtPath(self.camera.prim_path));self.xf=UsdGeom.Xformable(self.cam).MakeMatrixXform();self.cam.GetHorizontalApertureAttr().Set(36);self.cam.GetVerticalApertureAttr().Set(20.25);self.cam.GetClippingRangeAttr().Set(Gf.Vec2f(.01,1000));self.move(0);get_active_viewport().set_active_camera(self.camera.prim_path)
  for _ in range(20):self.world.render()
 def move(self,t):self.xf.Set(Gf.Matrix4d(look_at(self.eyes(t),self.targets(t)).T.tolist()));self.cam.GetFocalLengthAttr().Set(float(self.lenses(t)))
 def record(self,state):
  if not self.enabled:return
  t=self.frame/30;self.move(t)
  for i,op in enumerate(self.arcs):op.Set(Gf.Vec3d(*(self.offsets[i]+state['tcp'][i]+np.array([0,0,-.002]))))
  self.world.render();rgba=self.camera.get_rgba()
  if rgba is None or rgba.ndim!=3:
   for _ in range(4):self.world.render()
   rgba=self.camera.get_rgba()
  if rgba is None or rgba.ndim!=3:raise RuntimeError('Missing training camera frame')
  self.writer.append_data(rgba[:,:,:3]);self.error_history.append(float(np.sqrt(np.mean(state['error']**2))))
  if self.frame in [90,int(self.total*.3),int(self.total*.65),self.total-15]:Image.fromarray(rgba[:,:,:3]).save(self.out/f'training_scale_{self.frame:04}.jpg',quality=95)
  self.q_history.append(state['q'].copy());self.clock_history.append(state['clock'].copy());self.frame+=1
 def close(self):
  self.enabled=False;self.writer.close();np.savez_compressed(self.out/'recorded_training_states.npz',q=np.array(self.q_history),clock=np.array(self.clock_history),part_ids=np.array([r['id'] for r in self.rows]));(self.out/'parallel_training_report.json').write_text(json.dumps({'frames':self.frame,'fps':30,'duration_s':self.frame/30,'resolution':[1920,1080],'simulated_cells':len(self.rows),'optimizer_training_cells':sum(r['split']=='train' for r in self.rows),'heldout_cells':sum(r['split']=='heldout' for r in self.rows),'recording':'camera frames captured during actual optimizer rollout; episode initialization may reset pose; no fabricated or duplicated robots','timing':'one frame per 1/30 s rollout step; optimizer and reset overhead excluded from movie time','effects':'small arc glow is cosmetic; no thermal model','rms_error_per_frame_m':self.error_history},indent=2))
