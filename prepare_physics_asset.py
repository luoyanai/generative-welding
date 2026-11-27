from project_paths import WELDING_CELL_ROOT
from pathlib import Path
import shutil
import isaacsim
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
from pxr import Usd,UsdPhysics,PhysxSchema
B=Path(__file__).resolve().parent;out=B/'robot';out.mkdir(exist_ok=True);shutil.copy2(WELDING_CELL_ROOT / 'robot/iimt5_torch.usd',out/'iimt5_torch.usd');s=Usd.Stage.Open(str(out/'iimt5_torch.usd'))
for p in s.Traverse():
 if p.HasAPI(UsdPhysics.CollisionAPI):
  api=PhysxSchema.PhysxCollisionAPI.Apply(p);api.CreateContactOffsetAttr(.001);api.CreateRestOffsetAttr(0.)
 if str(p.GetPath()).endswith('torch_body/collisions'):
  UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexDecomposition');api=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p);api.CreateMaxConvexHullsAttr(64);api.CreateHullVertexLimitAttr(64);api.CreateVoxelResolutionAttr(400000);print('TORCH_COLLISION_DECOMPOSITION',p.GetPath(),flush=True)
s.GetRootLayer().Save();app.close()
