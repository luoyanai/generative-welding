from pathlib import Path
import json,numpy as np,trimesh
B=Path(__file__).resolve().parent
for folder in sorted((B/'parts').glob('grid_frame_*')):
 cfg=json.loads((folder/'part.json').read_text())
 if cfg.get('fixture_height_m'):continue
 d=np.load(folder/'geometry.npz');parts=[];arrays={}
 for i,name in enumerate(cfg['component_names']):
  v=d[f'v{i}'].copy();v[:,2]+=.18;m=trimesh.Trimesh(v,d[f'f{i}'],process=False);parts.append(m);arrays[f'v{i}']=v;arrays[f'f{i}']=d[f'f{i}']
 w=cfg['dimensions_m']['width'];l=cfg['dimensions_m']['length']
 for k,x in enumerate([-w*.3,w*.3]):
  m=trimesh.creation.box([.035,l*.72,.18]);m.apply_translation([x,0,.09]);i=len(parts);parts.append(m);arrays[f'v{i}']=m.vertices.astype(np.float32);arrays[f'f{i}']=m.faces.astype(np.int32);cfg['component_names'].append('fixture_support_'+str(k))
 mesh=trimesh.util.concatenate(parts);mesh.export(folder/'assembly.ply');mesh.export(folder/'assembly.stl');np.savez_compressed(folder/'geometry.npz',**arrays);seam=np.load(folder/'seam.npz');p=seam['points'].copy();p[:,2]+=.18;np.savez(folder/'seam.npz',points=p,outward=seam['outward']);cfg['fixture_height_m']=.18;cfg['components']=len(parts);cfg['fixtures']=['fixture_support_0','fixture_support_1'];(folder/'part.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
rows=[json.loads((B/'parts'/x['id']/'part.json').read_text()) for x in json.loads((B/'catalog.json').read_text())];(B/'catalog.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
