"""Blender checks the evaluated fused boundary against the independent 3D ledger."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import bpy,bmesh
from mathutils import Matrix
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
from showcase_welding_fx_v5 import WeldingFX
from showcase_motion_v6 import WeldTrajectoryV5
from showcase_motion_v5 import RobotModel
from render_training_showcase import mesh_object,material

def volume(obj):
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=evaluated.to_mesh();bm=bmesh.new();bm.from_mesh(mesh)
    answer=abs(float(bm.calc_volume()));bad=sum(not edge.is_manifold for edge in bm.edges)
    components=0;unvisited=set(bm.verts)
    while unvisited:
        components+=1;stack=[unvisited.pop()]
        while stack:
            vertex=stack.pop()
            for edge in vertex.link_edges:
                other=edge.other_vert(vertex)
                if other in unvisited:unvisited.remove(other);stack.append(other)
    bm.free();evaluated.to_mesh_clear();return answer,bad,components

p=argparse.ArgumentParser();p.add_argument('--parts',default='butt_short_v5,tee_weave_v5,curved_short_v5,overhead_v5,pipe_small_v5');p.add_argument('--time',type=float,default=5.2)
args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
reports=[];model=RobotModel()
for job in args.parts.split(','):
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    folder=B/'parts_v5'/job;cache=folder/'thermal_3d_v7.npz'
    if not cache.exists():raise RuntimeError('Missing actual 3D field: '+str(cache))
    tr=WeldTrajectoryV5(job,model=model);geo=np.load(folder/'geometry.npz');parts=[];mat=material('Original CAD steel '+job,(.2,.21,.22),.8,.4)
    for j in range(tr.metadata['components']):
        obj=mesh_object(job+' actual body '+str(j),geo['v'+str(j)],geo['f'+str(j)],[mat]);parts.append(obj)
    initial=sum(volume(obj)[0] for obj in parts)
    fx=WeldingFX(job,tr.metal,tr.outward,process=dict(tr.process,thermal_cache_path=str(cache)),quality='hero')
    fx.attach_workpieces(parts)
    target=min(args.time,tr.duration-.1);st=tr.sample(target)
    for obj in parts:obj.matrix_world=Matrix(st.part_transform.tolist())
    fx.advance_fusion_history(target,part_transform=st.part_transform)
    d=fx.update(target,st.contact,st.wire_tip,st.emitting,st.progress,normal=st.outward,power_fraction=st.power_fraction,part_transform=st.part_transform,nozzle_world=st.nozzle)
    bpy.context.view_layer.update();after,bad,components=volume(parts[0]);added=after-initial
    ledger_wire=float(np.interp(target,fx.field.times,fx.field.ledger[:,6]))/7850
    profile_wire=float(np.trapz(fx.field.area(target,fx.field.x),fx.field.x)) if not fx.closed else float(np.sum(fx.field.area(target,fx.field.x))*(fx.field.x[1]-fx.field.x[0]))
    error=abs(added-ledger_wire)/max(ledger_wire,1e-14)
    assert bad==0,(job,bad)
    assert components==1,(job,components)
    assert fx.deposit.hide_render,'independent filler operand must not be drawn twice'
    assert d['fusion']['actual_3d_fusion_front']
    assert .009<=fx.visible_electrode_extension_m<=.020
    r=dict(job=job,time_s=target,original_parent_volume_mm3=initial*1e9,unified_volume_mm3=after*1e9,
      added_boundary_volume_mm3=added*1e9,independent_3d_wire_volume_mm3=ledger_wire*1e9,
      sampled_wire_profile_volume_mm3=profile_wire*1e9,boundary_wire_relative_difference=error,
      nonmanifold_edges=bad,connected_boundary_components=components,actual_arc_gap_m=d['actual_arc_gap_m'],
      electrode_extension_m=fx.visible_electrode_extension_m,liquid_mass_balance_residual_m3=d['fusion']['liquid_redistribution_mass_residual_m3'])
    reports.append(r);print('FUSION_CHECK',json.dumps(r),flush=True)
output=B/'visuals/v5';output.mkdir(exist_ok=True);(output/'fusion_boundary_validation.json').write_text(json.dumps(reports,indent=2))
print('FUSION_BOUNDARY_VALIDATION_COMPLETE',len(reports),flush=True)
