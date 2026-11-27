"""Add explicit runtime geometry/source bindings to the new V8 interface table.

This only augments the newly compiled presentation artifact. It does not
alter any recorded temperature, areas, profiles, or existing V5/V7 input.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from build_closed_pipe_surface_v8 import B,context
from closed_pipe_surface_v8 import sha

def bind(folder,path):
    meta,field,points,bases,curvature,s,length,fx=context(folder)
    with np.load(path,allow_pickle=False) as z:data={key:z[key] for key in z.files}
    params=json.loads(str(data['params']))
    if not np.array_equal(data['s'],s) or not np.array_equal(data['time_s'],field.times):
        raise RuntimeError('Compiled interface does not match actual renderer grid')
    if params['thermal_cache_sha256']!=sha(folder/'thermal_3d_v7.npz'):
        raise RuntimeError('Thermal source changed during build')
    if params['builder_sha256']!=sha(B/'build_closed_pipe_surface_v8.py'):
        raise RuntimeError('Compiler source changed during build')
    params['helper_sha256']=sha(B/'closed_pipe_surface_v8.py')
    params['algorithm_sources_sha256']={name:sha(B/name) for name in (
        'closed_pipe_surface_v8.py','build_closed_pipe_surface_v8.py','bind_closed_pipe_surface_v8.py',
        'showcase_welding_fx.py','liquid_pool_budget_v7.py','phase_field_v7.py','thermal_process_v5.py')}
    params['part_inputs_sha256']={name:sha(folder/name) for name in (
        'part.json','seam.npz','geometry.npz','source_schedule.npz','thermal_3d_v7.npz')}
    params['geometry_arrays_sha256']={name:hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
        for name,value in [('s',s),('points',points),('bases',bases),('curvature',curvature)]}
    params['gravity_part_m_s2']=[0.,0.,-9.81]
    params['enabled_part']='pipe_small_v5';params['runtime_binding_complete']=True
    data.update(points=points,bases=bases,curvature=curvature,params=json.dumps(params))
    np.savez_compressed(path,**data)
    path.with_suffix('.json').write_text(json.dumps(params,indent=2))
    print('PIPE_V8_BOUND',path,sha(path),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',default='pipe_small_v5')
    args=parser.parse_args();folder=B/'parts_v5'/args.part
    bind(folder,folder/'surface_interface_v8.npz')
