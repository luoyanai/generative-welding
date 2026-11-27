"""Causal, mass-preserving subgrid contact-line reconstruction for the pipe hero.

Only a closed hero fillet with nonzero metal uses this presentation correction.
The thermal cache, prescribed heat/mass input, original liquid redistribution,
and frozen-metal clock remain V7. The interface is an estimate from recorded
finite-volume cell averages, not additional melting or free-surface CFD.

The offline builder records profiles on the original immutable thermal ticks.
Blender loads numpy arrays only: no scipy, optimization, or future field access
is performed while rendering. Empty deposits and every other station continue
through the unchanged V7 path.
"""
from pathlib import Path
import hashlib,json
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ClosedPipeSurface:
    def __init__(self,fx):
        path=Path(fx.thermal_cache_path).with_name('surface_interface_v8.npz')
        if not path.exists():
            raise RuntimeError('Missing precomputed closed-pipe surface: '+str(path))
        with np.load(path,allow_pickle=False) as z:
            self.params=json.loads(str(z['params']))
            self.times=z['time_s'];self.s=z['s'];self.area=z['area']
            self.profiles=z['profiles'];self.accounts=z['accounts']
            self.points=z['points'];self.bases=z['bases'];self.curvature=z['curvature']
        if self.params['thermal_cache_sha256']!=sha(fx.thermal_cache_path):
            raise RuntimeError('Stale closed-pipe thermal input')
        if self.params['helper_sha256']!=sha(__file__):
            raise RuntimeError('Stale closed-pipe interface helper')
        for name,digest in self.params['algorithm_sources_sha256'].items():
            if sha(Path(__file__).parent/name)!=digest:
                raise RuntimeError('Stale closed-pipe algorithm source: '+name)
        for name,digest in self.params['part_inputs_sha256'].items():
            if sha(Path(fx.thermal_cache_path).parent/name)!=digest:
                raise RuntimeError('Stale closed-pipe part input: '+name)
        if not np.array_equal(self.times,fx.field.times) or not np.array_equal(self.s,fx.s):
            raise RuntimeError('Closed-pipe interface grid mismatch')
        if not np.isclose(float(self.params['length_m']),fx.length,rtol=0,atol=1e-14):
            raise RuntimeError('Closed-pipe interface length mismatch')
        # The producer and Blender may ship different numpy versions. Preserve
        # strict source/input hashes while allowing only measured roundoff in
        # derived frames, far below one nanometre of geometric displacement.
        for name,tolerance in (('points',1e-12),('bases',1e-12),('curvature',1e-10)):
            if not np.allclose(getattr(self,name),getattr(fx,name),rtol=0,atol=tolerance):
                raise RuntimeError('Closed-pipe interface '+name+' mismatch')
        gravity=np.array([0.,0.,-9.81])@fx.part_matrix[:3,:3]
        if not np.allclose(gravity,[0.,0.,-9.81],rtol=0,atol=1e-12):
            raise RuntimeError('Closed-pipe interface gravity changed')
        self.path=str(path)

    def section(self,index,section,area):
        expected=float(self.area[index,section])
        if abs(float(area)-expected)>max(1e-16,abs(expected)*1e-10):
            raise RuntimeError(('Closed-pipe area changed',index,section,area,expected))
        q=self.profiles[index,section];a=self.accounts[index,section]
        return dict(top=q[:25],root=q[25:],exterior_area=float(a[0]),root_gap_area=float(a[1]))


def interface_for(fx):
    if Path(fx.thermal_cache_path).parent.name!='pipe_small_v5':return None
    if not hasattr(fx,'_closed_pipe_surface_v8'):
        fx._closed_pipe_surface_v8=ClosedPipeSurface(fx)
    return fx._closed_pipe_surface_v8
