"""Independent CURRENT 3D melt-component diagnostics for Cartesian CAD fields.

This detects a simultaneous thermal bridge, not weld quality or metallurgy.
Mother-metal neighbours require a real shared face aperture. Added filler may
close a face only when >=95% of each incident cell's *available void* is filled;
the scalar fill field does not resolve an arbitrary subcell liquid interface.
No per-voxel historical peak is used to invent a time-coincident melt bridge.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np


def mother_probe_mask(volume,probes,indices=None):
    """Physical mother membership, retaining partial cells with an air centre.

    Exact centre-depth probe geometry identifies the parent; dominant owner
    and positive occupied CAD fraction identify which averaged cell can supply
    its temperature. No out-of-grid or actual-air point is clamped into metal.
    """
    indices=np.asarray(probes["centre_grid_indices"] if indices is None else indices)
    shape=np.asarray(volume["labels"].shape)
    valid=np.all((indices>=0)&(indices<shape),axis=-1)
    safe=np.clip(indices,0,shape-1)
    idx=tuple(safe[...,k] for k in range(3))
    exact=np.asarray(probes["centre_exact_labels"])
    owner=np.asarray(volume.get("owner_labels",volume["labels"]))[idx]
    fraction=np.asarray(volume.get("base_fraction",(volume["labels"]>0).astype(float)))[idx]
    return valid&(exact>0)&(owner==exact)&(fraction>0)


def _face_region(face_apertures,axis,shape,low,high):
    """Internal shared faces for a cropped region, accepting staggered arrays."""
    left=[slice(int(low[k]),int(high[k])) for k in range(3)]
    left[axis]=slice(int(low[axis]),int(high[axis]-1))
    if face_apertures is None:return None
    if isinstance(face_apertures,dict):
        source=np.asarray(face_apertures[("x","y","z")[axis]])
    elif isinstance(face_apertures,(tuple,list)):
        source=np.asarray(face_apertures[axis])
    else:
        array=np.asarray(face_apertures)
        if array.shape==tuple(shape)+(3,):return array[tuple(left)+(axis,)]
        if array.shape==(3,)+tuple(shape):return array[(axis,)+tuple(left)]
        raise ValueError("Face apertures need x/y/z staggered arrays, (*shape,3), or (3,*shape)")
    staggered=list(shape);staggered[axis]+=1
    if source.shape==tuple(staggered):
        selected=[slice(int(low[k]),int(high[k])) for k in range(3)]
        selected[axis]=slice(int(low[axis]+1),int(high[axis]))
        return source[tuple(selected)]
    if source.shape==tuple(shape):return source[tuple(left)]
    raise ValueError(f"Face axis{axis} has incompatible shape{source.shape}")


def current_melt_bridge(temperature,base_fraction,owner_labels,filler_fraction,
                        face_apertures=None,*,solidus_K=1720.,liquidus_K=1780.,
                        filler_connectivity_threshold=.95,cell_volume_m3=None,
                        rho_kg_m3=7850.,seed_mask=None,epsilon=1e-8):
    """Return actual simultaneous six-face melt connectivity and parent mass.

    ``filler_fraction`` is added wire volume divided by the WHOLE cell volume,
    not by its void capacity. ``base_fraction`` is exact CAD occupied volume.
    ``owner_labels`` identifies the actual dominant mother component, air=0.
    Staggered face x[i] lies between cells i-1/i (similarly y/z). A supplied
    seed mask can restrict bridge candidates to components touching that mask.
    """
    T=np.asarray(temperature,dtype=float)
    base=np.asarray(base_fraction,dtype=float)
    owner=np.asarray(owner_labels)
    filler=np.asarray(filler_fraction,dtype=float)
    if T.ndim!=3 or base.shape!=T.shape or owner.shape!=T.shape or filler.shape!=T.shape:
        raise ValueError("Temperature, base fraction, owner and filler must share one3Dgrid")
    if not np.isfinite(T).all() or not np.isfinite(base).all() or not np.isfinite(filler).all():
        raise ValueError("Nonfinite melt data")
    if np.any(base < -epsilon) or np.any(filler < -epsilon) or np.any(base+filler>1+1e-5):
        raise ValueError("Physical cell occupancy must stay inside[0,1]")
    if not 0<filler_connectivity_threshold<=1:raise ValueError("Fill threshold must be(0,1]")
    total=np.clip(base+filler,0.,1.)
    hot=(T>solidus_K)&(total>epsilon)
    liquid=np.clip((T-solidus_K)/(liquidus_K-solidus_K),0.,1.)
    parent_mass={}
    for label in np.unique(owner[base>epsilon]):
        if label<=0:continue
        volume=float(np.sum(base[owner==label]*liquid[owner==label]))
        parent_mass[str(int(label))]=volume*rho_kg_m3*cell_volume_m3 if cell_volume_m3 is not None else None
    summary=dict(bridge_any=False,bridge_pairs=[],component_count=0,components=[],
                 parent_molten_mass_kg=parent_mass,hot_material_cells=int(hot.sum()),
                 largest_melt_component_cells=0,base_aperture_edges=0,filler_closure_edges=0,
                 uses_current_temperature=True,uses_historical_peak=False,
                 connectivity="six-face; real CAD base apertures or >=95% available-void fill on both incident cells",
                 filler_threshold=float(filler_connectivity_threshold),
                 limitation="Thermal/mushy connectivity only; subcell filler geometry, liquid momentum and metallurgical bond quality are unresolved")
    if not hot.any():return summary
    occupied=np.argwhere(hot);low=occupied.min(0);high=occupied.max(0)+1
    region=tuple(slice(int(a),int(b)) for a,b in zip(low,high))
    h=hot[region];b=base[region];f=filler[region];o=owner[region]
    void=np.maximum(0.,1-b)
    void_filled=np.where(void<=epsilon,True,f>=filler_connectivity_threshold*void)
    ids=np.full(h.shape,-1,np.int32);ids[h]=np.arange(int(h.sum()),dtype=np.int32)
    parent=np.arange(int(h.sum()),dtype=np.int32);size=np.ones(len(parent),np.int32)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    def union(a,c):
        a,c=find(int(a)),find(int(c))
        if a==c:return
        if size[a]<size[c]:a,c=c,a
        parent[c]=a;size[a]+=size[c]
    for axis in range(3):
        first=[slice(None)]*3;second=[slice(None)]*3
        first[axis]=slice(None,-1);second[axis]=slice(1,None)
        first,second=tuple(first),tuple(second)
        candidates=h[first]&h[second]
        aperture=_face_region(face_apertures,axis,T.shape,low,high)
        if aperture is None:
            base_link=(b[first]>=1-epsilon)&(b[second]>=1-epsilon)
        else:
            base_link=(np.asarray(aperture)>epsilon)&(b[first]>epsilon)&(b[second]>epsilon)
        filler_link=void_filled[first]&void_filled[second]&((f[first]>epsilon)|(f[second]>epsilon))
        summary["base_aperture_edges"]+=int(np.count_nonzero(candidates&base_link))
        summary["filler_closure_edges"]+=int(np.count_nonzero(candidates&~base_link&filler_link))
        selected=candidates&(base_link|filler_link)
        for a,c in zip(ids[first][selected],ids[second][selected]):union(a,c)
    roots=np.asarray([find(i) for i in range(len(parent))],np.int32)
    hot_owners=o[h];hot_base=b[h];hot_filler=f[h]
    hot_liquid=liquid[region][h]
    hot_seed=np.ones(len(parent),bool) if seed_mask is None else np.asarray(seed_mask,bool)[region][h]
    pairs=set();components=[]
    for root in np.unique(roots):
        selected=roots==root
        labels=sorted(int(x) for x in np.unique(hot_owners[selected&(hot_base>epsilon)]) if x>0)
        touches_seed=bool(np.any(hot_seed[selected]))
        candidate=len(labels)>=2 and touches_seed
        if candidate:pairs.update(combinations(labels,2))
        component=dict(cells=int(selected.sum()),parent_labels=labels,touches_seed=touches_seed,
                       thermal_bridge_candidate=candidate,
                       hot_filler_cell_volume=float(hot_filler[selected].sum()),
                       liquid_fraction_weighted_cell_volume=float(((hot_base+hot_filler)*hot_liquid)[selected].sum()))
        components.append(component)
    summary.update(bridge_any=bool(pairs),bridge_pairs=[list(x) for x in sorted(pairs)],component_count=len(components),
                   components=components,largest_melt_component_cells=max(c["cells"] for c in components))
    return summary
