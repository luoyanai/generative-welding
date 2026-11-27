"""Actual prismatic CAD solids and mother-metal probes for a3D weld solver.

All arrays use PART-LOCAL metres. Robot/positioner/cell transforms are not
applied. The source geometries are upright extrusions, including annuli and
rolled curved ribs. Their actual bottom-face triangles define the XY solid;
there is no bounding-box fill, convex hull, rtree, or fabricated closed gap.

``origin`` is the centre of labels[0,0,0]; arrays are indexed [x,y,z]. Labels
are exact CAD membership at voxel centres and must NOT initialise whole-cell
metal mass. ``base_fraction`` retains partial volumes, ``owner_labels`` records
the dominant physical component, and mass is rho*dx**3*base_fraction. Rectangular
overlaps are analytic; curved XY sections use8x8 subcells and exact Z overlap.
Reported1e-4 fraction cleanup removes unresolved CAD-roundoff slivers and
snaps nearly full cells; raw and cleaned volumes are retained separately.

``base_face_fraction['x'][i+1,j,k]`` is the physical material aperture between
cell(i,j,k) and(i+1,j,k), likewise y/z. Thus two partial root-gap cells cannot
conduct through a shared face that is actually air. A one-cell real-CAD halo
provides ``ghost_base_fraction`` / ``ghost_owner_labels`` and ``continued_faces``
at x-/x+/y-/y+/z-/z+; cropped solid faces are not external cooling surfaces.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math

import numpy as np


ROOT=Path(__file__).resolve().parent
FRACTION_CLEANUP_TOL=1e-4


def _folder(part):
    path=Path(part)
    return path if path.is_dir() else ROOT/"parts_v5"/str(part)


def _area(poly):
    poly=np.asarray(poly,float)
    if len(poly)<3:return 0.
    return abs(float(np.dot(poly[:,0],np.roll(poly[:,1],-1))-np.dot(poly[:,1],np.roll(poly[:,0],-1))))*.5


def _clip_polygon(poly,lo,hi):
    """Sutherland-Hodgman clipping, preserving concave-solid triangulation."""
    polygon=[np.asarray(p,float) for p in poly]
    for axis,bound,positive in ((0,lo[0],True),(0,hi[0],False),(1,lo[1],True),(1,hi[1],False)):
        if not polygon:break
        result=[];a=polygon[-1]
        ain=(a[axis]>=bound) if positive else (a[axis]<=bound)
        for b in polygon:
            bin_=(b[axis]>=bound) if positive else (b[axis]<=bound)
            if bin_!=ain:
                denominator=b[axis]-a[axis]
                if abs(denominator)>1e-25:result.append(a+(b-a)*((bound-a[axis])/denominator))
            if bin_:result.append(b)
            a,ain=b,bin_
        polygon=result
    return polygon


def load_components(part):
    """Read each exact extrusion and validate its source bottom triangulation."""
    folder=_folder(part);metadata=json.loads((folder/"part.json").read_text())
    components=[]
    with np.load(folder/"geometry.npz",allow_pickle=False) as geometry:
        keys=sorted([key for key in geometry.files if key.startswith("v")],key=lambda key:int(key[1:]))
        for i,key in enumerate(keys):
            vertices=np.asarray(geometry[key],float);faces=np.asarray(geometry['f'+key[1:]],np.int32)
            zmin,zmax=float(vertices[:,2].min()),float(vertices[:,2].max())
            tolerance=max(1e-8,(zmax-zmin)*1e-5)
            if not np.all((abs(vertices[:,2]-zmin)<tolerance)|(abs(vertices[:,2]-zmax)<tolerance)):
                raise ValueError(f"{folder.name} component{i}: expected an upright extrusion")
            triangles=vertices[faces]
            bottom=triangles[np.all(abs(triangles[:,:,2]-zmin)<tolerance,axis=1),:,:2]
            twice=np.cross(bottom[:,1]-bottom[:,0],bottom[:,2]-bottom[:,0])
            bottom=bottom[abs(twice)>1e-16]
            if not len(bottom):raise ValueError(f"{folder.name} component{i}: no bottom-face triangles")
            bottom_area=float(np.sum(abs(np.cross(bottom[:,1]-bottom[:,0],bottom[:,2]-bottom[:,0])))*.5)
            cad_volume=abs(float(np.sum(triangles[:,0]*np.cross(triangles[:,1],triangles[:,2]))/6))
            extrusion_volume=bottom_area*(zmax-zmin)
            mismatch=abs(extrusion_volume-cad_volume)/max(cad_volume,1e-18)
            if mismatch>5e-4:raise ValueError(f"{folder.name} component{i}: prism volume/CAD mismatch {mismatch:.3g}")
            components.append({"label":i+1,"name":metadata.get("component_names",keys)[i],
                "triangles_xy":np.ascontiguousarray(bottom),"zmin":zmin,"zmax":zmax,
                "bounds_min":vertices.min(0),"bounds_max":vertices.max(0),
                "cad_volume_m3":cad_volume,"bottom_area_m2":bottom_area,
                "extrusion_volume_m3":extrusion_volume,"extrusion_relative_error":mismatch})
    return metadata,components


def _inside_triangle(points,triangle,tolerance=1e-6):
    a,b,c=triangle
    v0,v1=b-a,c-a
    determinant=v0[0]*v1[1]-v0[1]*v1[0]
    delta=points-a
    u=(delta[:,0]*v1[1]-delta[:,1]*v1[0])/determinant
    v=(v0[0]*delta[:,1]-v0[1]*delta[:,0])/determinant
    return (u>=-tolerance)&(v>=-tolerance)&(u+v<=1+tolerance)


def _contains_xy(points,triangles):
    points=np.asarray(points,float).reshape(-1,2)
    inside=np.zeros(len(points),bool)
    for triangle in triangles:
        # Float32 CAD vertices and double-precision nominal seam endpoints
        # differ by sub-nanometres. A10 nm bbox tolerance preserves true edge
        # probes without affecting the0.6–0.8 mm physical root gap.
        low,high=triangle.min(0)-1e-8,triangle.max(0)+1e-8
        indices=np.flatnonzero(~inside&np.all(points>=low,axis=1)&np.all(points<=high,axis=1))
        if len(indices):inside[indices[_inside_triangle(points[indices],triangle)]]=True
    return inside


def _raster_xy(x,y,triangles):
    """Exact polygon membership on a rectangular grid of arbitrary XY axes."""
    mask=np.zeros((len(x),len(y)),bool)
    for triangle in triangles:
        a=np.array([np.searchsorted(x,triangle[:,0].min()-1e-10,"left"),
                    np.searchsorted(y,triangle[:,1].min()-1e-10,"left")])
        b=np.array([np.searchsorted(x,triangle[:,0].max()+1e-10,"right"),
                    np.searchsorted(y,triangle[:,1].max()+1e-10,"right")])
        if np.any(a>=b):continue
        xx,yy=np.meshgrid(x[a[0]:b[0]],y[a[1]:b[1]],indexing="ij")
        inside=_inside_triangle(np.c_[xx.ravel(),yy.ravel()],triangle).reshape(xx.shape)
        mask[a[0]:b[0],a[1]:b[1]]|=inside
    return mask


def _axis_fraction(centres,low,high,dx):
    return np.clip((np.minimum(centres+dx/2,high)-np.maximum(centres-dx/2,low))/dx,0,1)


def _is_rectangle(component):
    area=float(np.prod(component["bounds_max"][:2]-component["bounds_min"][:2]))
    return abs(component["bottom_area_m2"]-area)<max(1e-14,area*1e-6)


def _xy_fraction(x,y,component,dx,subcells):
    if _is_rectangle(component):
        low,high=component["bounds_min"],component["bounds_max"]
        return _axis_fraction(x,low[0],high[0],dx)[:,None]*_axis_fraction(y,low[1],high[1],dx)[None,:]
    offsets=((np.arange(subcells)+.5)/subcells-.5)*dx
    fine_x=(x[:,None]+offsets).ravel();fine_y=(y[:,None]+offsets).ravel()
    inside=_raster_xy(fine_x,fine_y,component["triangles_xy"])
    return inside.reshape(len(x),subcells,len(y),subcells).mean(axis=(1,3))


def _face_xy_fraction(xfaces,y,component,dx,subcells,axis):
    """Area fraction along a vertical face before its exact Z overlap."""
    if _is_rectangle(component):
        low,high=component["bounds_min"],component["bounds_max"]
        along=((xfaces>=low[axis]-1e-10)&(xfaces<=high[axis]+1e-10)).astype(float)
        cross=_axis_fraction(y,low[1-axis],high[1-axis],dx)
        return along[:,None]*cross[None,:]
    offsets=((np.arange(subcells)+.5)/subcells-.5)*dx
    fine=(y[:,None]+offsets).ravel()
    if axis==0:inside=_raster_xy(xfaces,fine,component["triangles_xy"])
    else:inside=_raster_xy(fine,xfaces,component["triangles_xy"]).T
    return inside.reshape(len(xfaces),len(y),subcells).mean(axis=2)


def _fractional_geometry(origin,shape,dx,components,subcells):
    # A one-cell halo provides actual continuation outside every cropped face.
    axes=[origin[k]+np.arange(-1,shape[k]+1)*dx for k in range(3)]
    expanded=tuple(np.asarray(shape)+2)
    total=np.zeros(expanded,np.float32);dominant=np.zeros(expanded,np.float32)
    owner=np.zeros(expanded,np.uint8)
    faces={"x":np.zeros((shape[0]+1,shape[1],shape[2]),np.float32),
           "y":np.zeros((shape[0],shape[1]+1,shape[2]),np.float32),
           "z":np.zeros((shape[0],shape[1],shape[2]+1),np.float32)}
    interior=[axis[1:-1] for axis in axes]
    face_axes=[origin[k]-dx/2+np.arange(shape[k]+1)*dx for k in range(3)]
    fractions=[]
    for component in components:
        xy=_xy_fraction(axes[0],axes[1],component,dx,subcells)
        z=_axis_fraction(axes[2],component["zmin"],component["zmax"],dx)
        values=(xy[:,:,None]*z[None,None,:]).astype(np.float32)
        raw_volume=float(xy[1:-1,1:-1].sum()*z[1:-1].sum()*dx**3)
        # CAD float32 roundoff can leave nanometre slivers against an intended
        # grid-aligned face. Remove unresolved<1e-4 cut cells and snap nearly
        # full cells, rather than creating tiny heat capacities/CFL artefacts.
        values[values<FRACTION_CLEANUP_TOL]=0
        values[values>1-FRACTION_CLEANUP_TOL]=1
        total+=values
        greater=values>dominant
        owner[greater]=component["label"];dominant[greater]=values[greater]
        fractions.append({"label":component["label"],"name":component["name"],
            "method":"exact rectangular XYZ overlap" if _is_rectangle(component) else f"{subcells}x{subcells} XY subcells with exact Z overlap",
            "raw_fraction_volume_m3":raw_volume,
            "fraction_volume_m3":float(values[1:-1,1:-1,1:-1].sum(dtype=np.float64)*dx**3)})
        fx=_face_xy_fraction(face_axes[0],interior[1],component,dx,subcells,0)
        fy=_face_xy_fraction(face_axes[1],interior[0],component,dx,subcells,1).T
        iz=_axis_fraction(interior[2],component["zmin"],component["zmax"],dx)
        faces["x"]+=fx[:,:,None]*iz[None,None,:]
        faces["y"]+=fy[:,:,None]*iz[None,None,:]
        zinside=((face_axes[2]>=component["zmin"]-1e-10)&(face_axes[2]<=component["zmax"]+1e-10))
        faces["z"]+=xy[1:-1,1:-1,None]*zinside[None,None,:]
    total=np.clip(total,0,1)
    total[total<FRACTION_CLEANUP_TOL]=0;total[total>1-FRACTION_CLEANUP_TOL]=1
    owner[total==0]=0
    for key in faces:
        np.clip(faces[key],0,1,out=faces[key])
        faces[key][faces[key]<FRACTION_CLEANUP_TOL]=0
        faces[key][faces[key]>1-FRACTION_CLEANUP_TOL]=1
    ghost_fraction={"x-":total[0,1:-1,1:-1].copy(),"x+":total[-1,1:-1,1:-1].copy(),
        "y-":total[1:-1,0,1:-1].copy(),"y+":total[1:-1,-1,1:-1].copy(),
        "z-":total[1:-1,1:-1,0].copy(),"z+":total[1:-1,1:-1,-1].copy()}
    ghost_owner={"x-":owner[0,1:-1,1:-1].copy(),"x+":owner[-1,1:-1,1:-1].copy(),
        "y-":owner[1:-1,0,1:-1].copy(),"y+":owner[1:-1,-1,1:-1].copy(),
        "z-":owner[1:-1,1:-1,0].copy(),"z+":owner[1:-1,1:-1,-1].copy()}
    boundary={"x-":faces["x"][0],"x+":faces["x"][-1],"y-":faces["y"][:,0],
              "y+":faces["y"][:,-1],"z-":faces["z"][:,:,0],"z+":faces["z"][:,:,-1]}
    continued={key:np.ascontiguousarray((ghost_fraction[key]>0)&(boundary[key]>0)) for key in boundary}
    return {"base_fraction":np.ascontiguousarray(total[1:-1,1:-1,1:-1]),
        "owner_labels":np.ascontiguousarray(owner[1:-1,1:-1,1:-1]),
        "base_face_fraction":faces,"face_apertures":faces,"ghost_base_fraction":ghost_fraction,"ghost_owner_labels":ghost_owner,
        "ghost_labels":ghost_owner,"continued_faces":continued,"boundary_face_fraction":boundary,
        "fraction_volume_components":fractions,"fraction_subcells_xy":subcells,
        "fraction_cleanup_tolerance":FRACTION_CLEANUP_TOL,
        "fraction_cleanup_policy":"component/union/ghost/face fractions<1e-4 become0; >1-1e-4 become1; raw component volumes are separately retained",
        "fraction_cleanup_volume_delta_m3":float(total[1:-1,1:-1,1:-1].sum(dtype=np.float64)*dx**3-sum(row["raw_fraction_volume_m3"] for row in fractions)),
        "fraction_method":"exact rect XYZ overlaps; actual triangulated curved XY subcell occupancy times exact Z overlap"}


def material_at_points(points,components):
    """Exact CAD-solid label at arbitrary physical points; air remains0."""
    source=np.asarray(points,float);flat=source.reshape(-1,3)
    labels=np.zeros(len(flat),np.uint8)
    for component in components:
        indices=np.flatnonzero((flat[:,2]>=component["zmin"]-1e-10)&(flat[:,2]<=component["zmax"]+1e-10))
        if not len(indices):continue
        inside=_contains_xy(flat[indices,:2],component["triangles_xy"])
        labels[indices[inside]]=component["label"]
    return labels.reshape(source.shape[:-1])


def nominal_seam(metadata,ds=.0005):
    geometry=metadata["seam_definition"];length=float(metadata["seam_length_m"])
    closed=bool(geometry.get("closed",False))
    intervals=max(2,int(math.ceil(length/ds)))
    # A periodic surface has n distinct rings and ds=L/n, never a duplicate
    # zero/full-turn ring that would double-count thermal area or wire mass.
    s=np.arange(intervals)*length/intervals if closed else np.linspace(0,length,intervals+1)
    if geometry["kind"]=="line":
        a,b=np.asarray(geometry["start"],float),np.asarray(geometry["end"],float)
        points=a+(b-a)*(s[:,None]/length)
        tangent=np.broadcast_to((b-a)/np.linalg.norm(b-a),points.shape).copy()
        outward=np.broadcast_to(np.asarray(geometry["outward"],float),points.shape).copy()
    else:
        angle=geometry["start_angle_rad"]+s/length*geometry["sweep_angle_rad"]
        radial=np.c_[np.cos(angle),np.sin(angle),np.zeros(len(s))]
        points=radial*geometry["radius_m"]+[0,0,geometry["z_m"]]
        tangent=np.c_[-np.sin(angle),np.cos(angle),np.zeros(len(s))]
        if geometry["sweep_angle_rad"]<0:tangent=-tangent
        outward=(radial+[0,0,1])/np.sqrt(2)
    outward/=np.linalg.norm(outward,axis=1,keepdims=True)
    return {"s":s,"points":points,"tangent":tangent,"outward":outward,
            "closed":closed,"length":length,"ds":length/intervals}


def build_volume(part,dx=.0005,margin=.03,subcells=8,filler_allowance=.006):
    """Voxelise the actual component solids, clipped to a seam-centred ROI.

    Returns labels[nx,ny,nz], origin(first cell centre), dx, components and
    per-component volume errors versus the analytically clipped CAD prism.
    Full CAD volumes are reported separately and never compared to a ROI crop.
    """
    dx=float(dx);margin=float(margin)
    if dx<=0 or margin<=0:raise ValueError("dx and margin must be positive")
    folder=_folder(part);metadata,components=load_components(folder)
    seam=nominal_seam(metadata,min(dx,.0005))
    requested_low=seam["points"].min(0)-margin
    requested_high=seam["points"].max(0)+margin
    cad_low=np.min([component["bounds_min"] for component in components],axis=0)
    cad_high=np.max([component["bounds_max"] for component in components],axis=0)
    cropped_low=np.maximum(requested_low,cad_low-filler_allowance)
    cropped_high=np.minimum(requested_high,cad_high+filler_allowance)
    low=np.floor((cropped_low+1e-10)/dx)*dx
    high=np.ceil((cropped_high-1e-10)/dx)*dx
    shape=np.maximum(1,np.rint((high-low)/dx).astype(int))
    origin=low+dx*.5
    coordinates=[origin[k]+np.arange(shape[k])*dx for k in range(3)]
    labels=np.zeros(tuple(shape),np.uint8)
    overlap=0;stats=[]
    for component in components:
        mask=np.zeros(tuple(shape[:2]),bool)
        for triangle in component["triangles_xy"]:
            a=np.maximum(0,np.ceil((triangle.min(0)-origin[:2]-1e-11)/dx).astype(int))
            b=np.minimum(shape[:2]-1,np.floor((triangle.max(0)-origin[:2]+1e-11)/dx).astype(int))
            if np.any(a>b):continue
            x,y=np.meshgrid(coordinates[0][a[0]:b[0]+1],coordinates[1][a[1]:b[1]+1],indexing="ij")
            hit=_inside_triangle(np.c_[x.ravel(),y.ravel()],triangle).reshape(x.shape)
            mask[a[0]:b[0]+1,a[1]:b[1]+1]|=hit
        heights=(coordinates[2]>=component["zmin"]-1e-11)&(coordinates[2]<component["zmax"]-1e-11)
        selected=mask[:,:,None]&heights[None,None,:]
        overlap+=int(np.count_nonzero(selected&(labels!=0)))
        labels[selected]=component["label"]
        area=sum(_area(_clip_polygon(triangle,low[:2],high[:2])) for triangle in component["triangles_xy"])
        height=max(0,min(component["zmax"],high[2])-max(component["zmin"],low[2]))
        exact=area*height;voxel=int(np.count_nonzero(selected))*dx**3
        stats.append({"label":component["label"],"name":component["name"],
            "full_cad_volume_m3":component["cad_volume_m3"],"clipped_cad_volume_m3":exact,
            "voxel_volume_m3":voxel,"relative_volume_error":(voxel-exact)/max(exact,1e-20),
            "material_voxels":int(np.count_nonzero(selected))})
    source_hash=hashlib.sha256((folder/"geometry.npz").read_bytes()).hexdigest()
    root_gap=None
    if metadata["family"]=="butt_full_v5" and len(components)==2:
        root_gap=float(components[1]["bounds_min"][0]-components[0]["bounds_max"][0])
    fractional=_fractional_geometry(origin,shape,dx,components,int(subcells))
    fraction_rows=[]
    for row,stat in zip(fractional["fraction_volume_components"],stats):
        row=dict(row);row["clipped_cad_volume_m3"]=stat["clipped_cad_volume_m3"]
        row["relative_volume_error"]=(row["fraction_volume_m3"]-stat["clipped_cad_volume_m3"])/max(stat["clipped_cad_volume_m3"],1e-20)
        fraction_rows.append(row)
    fraction=fractional["base_fraction"]
    root_meta=None
    if root_gap is not None:
        xleft=components[0]["bounds_max"][0];xright=components[1]["bounds_min"][0]
        column=(coordinates[0]+dx/2>xleft+1e-10)&(coordinates[0]-dx/2<xright-1e-10)
        j=int(np.argmin(abs(coordinates[1])));k=int(np.argmin(abs(coordinates[2]-metadata["process_card"]["thickness_m"]/2)))
        x_faces=origin[0]-dx/2+np.arange(shape[0]+1)*dx
        root_meta={"actual_gap_m":root_gap,"fraction_void_width_m":float(np.sum(1-fraction[column,j,k])*dx),
            "cross_section_yz_m":[float(coordinates[1][j]),float(coordinates[2][k])],
            "gap_x_bounds_m":[float(xleft),float(xright)],"partial_cell_count":int(np.count_nonzero((fraction[:,j,k]>0)&(fraction[:,j,k]<1-1e-6))),
            "shared_gap_face_aperture":float(fractional["base_face_fraction"]["x"][int(np.argmin(abs(x_faces))),j,k]),
            "conductivity_rule":"use base_face_fraction at shared faces; do not connect two partial gap cells by averaged bulk fraction"}
    return {"part_id":folder.name,"metadata":metadata,"labels":np.ascontiguousarray(labels),
        "origin":origin.astype(np.float64),"dx":dx,"shape":tuple(shape.tolist()),
        "bounds_min":low,"bounds_max":high,"requested_bounds_min":requested_low,
        "requested_bounds_max":requested_high,"components":components,"volume_errors":stats,
        "cad_volume_roi_m3":sum(row["clipped_cad_volume_m3"] for row in stats),
        "voxel_volume_m3":int(np.count_nonzero(labels))*dx**3,"overlapping_voxel_centres":overlap,
        "exact_root_gap_m":root_gap,"source_sha256":source_hash,
        **fractional,"fraction_volume_errors":fraction_rows,"root_fraction_meta":root_meta,
        "base_volume_m3":float(fraction.sum(dtype=np.float64)*dx**3),
        "true_air_mask":fraction<=1e-7,"partial_base_mask":(fraction>1e-7)&(fraction<1-1e-7),
        "fully_solid_mask":fraction>=1-1e-7,"filler_allowance_m":float(filler_allowance),
        "continuation_policy":"ghosts are actual one-cell-outside CAD volumes; cold continuation only where continued_faces is true, never treat cropped material cuts as exposed air",
        "voxelizer_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "coordinate_convention":"PART LOCAL; origin is first cell centre; labels[x,y,z]; exact CAD centre membership; air=0",
        "boundary_resolution":"integer labels quantise boundaries to dx; exact source root gap and exact probe membership remain available"}


def _grid_mapping(points,volume):
    fractional=(np.asarray(points)-volume["origin"])/volume["dx"]
    nearest=np.rint(fractional).astype(np.int32)
    shape=np.asarray(volume["labels"].shape)
    valid=np.all((nearest>=0)&(nearest<shape),axis=-1)
    safe=np.clip(nearest,0,shape-1)
    sampled=volume["labels"][tuple(safe[...,k] for k in range(3))]
    sampled=np.where(valid,sampled,0).astype(np.uint8)
    return fractional.astype(np.float32),nearest,valid,sampled


def _endpoint_mother_mapping(points,exact,indices,valid,sampled,volume,seam):
    """Take a one-sided grid sample at a true CAD free end, within its parent.

    The physical probe and nominal seam endpoint do not move. At a free face,
    rounding its coordinate can select the first exterior air cell instead of
    the interior cell. Only those end-row probes that are actually in a mother
    solid, with that same component continuing towards the seam interior but
    not outside the seam, may use a nearby interior cell. Air/root-gap probes,
    interior seam rows, and periodic seams are never repaired or interpolated.
    """
    corrected=indices.copy();valid=valid.copy();sampled=sampled.copy()
    report={"eligible_free_end_probes":0,"adjusted_probes":0,
            "unresolved_probes":0,"maximum_sample_displacement_m":0.,
            "changed_rows":[],"component_changes":0,"air_probes_changed":0}
    if seam["closed"]:return corrected,valid,sampled,report
    shape=np.asarray(volume["labels"].shape);dx=float(volume["dx"])
    grid=volume["labels"];owner=volume.get("owner_labels",grid)
    fraction=volume.get("base_fraction")
    offsets=np.stack(np.meshgrid(np.arange(-2,3),np.arange(-2,3),
                                np.arange(-2,3),indexing="ij"),axis=-1).reshape(-1,3)
    for row,direction in ((0,seam["tangent"][0]),(-1,-seam["tangent"][-1])):
        physical=points[row];labels=exact[row]
        step=direction*(dx*.1)
        towards=material_at_points(physical+step,volume["components"])
        outside=material_at_points(physical-step,volume["components"])
        free=(labels>0)&(towards==labels)&(outside!=labels)
        report["eligible_free_end_probes"]+=int(np.count_nonzero(free))
        safe=np.clip(indices[row],0,shape-1)
        current_owner=owner[tuple(safe[...,k] for k in range(3))]
        supported=valid[row]&(sampled[row]==labels)&(current_owner==labels)
        if fraction is not None:
            supported&=fraction[tuple(safe[...,k] for k in range(3))]>0
        changed=False
        for a,b in np.argwhere(free&~supported):
            candidates=indices[row,a,b]+offsets
            candidates=candidates[np.all((candidates>=0)&(candidates<shape),axis=1)]
            key=tuple(candidates[:,k] for k in range(3))
            keep=(grid[key]==labels[a,b])&(owner[key]==labels[a,b])
            if fraction is not None:keep&=fraction[key]>0
            candidates=candidates[keep]
            if not len(candidates):
                report["unresolved_probes"]+=1
                continue
            sample_points=volume["origin"]+candidates*dx
            distance2=np.sum((sample_points-physical[a,b])**2,axis=1)
            choice=int(np.argmin(distance2));cell=candidates[choice]
            corrected[row,a,b]=cell;valid[row,a,b]=True
            sampled[row,a,b]=labels[a,b]
            report["adjusted_probes"]+=1;changed=True
            report["maximum_sample_displacement_m"]=max(
                report["maximum_sample_displacement_m"],float(np.sqrt(distance2[choice])))
        if changed:report["changed_rows"].append(row%len(points))
    return corrected,valid,sampled,report


def build_surface_probes(part,volume=None,ds=.0005,u_half=.012,depth_max=.004,depth_step=None):
    """Probe actual mother surfaces and inward paths on both sides of the joint.

    ``positions`` starts one quarter-cell inside each mother face, then steps
    by depth_step. ``centre_positions`` uses half-step depth centres for volume
    integration. ``surface_path_positions`` also includes exact depth0..max.
    Component membership
    comes from actual CAD, separately from the voxel grid's nearest-cell label.
    Positive/negative u follow the supplied tangent/outward basis; the returned
    mother labels identify the physical component rather than assuming a sign.
    """
    volume=build_volume(part) if volume is None else volume
    metadata=volume["metadata"];components=volume["components"]
    dx=volume["dx"];depth_step=dx if depth_step is None else float(depth_step)
    seam=nominal_seam(metadata,ds)
    count_u=max(2,int(math.ceil(2*u_half/dx)))
    if count_u%2:count_u+=1
    u=np.linspace(-u_half,u_half,count_u+1)
    p=seam["points"];normal=seam["outward"];tangent=seam["tangent"]
    side=np.cross(tangent,normal);side/=np.linalg.norm(side,axis=1,keepdims=True)
    cap=bool(np.mean(abs(normal[:,2]))>.96)
    if cap:
        surface=p[:,None,:]+side[:,None,:]*u[None,:,None]
        inward=np.broadcast_to(-normal[:,None,:],surface.shape).copy()
    else:
        sign=np.sign(u)[None,:,None]
        surface=p[:,None,:]+(normal[:,None,:]+sign*side[:,None,:])*abs(u)[None,:,None]/np.sqrt(2)
        inward=-(normal[:,None,:]-sign*side[:,None,:])/np.sqrt(2)
        inward/=np.linalg.norm(inward,axis=2,keepdims=True)
    intervals=max(1,int(math.ceil(depth_max/depth_step)))
    effective_step=depth_max/intervals
    surface_depth=np.linspace(0,depth_max,intervals+1)
    depth=np.arange(intervals)*effective_step+.25*min(dx,effective_step)
    centre_depth=(np.arange(intervals)+.5)*effective_step
    positions=surface[:,:,None,:]+inward[:,:,None,:]*depth[None,None,:,None]
    centres=surface[:,:,None,:]+inward[:,:,None,:]*centre_depth[None,None,:,None]
    fractional,indices,valid,grid_labels=_grid_mapping(positions,volume)
    cf,ci,cv,cg=_grid_mapping(centres,volume)
    exact=material_at_points(positions,components)
    centre_labels=material_at_points(centres,components)
    indices,valid,grid_labels,end_sampling=_endpoint_mother_mapping(
        positions,exact,indices,valid,grid_labels,volume,seam)
    ci,cv,cg,centre_end_sampling=_endpoint_mother_mapping(
        centres,centre_labels,ci,cv,cg,volume,seam)
    # Half a small cell into the parent identifies mother metal at an exact
    # surface point without declaring the contact line itself one component.
    mother=material_at_points(surface+inward*(min(dx,depth_step)*.25),components)
    return {"part_id":volume["part_id"],"s":seam["s"],"ds":seam["ds"],"u":u,"depth":depth,
        "surface_depth":surface_depth,"surface_path_positions":(surface[:,:,None,:]+inward[:,:,None,:]*surface_depth[None,None,:,None]).astype(np.float32),
        "centre_depth":centre_depth,"seam_points":p,"tangent":tangent,"outward":normal,
        "side":side,"surface_positions":surface.astype(np.float32),"inward":inward.astype(np.float32),
        "positions":positions.astype(np.float32),"grid_fractional_indices":fractional,
        "indices":indices,"grid_indices":indices,"in_roi":valid,"grid_labels":grid_labels,"exact_labels":exact,
        "centre_positions":centres.astype(np.float32),"centre_grid_fractional_indices":cf,
        "centre_grid_indices":ci,"centre_in_roi":cv,"centre_grid_labels":cg,
        "centre_exact_labels":centre_labels,"mother_component":mother,
        "left_mother_component":mother[:,u<0],"right_mother_component":mother[:,u>0],
        "physical_metal":exact>0,"centre_physical_metal":centre_labels>0,
        "closed_seam":seam["closed"],"cap_joint":cap,
        "endpoint_sampling":{"policy":"nonperiodic exact-CAD free endpoints only: nearest interior grid centre of the same actual component within two cells; physical probe positions/s and all thermal fields are unchanged",
            "positions":end_sampling,"centres":centre_end_sampling,
            "maximum_search_offset_cells":2,"inside_outside_test_step_m":float(dx*.1)},
        "normal_convention":"inward mother-metal unit normal; real radial curvature follows every circular/arc sample",
        "surface_air_policy":"exact physical air/root-gap probes remain label0 and never move; only true solid free-end probes sample one-sided same-component interior cells"}


voxelize_part=build_volume


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts",nargs="+",help="part IDs or folders")
    parser.add_argument("--dx",type=float,default=.0005)
    parser.add_argument("--margin",type=float,default=.03)
    args=parser.parse_args()
    for part in args.parts:
        volume=build_volume(part,args.dx,args.margin);probes=build_surface_probes(part,volume)
        print(json.dumps({"part":volume["part_id"],"shape":volume["shape"],"material_voxels":int(np.count_nonzero(volume["labels"])),
            "volume_errors":volume["volume_errors"],"root_gap_m":volume["exact_root_gap_m"],
            "probe_shape":probes["positions"].shape,"surface_air_samples":int(np.count_nonzero(probes["mother_component"]==0))}))
