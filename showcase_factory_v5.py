"""Photo-referenced open robotic welding training hall for Blender 5.

The references show an educational workshop: an open black service ceiling,
white walls and glazing, polished grey floor, green walkways, and steel welding
tables on red legs. There are deliberately no extraction arms or blue booths.
All dimensions are metres; the calibrated workpiece/table top remains z=0.

Static cables are explicit POLY paths. Their segment centre-lines, radii and
conservative table/leg/floor clearances are returned and written to JSON.
"""
from pathlib import Path
import hashlib
import importlib
import json
import math
import random

import bpy
from mathutils import Vector, Matrix

from showcase_factory import _cube, _cylinder, _span, _text, _area, _assign


REFERENCE_FILES = ["User-supplied workshop reference photographs (not distributed)"]


def material(name, color, metallic=0, rough=.4, variation=0, emission=0):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*color,1)
    mat.use_nodes=True
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    bsdf=nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value=(*color,1)
    bsdf.inputs["Metallic"].default_value=metallic
    bsdf.inputs["Roughness"].default_value=rough
    if emission:
        bsdf.inputs["Emission Color"].default_value=(*color,1)
        bsdf.inputs["Emission Strength"].default_value=emission
    if variation:
        geometry=nodes.new("ShaderNodeNewGeometry")
        noise=nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value=2.8 if not metallic else 5
        noise.inputs["Detail"].default_value=4
        links.new(geometry.outputs["Position"],noise.inputs["Vector"])
        ramp=nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position=.12
        ramp.color_ramp.elements[0].color=tuple(c*(1-variation) for c in color)+(1,)
        ramp.color_ramp.elements[1].position=.9
        ramp.color_ramp.elements[1].color=tuple(min(c*(1+variation),1) for c in color)+(1,)
        links.new(noise.outputs["Fac"],ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"],bsdf.inputs["Base Color"])
        remap=nodes.new("ShaderNodeMapRange")
        remap.inputs["To Min"].default_value=max(.04,rough-.1)
        remap.inputs["To Max"].default_value=min(1,rough+.15)
        links.new(noise.outputs["Fac"],remap.inputs["Value"])
        links.new(remap.outputs["Result"],bsdf.inputs["Roughness"])
        fine=nodes.new("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value=180
        fine.inputs["Detail"].default_value=2
        links.new(geometry.outputs["Position"],fine.inputs["Vector"])
        bump=nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value=.18
        bump.inputs["Distance"].default_value=.00012 if metallic else .0003
        links.new(fine.outputs["Fac"],bump.inputs["Height"])
        links.new(bump.outputs["Normal"],bsdf.inputs["Normal"])
    return mat


def _floor_material(name,color):
    mat=material(name,color,.08,.29,.30)
    n,l=mat.node_tree.nodes,mat.node_tree.links
    geom=n.new("ShaderNodeNewGeometry")
    mapping=n.new("ShaderNodeVectorMath");mapping.operation="MULTIPLY"
    mapping.inputs[1].default_value=(.6,95,1)
    l.new(geom.outputs["Position"],mapping.inputs[0])
    noise=n.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=7
    noise.inputs["Detail"].default_value=2
    l.new(mapping.outputs["Vector"],noise.inputs["Vector"])
    ramp=n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position=.49
    ramp.color_ramp.elements[1].position=.62
    bump=n.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.11
    bump.inputs["Distance"].default_value=.00013
    l.new(noise.outputs["Fac"],ramp.inputs["Fac"])
    l.new(ramp.outputs["Color"],bump.inputs["Height"])
    l.new(bump.outputs["Normal"],n.get("Principled BSDF").inputs["Normal"])
    return mat


def _glass():
    mat=material("V5 | clear architectural glass",(.93,.97,.98),0,.008)
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    bsdf=nodes.get("Principled BSDF")
    bsdf.inputs["Transmission Weight"].default_value=1.0
    bsdf.inputs["IOR"].default_value=1.46
    # Visible, reflected and transmitted rays always use the real dielectric.
    # Only direct-light shadow rays use straight-through attenuation, avoiding
    # noisy window caustic sampling for a parallel-sided architectural pane.
    # This does not insert any image/card or replace actual-scene reflections.
    path=nodes.new("ShaderNodeLightPath")
    direct=nodes.new("ShaderNodeBsdfTransparent")
    direct.inputs["Color"].default_value=(.964,.978,.984,1)
    mix=nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Shadow Ray"],mix.inputs[0])
    links.new(bsdf.outputs["BSDF"],mix.inputs[1])
    links.new(direct.outputs["BSDF"],mix.inputs[2])
    links.new(mix.outputs[0],nodes.get("Material Output").inputs["Surface"])
    return mat


def _perforated_table_mesh():
    """Shared, actual through-drilled top; holes are not black decals."""
    mesh=bpy.data.meshes.get("V5SharedPerforatedSteelTable")
    if mesh:return mesh
    v,f=[],[]
    # Include the 45-degree rays so every square tile contains its exact four
    # corners; omitting them would leave artificial triangular corner gaps.
    n=48
    for ix in range(18):
        for iy in range(16):
            cx,cy=(ix-8.5)*.1,(iy-7.5)*.1
            start=len(v)
            for z in (0,-.09):
                for radius in (None,.014):
                    for k in range(n):
                        a=k*math.tau/n
                        dx,dy=math.cos(a),math.sin(a)
                        r=.05/max(abs(dx),abs(dy)) if radius is None else radius
                        v.append((cx+r*dx,cy+r*dy,z))
            for k in range(n):
                j=(k+1)%n
                f.append(tuple(start+a for a in (k,j,n+j,n+k)))
                f.append(tuple(start+a for a in (2*n+k,3*n+k,3*n+j,2*n+j)))
                f.append(tuple(start+a for a in (n+k,n+j,3*n+j,3*n+k)))
            # Only the perimeter needs slab side faces; internal tile edges
            # are coplanar and share exact boundaries without internal walls.
            for k in range(n):
                j=(k+1)%n
                a,b=v[start+k],v[start+j]
                boundary=(abs(a[0]+.9)<1e-7 and abs(b[0]+.9)<1e-7 or
                          abs(a[0]-.9)<1e-7 and abs(b[0]-.9)<1e-7 or
                          abs(a[1]+.8)<1e-7 and abs(b[1]+.8)<1e-7 or
                          abs(a[1]-.8)<1e-7 and abs(b[1]-.8)<1e-7)
                if boundary:f.append(tuple(start+a for a in (k,2*n+k,2*n+j,j)))
    mesh=bpy.data.meshes.new("V5SharedPerforatedSteelTable")
    mesh.from_pydata(v,[],f);mesh.update()
    return mesh


def _table(name,offset,steel):
    obj=bpy.data.objects.new(name,_perforated_table_mesh())
    bpy.context.collection.objects.link(obj)
    obj.location=offset
    _assign(obj,steel)
    return obj


def _polyline(name,points,radius,mat):
    curve=bpy.data.curves.new(name,"CURVE")
    curve.dimensions="3D";curve.resolution_u=1
    curve.bevel_depth=radius;curve.bevel_resolution=3
    curve.use_fill_caps=True
    spline=curve.splines.new("POLY");spline.points.add(len(points)-1)
    for point,co in zip(spline.points,points):point.co=(*co,1)
    obj=bpy.data.objects.new(name,curve);bpy.context.collection.objects.link(obj)
    curve.materials.append(mat)
    return obj


def _sample_path(knots,step=.025):
    """Linear sampling has no spline overshoot and preserves known clearance."""
    points=[]
    for a,b in zip(knots[:-1],knots[1:]):
        a,b=Vector(a),Vector(b)
        count=max(1,math.ceil((b-a).length/step))
        points.extend(tuple(a+(b-a)*(i/count)) for i in range(count))
    points.append(tuple(knots[-1]))
    return points


def _rounded_path(knots,radius=.08,step=.025):
    """Circular fillets inside the polyline control hull; no spline overshoot."""
    points=[Vector(v) for v in knots]
    cuts=[0.]*len(points)
    angles=[0.]*len(points)
    lengths=[(b-a).length for a,b in zip(points[:-1],points[1:])]
    for i in range(1,len(points)-1):
        u=(points[i]-points[i-1]).normalized();v=(points[i+1]-points[i]).normalized()
        angle=math.acos(max(-1,min(1,u.dot(v))))
        angles[i]=angle
        if angle>1e-5:cuts[i]=min(radius*math.tan(angle/2),lengths[i-1]*.8,lengths[i]*.8)
    for _ in range(3):
        for i,length in enumerate(lengths):
            if cuts[i]+cuts[i+1]>.95*length:
                scale=.95*length/(cuts[i]+cuts[i+1]);cuts[i]*=scale;cuts[i+1]*=scale
    sampled=[tuple(points[0])]
    for i in range(1,len(points)-1):
        if cuts[i]<1e-6:sampled.append(tuple(points[i]));continue
        u=(points[i]-points[i-1]).normalized();v=(points[i+1]-points[i]).normalized()
        start=points[i]-u*cuts[i];finish=points[i]+v*cuts[i]
        effective=cuts[i]/math.tan(angles[i]/2)
        axis=u.cross(v).normalized();inward=axis.cross(u).normalized()
        center=start+inward*effective
        initial=start-center
        sampled.extend(_sample_path([sampled[-1],start],step)[1:])
        count=max(3,math.ceil(angles[i]*effective/step))
        for j in range(1,count+1):
            rotation=Matrix.Rotation(angles[i]*j/count,3,axis)
            sampled.append(tuple(center+rotation@initial))
        sampled[-1]=tuple(finish)
    sampled.extend(_sample_path([sampled[-1],points[-1]],step)[1:])
    return sampled


def _guide_ring(name,center,normal,mat):
    """A real open ring; torus metadata avoids a false solid AABB obstacle."""
    major,minor=.024,.006
    mesh=bpy.data.meshes.get("V5SharedCableGuideRing")
    if mesh is None:
        vertices=[];faces=[]
        for i in range(32):
            a=i*math.tau/32
            for j in range(8):
                b=j*math.tau/8
                vertices.append(((major+minor*math.cos(b))*math.cos(a),(major+minor*math.cos(b))*math.sin(a),minor*math.sin(b)))
        for i in range(32):
            for j in range(8):faces.append((i*8+j,((i+1)%32)*8+j,((i+1)%32)*8+(j+1)%8,i*8+(j+1)%8))
        mesh=bpy.data.meshes.new("V5SharedCableGuideRing");mesh.from_pydata(vertices,[],faces);mesh.update()
        for polygon in mesh.polygons:polygon.use_smooth=True
    obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj);_assign(obj,mat)
    rotation=Vector((0,0,1)).rotation_difference(Vector(normal).normalized()).to_matrix()
    obj.matrix_world=Matrix.Translation(Vector(center))@rotation.to_4x4()
    obj["v5_proxy_kind"]="open_torus_guide"
    ring_points=[tuple(Vector(center)+rotation@Vector((major*math.cos(i*math.tau/32),major*math.sin(i*math.tau/32),0))) for i in range(33)]
    return obj,{"name":name,"center":list(center),"normal":list(Vector(normal).normalized()),
                "major_radius_m":major,"inner_radius_m":major-minor,"wire_radius_m":minor,
                "segments":[[a,b] for a,b in zip(ring_points[:-1],ring_points[1:])],
                "purpose":"real open cable guide; full swept tube is obstacle, opening remains free"}


def _socket_stub(name,endpoint,outward,body_center,body_size,radius,mat):
    """A real strain-relief connector bridges the visible cable cap to its box."""
    end=Vector(endpoint);direction=Vector(outward).normalized()
    low=Vector(body_center)-Vector(body_size)/2;high=Vector(body_center)+Vector(body_size)/2
    enter=-math.inf;leave=math.inf
    for k in range(3):
        speed=-direction[k]
        if abs(speed)<1e-10:
            if end[k]<low[k] or end[k]>high[k]:raise ValueError("Connector ray misses source housing")
        else:
            a,b=(low[k]-end[k])/speed,(high[k]-end[k])/speed
            enter=max(enter,min(a,b));leave=min(leave,max(a,b))
    if leave<max(0,enter):raise ValueError("Connector ray does not enter source housing")
    start=end-direction*(max(0,enter)+.005)
    obj=_span(name,start,end,radius,mat,24)
    return obj,{"name":name,"housing_entry":list(start),"cable_endpoint":list(end),
                "radius_m":radius,"endpoint_contract":"connector cap and cable cap coincide with parallel normals"}


def _glazing_mullion(name,axis,center,height,metal,gasket):
    """Actual H-slot glazing section with pressure caps and EPDM contacts.

    The glass edge is10 mm inside the55 mm cap; the16 mm pane is cushioned
    between two4 mm seals in a24 mm channel. No exposed floating edge strip
    or12.5 mm open gap remains beside the former solid rectangular mullion.
    """
    key="V5GlazingHSection"+axis
    mesh=bpy.data.meshes.get(key)
    if mesh is None:
        # Coordinates(normal-to-wall, tangent-to-wall), metres.
        profile=[(-.020,-.0275),(-.012,-.0275),(-.012,-.010),(.012,-.010),
                 (.012,-.0275),(.020,-.0275),(.020,.0275),(.012,.0275),
                 (.012,.010),(-.012,.010),(-.012,.0275),(-.020,.0275)]
        xy=[(t,n) if axis=="Y" else (n,t) for n,t in profile]
        area=sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(xy,xy[1:]+xy[:1]))
        if area<0:xy=xy[::-1]
        vertices=[(x,y,z) for z in (-.5,.5) for x,y in xy];count=len(xy)
        faces=[tuple(range(count-1,-1,-1)),tuple(range(count,count*2))]
        faces.extend((i,(i+1)%count,(i+1)%count+count,i+count) for i in range(count))
        mesh=bpy.data.meshes.new(key);mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
    obj.location=center;obj.scale=(1,1,height);_assign(obj,metal)
    c=Vector(center)
    for tangent_side in (-1,1):
        for normal_side in (-1,1):
            delta=Vector((tangent_side*.0225,normal_side*.010,0)) if axis=="Y" else Vector((normal_side*.010,tangent_side*.0225,0))
            size=(.010,.004,max(.01,height-.17)) if axis=="Y" else (.004,.010,max(.01,height-.17))
            _cube(name+" retained EPDM gasket",c+delta,size,gasket)
    return obj


def _segment_box_distance(a,b,lo,hi):
    """Exact minimum centre-line distance to an axis-aligned closed box."""
    a,b=Vector(a),Vector(b);direction=b-a
    cuts=[0.,1.]
    for k in range(3):
        if abs(direction[k])>1e-14:
            for bound in (lo[k],hi[k]):
                t=(bound-a[k])/direction[k]
                if 0<t<1:cuts.append(t)
    cuts=sorted(set(cuts));best=math.inf
    for l,r in zip(cuts[:-1],cuts[1:]):
        mid=(l+r)/2;aa=bb=0.
        for k in range(3):
            x=a[k]+direction[k]*mid
            bound=lo[k] if x<lo[k] else (hi[k] if x>hi[k] else None)
            if bound is not None:
                aa+=direction[k]**2
                bb+=direction[k]*(a[k]-bound)
        t=max(l,min(r,-bb/aa)) if aa>1e-20 else mid
        for tt in (l,t,r):
            p=a+direction*tt
            dist=sum(max(lo[k]-p[k],0,p[k]-hi[k])**2 for k in range(3))
            best=min(best,dist)
    return math.sqrt(best)


def validate_cables(cables,obstacles,floor_z):
    """Check the full swept cable radius, including every connecting segment."""
    rows=[]
    for cable in cables:
        radius=cable["radius_m"];pts=cable["points"]
        floor=min(p[2] for p in pts)-radius-floor_z
        nearest={"table":(math.inf,None),"leg":(math.inf,None)}
        for obstacle in obstacles:
            kind=obstacle["kind"]
            value=min(_segment_box_distance(a,b,obstacle["min"],obstacle["max"])-radius
                      for a,b in zip(pts[:-1],pts[1:]))
            if value<nearest[kind][0]:nearest[kind]=(value,obstacle["name"])
        rows.append({"name":cable["name"],"radius_m":radius,"poly_points":len(pts),
                     "floor_clearance_m":floor,"table_clearance_m":nearest["table"][0],
                     "nearest_table":nearest["table"][1],"leg_clearance_m":nearest["leg"][0],
                     "nearest_leg":nearest["leg"][1],"passes":min(floor,nearest["table"][0],nearest["leg"][0])>=-1e-7})
    return {"method":"exact segment-to-AABB distance minus cable radius; full POLY segments, no control-point-only check",
            "table_proxy":"solid conservative slab including drilled-hole voids","floor_z":floor_z,
            "minimum_floor_clearance_m":min(r["floor_clearance_m"] for r in rows),
            "minimum_table_clearance_m":min(r["table_clearance_m"] for r in rows),
            "minimum_leg_clearance_m":min(r["leg_clearance_m"] for r in rows),
            "passes":all(r["passes"] for r in rows),"cables":rows}


def _ibox(name,center,length,depth,height,mat):
    x,y,z=center
    _cube(name+" web",(x,y,z),(length,.045,height),mat)
    _cube(name+" upper flange",(x,y,z+height/2-.025),(length,depth,.05),mat)
    _cube(name+" lower flange",(x,y,z-height/2+.025),(length,depth,.05),mat)


def _chair(name,pos,m):
    x,y,z=pos
    _cylinder(name+" seat post",(x,y,z+.28),.023,.38,m["black"],16)
    _cube(name+" cushion",(x,y,z+.48),(.42,.40,.075),m["black"],.035)
    _cube(name+" back",(x,y+.17,z+.75),(.41,.06,.45),m["black"],.03)
    for i in range(5):
        a=i*math.tau/5
        _span(name+" star foot",(x,y,z+.09),(x+.30*math.cos(a),y+.30*math.sin(a),z+.07),.017,m["frame"])
        _cylinder(name+" caster",(x+.29*math.cos(a),y+.29*math.sin(a),z+.035),.034,.025,m["black"],12,(math.cos(a),math.sin(a),0))


def _desk(name,pos,m):
    x,y,z=pos
    _cube(name+" ivory top",(x,y,z+.735),(.92,.48,.035),m["ivory"],.005)
    for dx in (-.40,.40):
        for dy in (-.19,.19):_cube(name+" frame leg",(x+dx,y+dy,z+.36),(.032,.032,.72),m["frame"])
    _cube(name+" rear rail",(x,y+.19,z+.29),(.85,.022,.025),m["frame"])
    _cube(name+" control display",(x,y+.12,z+.88),(.31,.035,.21),m["frame"],.006)
    _cube(name+" glass display",(x,y+.099,z+.88),(.28,.004,.18),m["screen"])
    _span(name+" display stand",(x,y+.13,z+.76),(x,y+.13,z+.80),.016,m["frame"])
    _cube(name+" keyboard",(x,y-.09,z+.765),(.29,.105,.014),m["ivory"],.002)


def export_station_collision_proxies(objects=None):
    """Conservative world AABBs for every fixed piece of station hardware.

    This includes desks/chairs/cabinets, feet, placards, bottles, source,
    connectors and the solid envelope of the real perforated table. Cables
    retain their separate swept-radius segment representation. Architecture
    and text are excluded. No mesh geometry can protrude outside its proxy.
    """
    bpy.context.view_layer.update()
    objects=list(objects) if objects is not None else [o for o in bpy.data.objects if o.name.startswith("V5 Cell ") and o.type=="MESH"]
    result=[]
    for obj in objects:
        if obj.type!="MESH":continue
        if obj.get("v5_proxy_kind")=="open_torus_guide":continue
        vertices=[obj.matrix_world@Vector(v) for v in obj.bound_box]
        low=[min(p[k] for p in vertices) for k in range(3)]
        high=[max(p[k] for p in vertices) for k in range(3)]
        contact=None
        if "robot mounting spacer" in obj.name:contact="own base_link bottom may contact own spacer top at z=0.018 only"
        result.append({"name":obj.name,"shape":"box","min":low,"max":high,
                       "center":[(a+b)/2 for a,b in zip(low,high)],"size":[b-a for a,b in zip(low,high)],
                       "rotation":[[1,0,0],[0,1,0],[0,0,1]],"conservative_world_aabb":True,
                       "intended_contact":contact})
    return result


def build_workholding(part_id,metadata=None,offset=(0,0,0),materials=None):
    """Workholding generated from the exact new ``parts_v5`` dimensions.

    ``rotating_objects`` records contain a Blender object and a local matrix.
    The renderer applies ``state.part_transform @ local_matrix`` every frame.
    Static proxies use world coordinates; rotating proxies use workpiece local
    coordinates and must receive the same complete part transform as the mesh.
    Only declared pad/backstop faces intentionally contact the workpiece.
    """
    folder=Path(__file__).resolve().parent/"parts_v5"/part_id
    metadata=metadata or json.loads((folder/"part.json").read_text())
    if metadata.get("job_mode")=="overhead":
        return build_overhead_station(metadata,offset,materials)
    import numpy as np
    with np.load(folder/"geometry.npz") as geometry:
        components=[np.asarray(geometry[k]) for k in geometry.files if k.startswith("v")]
    base_min,base_max=components[0].min(0),components[0].max(0)
    t=float(metadata["process_card"]["thickness_m"])
    family=metadata["family"];off=Vector(offset)
    m=materials or {"steel":material("V5 fixture | steel",(.23,.25,.26),.8,.33,.1),
                    "frame":material("V5 fixture | dark housing",(.04,.05,.055),.5,.4),
                    "black":material("V5 fixture | black fasteners",(.015,.018,.02),.4,.4),
                    "red":material("V5 fixture | red handle",(.38,.02,.025),.2,.4),
                    "copper":material("V5 fixture | brass",(.4,.24,.07),.8,.3)}
    black=m.get("black",m.get("dark"));frame=m.get("frame",black)
    static=[];rotating=[];static_proxies=[];rotating_proxies=[];contacts=[]
    prefix=f"V5 Workholding {part_id} "
    lift=Vector(metadata.get("part_translation_m",(0,0,0)))
    def box(name,center,size,mat,contact=None,rotate=False,angle=0):
        local=Matrix.Translation(Vector(center))@Matrix.Rotation(angle,4,"Z")
        world=Matrix.Translation(off+lift)@local if rotate else Matrix.Translation(off)@local
        obj=_cube(prefix+name,(0,0,0),size,mat,.0008)
        obj.matrix_world=world
        proxy={"name":obj.name,"shape":"box","center":list(Vector(center)+(Vector((0,0,0)) if rotate else off)),
               "size":list(size),"rotation":[list(row) for row in Matrix.Rotation(angle,3,"Z")],
               "intended_contact":contact,"frame":"part_local" if rotate else "world"}
        if rotate:
            rotating.append({"object":obj,"local_matrix":local.copy()});rotating_proxies.append(proxy)
        else:static.append(obj);static_proxies.append(proxy)
        if contact:contacts.append({"name":obj.name,"contact":contact})
        return obj
    def cylinder(name,center,radius,depth,mat,contact=None,rotate=False,vertices=32):
        local=Matrix.Translation(Vector(center))
        world=Matrix.Translation(off+lift)@local if rotate else Matrix.Translation(off)@local
        obj=_cylinder(prefix+name,(0,0,0),radius,depth,mat,vertices)
        obj.matrix_world=world
        proxy={"name":obj.name,"shape":"cylinder","center":list(Vector(center)+(Vector((0,0,0)) if rotate else off)),
               "radius":radius,"height":depth,"axis":[0,0,1],"intended_contact":contact,
               "frame":"part_local" if rotate else "world"}
        if rotate:
            rotating.append({"object":obj,"local_matrix":local.copy()});rotating_proxies.append(proxy)
        else:static.append(obj);static_proxies.append(proxy)
        if contact:contacts.append({"name":obj.name,"contact":contact})
        return obj
    def toe(name,x_inner,x_outer,y):
        # One-piece low toe clamp; underside touches the existing plate top.
        length=abs(x_outer-x_inner)+.026
        box(name+" toe",((x_inner+x_outer)/2,y,t+.006),(length,.018,.012),m["steel"],"baseplate top z=thickness")
        cylinder(name+" support heel",(x_outer,y,t/2),.010,t,m["steel"],"table top z=0")
        cylinder(name+" threaded stud",(x_outer,y,(t+.025)/2),.0035,t+.025,black)
        cylinder(name+" hex lock nut",(x_outer,y,t+.017),.007,.008,black,vertices=6)
    if family=="pipe_circle_v5":
        # R=.105 and z=[0,.12] exactly match the collision envelope already
        # used for planning. The rotor's invariant swept body is inside it.
        cylinder("positioner gearbox",(0,0,.043),.092,.086,frame,"table top z=0")
        cylinder("positioner bearing ring",(0,0,.0955),.105,.019,m["steel"])
        cylinder("rotating faceplate",(0,0,-.0075),.105,.015,m["steel"],"flange underside local z=0",True,64)
        # A useful audit proxy covers the stationary + invariant rotor body.
        static_proxies=[{"name":prefix+"positioner full body envelope","shape":"cylinder",
                         "center":list(off+Vector((0,0,.06))),"radius":.105,"height":.12,
                         "axis":[0,0,1],"frame":"world","intended_contact":"table at z=0; flange underside at z=.12"}]
        flange_r=float(max(abs(base_min[0]),abs(base_max[0])))
        for j,a in enumerate((0,math.tau/3,2*math.tau/3)):
            radial=Vector((math.cos(a),math.sin(a),0))
            heel=radial*(flange_r+.020)
            toe_c=radial*(flange_r+.002)
            box(f"rotating flange jaw {j}",(toe_c.x,toe_c.y,t+.005),(.036,.016,.010),m["steel"],"flange top local z=thickness",True,a)
            box(f"rotating jaw heel {j}",(heel.x,heel.y,-.002),(.020,.018,.014),black,None,True,a)
            cylinder(f"rotating jaw screw {j}",(heel.x,heel.y,t+.013),.004,.009,black,None,True,6)
        for j in range(8):
            a=j*math.tau/8
            cylinder(f"rotor indexed bolt {j}",(.095*math.cos(a),.095*math.sin(a),.0005),.003,.001,black,None,True,6)
        # Index stripe makes true uninterrupted rotation visually observable.
        box("rotor index stripe",(.083,0,.0003),(.018,.003,.0006),m.get("red",black),None,True)
    elif family=="butt_full_v5":
        width=float(base_max[0]-min(v[:,0].min() for v in components))
        outer=float(max(v[:,0].max() for v in components))+.037
        inner=min(.082,outer-.055)
        half_length=abs(float(base_max[1]))
        for side in (-1,1):
            for j,y in enumerate((-.48*half_length,.48*half_length)):
                toe(f"butt clamp {side} {j}",side*inner,side*outer,y)
    elif family=="tee_full_v5":
        xmax=float(base_max[0]);yhold=float(base_max[1])*.65
        for j,y in enumerate((-yhold,yhold)):toe(f"tee base clamp {j}",xmax-.026,xmax+.035,y)
        web=components[1];right=float(web[:,0].max());half_y=float(abs(web[:,1]).max())
        # A small positive-X backstop touches only the un-welded web face.
        box("tee upright backstop",(right+.006,half_y*.30,t+.014),(.012,.018,.028),m["steel"],"upright positive-X face and baseplate top")
    elif family=="curved_rib_full_v5":
        xmax=float(base_max[0]);yhold=float(base_max[1])*.68
        for j,y in enumerate((-yhold,yhold)):toe(f"curved base clamp {j}",xmax-.028,xmax+.035,y)
        ri=float(metadata["seam_definition"]["radius_m"])-t
        cylinder("curved rib tangent locator",(-ri+.006,0,t+.014),.006,.028,m["steel"],"tangent to inner rib at local angle pi; baseplate top")
    else:raise ValueError("Unsupported V5 workholding family: "+family)
    return {"part_id":part_id,"family":family,"static_objects":static,"static_proxies":static_proxies,
            "rotating_objects":rotating,"rotating_proxies":rotating_proxies,"contact_surfaces":contacts,
            "part_translation_m":list(lift),"offset":list(offset),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "rotation_contract":"rotating object matrix_world = state.part_transform @ local_matrix"}


def build_dresspack_connector(trajectory,offset=(0,0,0),materials=None):
    """Render the exact link-local service coupler used by the cable audit.

    Returns robot-style (object, link_name, local_matrix) records. The original
    CAD grip port needs no extra geometry. Every new side port is precisely the
    validated R11 mm cylinder between the returned start/end coordinates.
    """
    provider=importlib.import_module(type(trajectory).__module__)
    dresspack_attachment=provider.dresspack_attachment
    state=trajectory.sample(0)
    port,normal,spec=dresspack_attachment(state)
    result={"objects":[],"attached_proxies":[],"attachment":spec}
    if "start_local_m" not in spec:return result
    start,end=Vector(spec["start_local_m"]),Vector(spec["end_local_m"])
    axis=(end-start).normalized();length=(end-start).length;center=(start+end)/2
    mat=materials["steel"] if materials else material("V5 service coupler stainless",(.29,.31,.32),.82,.30)
    obj=_cylinder("V5 dresspack service coupler "+trajectory.part_id,(0,0,0),spec["radius_m"],length,mat,32)
    local=Matrix.Translation(center)@Vector((0,0,1)).rotation_difference(axis).to_matrix().to_4x4()
    world=Matrix(state.frames[spec["frame"]].tolist())@local
    world.translation+=Vector(offset);obj.matrix_world=world
    result["objects"].append((obj,spec["frame"],local))
    result["attached_proxies"].append({"name":obj.name,"frame":spec["frame"],"shape":"cylinder",
        "center":list(center),"axis":list(axis),"radius":spec["radius_m"],"height":length,
        "start_local_m":list(start),"end_local_m":list(end),"intended_contact":"adapter first end on wrist housing; displayed cable joins outer end"})
    return result


def build_overhead_station(metadata,offset=(0,0,0),materials=None,floor_z=-.82):
    """Floor-supported portal and physically fastened inverted workcell.

    This is a geometric engineering study. Nominal fastening patterns are
    visualization geometry, not IIMT load/bolt approval or structural FEA.
    The elevated fixture deck stays within the planner's z1.6..1.69 envelope.
    """
    import numpy as np
    m=materials
    if m is None:raise ValueError("Pass build_factory()['materials'] for the overhead station")
    off=Vector(offset);T=Matrix(metadata.get("cell_transform",[[-1,0,0,0],[0,1,0,0],[0,0,-1,1.6],[0,0,0,1]]))
    base=T@Vector((-.5,0,.018,1));base=Vector(base[:3])
    part_matrix=Matrix(metadata.get("part_cell_transform",[[1,0,0,0],[0,1,0,0],[0,0,1,1.05],[0,0,0,1]]))
    prefix="V5 Overhead "+metadata["id"]+" "
    objects=[];proxies=[];guides=[];connections=[]
    def box(name,center,size,mat,contact=None):
        center=Vector(center)+off;obj=_cube(prefix+name,center,size,mat,.002)
        objects.append(obj);proxies.append({"name":obj.name,"shape":"box","center":list(center),"size":list(size),
            "rotation":[[1,0,0],[0,1,0],[0,0,1]],"frame":"world","intended_contact":contact})
        return obj
    def span(name,start,end,radius,mat,contact=None,vertices=24):
        a,b=Vector(start)+off,Vector(end)+off;obj=_span(prefix+name,a,b,radius,mat,vertices)
        objects.append(obj);proxies.append({"name":obj.name,"shape":"cylinder","center":list((a+b)/2),
            "radius":radius,"height":(b-a).length,"axis":list((b-a).normalized()),"frame":"world","intended_contact":contact})
        return obj
    for x in (-.95,.95):
        for y in (-.85,.85):
            box("independent portal column",(x,y,(floor_z+.025+1.69)/2),(.10,.10,1.69-floor_z-.025),m["frame"])
            box("floor anchor baseplate",(x,y,floor_z+.0125),(.26,.26,.025),m["steel"],"floor z=-.82")
            for dx in (-.095,.095):
                for dy in (-.095,.095):span("floor anchor hex head",(x+dx,y+dy,floor_z+.025),(x+dx,y+dy,floor_z+.041),.010,m["steel"],vertices=6)
            # Actual welded triangular knee plates, rather than floating props.
            direction=-1 if x>0 else 1
            v=[(x,y-.006,1.48),(x,y-.006,1.69),(x+direction*.20,y-.006,1.69),
               (x,y+.006,1.48),(x,y+.006,1.69),(x+direction*.20,y+.006,1.69)]
            mesh=bpy.data.meshes.new(prefix+"gusset mesh");mesh.from_pydata(v,[],[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)]);mesh.update()
            obj=bpy.data.objects.new(prefix+"welded knee gusset",mesh);bpy.context.collection.objects.link(obj);obj.location=off;_assign(obj,m["frame"]);objects.append(obj)
            low=np.asarray(v).min(0)+np.asarray(off);high=np.asarray(v).max(0)+np.asarray(off)
            proxies.append({"name":obj.name,"shape":"box","center":((low+high)/2).tolist(),"size":(high-low).tolist(),"frame":"world"})
    for y in (-.85,.85):box("portal transverse crossbeam",(0,y,1.75),(2.0,.12,.12),m["frame"])
    for x in (-.95,.95):box("portal longitudinal tie beam",(x,0,1.75),(.12,1.80,.12),m["frame"])
    # A ribbed box fixture is much lighter and more realistic than a90 mm
    # solid slab, while the conservative collision envelope remains unchanged.
    box("elevated fixture top skin",(0,0,1.684),(1.8,1.6,.012),m["steel"])
    for x in (-.84,.84):box("elevated fixture edge rib",(x,0,1.645),(.12,1.6,.09),m["frame"])
    for y in (-.74,.74):box("elevated fixture edge rib",(0,y,1.645),(1.56,.12,.09),m["frame"])
    for y in (-.5,0,.5):box("fixture internal structural web",(0,y,1.65),(1.68,.06,.08),m["frame"])
    box("robot mounting support backing",(base.x,base.y,1.606),(.42,.32,.012),m["steel"])
    mount=box("robot mounting spacer",(base.x,base.y,(base.z+1.6)/2),(.38,.28,1.6-base.z),m["steel"],"own base_link mounting face z=1.582")
    # Four nominal native flange fastenings; eight separate adapter-to-deck
    # fastenings are outside the native73 mm radius CAD base, never invented
    # as eight holes through the robot casting.
    for dx in (-.0467,.0467):
        for dy in (-.0467,.0467):
            span("native flange bolt shaft",(base.x+dx,base.y+dy,1.567),(base.x+dx,base.y+dy,1.604),.003,m["steel"],"native base_link foot fastening only; no rotating shoulder contact")
            span("native flange hex head",(base.x+dx,base.y+dy,1.604),(base.x+dx,base.y+dy,1.612),.0045,m["steel"],"fixed portal backing-side fastening; no rotating shoulder contact",6)
    for dx,dy in ((-.14,-.10),(0,-.10),(.14,-.10),(-.14,0),(.14,0),(-.14,.10),(0,.10),(.14,.10)):
        span("adapter to beam bolt shaft",(base.x+dx,base.y+dy,base.z),(base.x+dx,base.y+dy,1.624),.004,m["steel"])
        span("adapter to beam hex head",(base.x+dx,base.y+dy,base.z-.008),(base.x+dx,base.y+dy,base.z),.008,m["steel"],vertices=6)
    # Only the robot is inverted. The normal upright workpiece is supported
    # from the table by a closed RHS pedestal; its high seam remains entirely
    # independent of the ceiling mounting platform.
    part_z=float(part_matrix.translation.z)
    foot=box("upright pedestal bolted foot",(-.10,0,.006),(.34,.36,.012),m["steel"],"normal table surface z=0")
    for x in (-.128,-.052):box("upright RHS pedestal X wall",(x,0,(.012+part_z)/2),(.004,.12,part_z-.012),m["frame"])
    for y in (-.058,.058):box("upright RHS pedestal Y wall",(-.09,y,(.012+part_z)/2),(.072,.004,part_z-.012),m["frame"])
    box("upright pedestal bottom cap",(-.09,0,.015),(.08,.12,.006),m["steel"])
    box("upright pedestal load bearing top cap",(-.09,0,part_z-.003),(.08,.12,.006),m["steel"],"upper plate underside z=1.05; actual contact x[-.12,-.05]")
    for x in (-.25,.05):
        for y in (-.15,.15):
            span("pedestal locating sleeve in D28 table hole",(x,y,-.065),(x,y,.012),.0138,m["steel"],"locating sleeve inside actual D28 hole")
            span("pedestal through fastener",(x,y,-.065),(x,y,.032),.008,m["steel"],"table and pedestal fixing")
            span("pedestal bearing washer",(x,y,.012),(x,y,.016),.023,m["steel"])
            span("pedestal lock hex head",(x,y,.016),(x,y,.030),.014,m["black"],vertices=6)
    for axis_index in (0,1):
        for sign in (-1,1):
            if axis_index==0:
                edge=-.13 if sign<0 else -.05;tip=edge+sign*.10
                v=[(edge,-.004,.012),(edge,-.004,.21),(tip,-.004,.012),
                   (edge,.004,.012),(edge,.004,.21),(tip,.004,.012)]
            else:
                edge=sign*.06;tip=sign*.155
                v=[(-.094,edge,.012),(-.094,edge,.21),(-.094,tip,.012),
                   (-.086,edge,.012),(-.086,edge,.21),(-.086,tip,.012)]
            mesh=bpy.data.meshes.new(prefix+"pedestal gusset mesh");mesh.from_pydata(v,[],[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)]);mesh.update()
            obj=bpy.data.objects.new(prefix+"upright pedestal anti tipping gusset",mesh);bpy.context.collection.objects.link(obj);obj.location=off;_assign(obj,m["frame"]);objects.append(obj)
            lo=np.asarray(v).min(0)+np.asarray(off);hi=np.asarray(v).max(0)+np.asarray(off)
            proxies.append({"name":obj.name,"shape":"box","center":((lo+hi)/2).tolist(),"size":(hi-lo).tolist(),"frame":"world"})
    t=float(metadata["process_card"]["thickness_m"])
    for sign in (-1,1):
        box("upper plate low hold down toe",(-.105,sign*.0275,part_z+t+.005),(.016,.055,.010),m["steel"],"presses upper plate at negative X onto pedestal cap")
        span("upper hold down heel",(-.105,sign*.045,part_z),(-.105,sign*.045,part_z+t),.008,m["steel"])
        span("upper hold down stud",(-.105,sign*.045,part_z-.005),(-.105,sign*.045,part_z+t+.019),.0035,m["steel"])
        span("upper hold down hex nut",(-.105,sign*.045,part_z+t+.010),(-.105,sign*.045,part_z+t+.017),.006,m["black"],vertices=6)
    # Back-side mechanical keeper: no free-standing rib and no fixture at the
    # +X root access region. The small top lip acts only at the web's top edge.
    box("upright rib backstop mast",(-.055,.040,part_z+.030),(.008,.016,.090),m["steel"],"lower15mm welded to pedestal wall, outside workpiece y extent")
    box("upright rib rear locating elbow",(-.055,.020,part_z+.033),(.008,.048,.008),m["steel"])
    box("upright rib rear locating arm",(-.031,0,part_z+.033),(.056,.012,.008),m["steel"],"touches web negative X face x=-.003")
    box("upright rib top keeper elbow",(-.055,.020,part_z+.067),(.008,.048,.008),m["steel"])
    box("upright rib top keeper",(-.0275,0,part_z+.067),(.063,.012,.008),m["steel"],"contacts web top z=1.113; root approach remains clear")
    box("upright rib top keeper lip",(.002,0,part_z+.059),(.004,.012,.008),m["steel"],"contacts positive X only at upper8mm of web")
    anchor=off+Vector((base.x,.26,1.432));axis=Vector((0,.29,-.339)).normalized()
    box("hanging cable guide upper plate",(base.x,.26,1.594),(.08,.07,.012),m["frame"])
    for side in (-1,1):box("hanging cable guide fork",(base.x+side*.027,.26,(1.6+1.432)/2),(.010,.020,1.6-1.432),m["frame"])
    ring,meta=_guide_ring(prefix+"open hanging dresspack guide",anchor,axis,m["steel"]);objects.append(ring);meta["cell"]=12;guides.append(meta)
    end=anchor-axis*.038;center=end-Vector((.07,0,0));arc_start=center-axis*.07
    xy_center=Vector((anchor.x-.15,arc_start.y+.07,arc_start.z));xy_start=xy_center-Vector((.07,0,0))
    source=(off.x+1.35,off.y-.72,floor_z+.33);rest=floor_z+.013
    controls=[(source[0],off.y-.425,floor_z+.43),(off.x+1.8,off.y-.15,floor_z+.10),
              (off.x+2.12,off.y+.10,rest),(off.x+2.12,off.y+1.28,rest),
              (off.x+1.14,off.y+1.28,rest),(off.x+1.14,off.y+.98,rest),
              (off.x+1.14,off.y+.98,1.90),(anchor.x-.22,off.y+.98,1.90),
              (anchor.x-.22,off.y+.98,arc_start.z),tuple(xy_start)]
    points=_rounded_path(controls,.07,.025)
    for j in range(1,9):
        a=j*math.pi/16;points.append(tuple(xy_center+Vector((-.07*math.cos(a),-.07*math.sin(a),0))))
    points.extend(_sample_path([points[-1],arc_start])[1:])
    for j in range(1,9):
        a=j*math.pi/16;points.append(tuple(center+Vector((.07*math.sin(a),0,0))-axis*(.07*math.cos(a))))
    points.extend(_sample_path([points[-1],anchor])[1:])
    cable_name="V5 Cell 12 welding source feed";feed_obj=_polyline(cable_name,points,.009,m["black"]);objects.append(feed_obj)
    feed={"name":cable_name,"cell":12,"kind":"welding source feed","radius_m":.009,"points":points,
          "endpoint_attachment":list(anchor),"endpoint_tangent":list(axis),"floor_rest_height_m":rest,
          "continuity":"physical source socket -> outside-table portal riser -> roof guides -> suspended first anchor"}
    for local_x in (.95,.55):
        c=off+Vector((local_x,.98,1.90));ring,meta=_guide_ring(prefix+"open roof feed support",c,(1,0,0),m["steel"]);objects.append(ring);meta["cell"]=12;guides.append(meta)
        span("roof cable guide standoff",(local_x,.85,1.81),(local_x,.98,1.93),.008,m["frame"])
    # The long upright feeder is an actual cable fastened to the portal,
    # rather than an unsupported fine vertical rod beside the structural post.
    for height in (floor_z+.35,.40,1.20):
        c=off+Vector((1.14,.98,height));ring,meta=_guide_ring(prefix+"open vertical feeder clamp",c,(0,0,1),m["steel"])
        objects.append(ring);meta["cell"]=12;meta["cable_radius_m"]=.009;guides.append(meta)
        direction=Vector((.19,.13,0)).normalized();outer=Vector((1.14,.98,height))-direction*.030
        span("portal feeder clamp bracket",(.95,.85,height),outer,.006,m["frame"])
    stub,stub_meta=_socket_stub(prefix+"source feed socket",points[0],Vector(points[1])-Vector(points[0]),source,(.36,.52,.52),.012,m["black"])
    objects.append(stub);connections.append(stub_meta)
    # Include the socket's exact cylinder in the fixture's additional proxies.
    a,b=Vector(stub_meta["housing_entry"]),Vector(stub_meta["cable_endpoint"])
    proxies.append({"name":stub.name,"shape":"cylinder","center":list((a+b)/2),"radius":.012,"height":(b-a).length,"axis":list((b-a).normalized()),"frame":"world"})
    # A bolted copper return lug contacts the pedestal foot. The current path
    # goes through the normal upright conductive fixture, never robot bearings.
    box("upright fixture copper ground lug",(-.225,.12,.026),(.055,.040,.028),m["copper"],"copper lug bolted onto pedestal foot top z=.012")
    span("upright ground lug fixing bolt",(-.215,.12,.012),(-.215,.12,.046),.004,m["steel"])
    span("upright ground lug lock head",(-.215,.12,.040),(-.215,.12,.048),.007,m["steel"],vertices=6)
    ground_end=off+Vector((-.2525,.12,.026));ground_rest=floor_z+.016
    ground_controls=[(source[0],off.y-1.025,floor_z+.32),(source[0]+.10,off.y-1.14,ground_rest),
        (off.x+2.18,off.y-1.14,ground_rest),(off.x+2.18,off.y+1.34,ground_rest),
        (off.x-1.14,off.y+1.34,ground_rest),(off.x-1.14,off.y+.98,ground_rest),
        (off.x-1.14,off.y+.98,.060),(off.x-.34,off.y+.98,.060),
        (off.x-.34,off.y+.12,.060),(off.x-.29,off.y+.12,.026),tuple(ground_end)]
    ground_points=_rounded_path(ground_controls,.075,.025)
    # Preserve the last straight cap at its specified clamp interface.
    ground_points[-1]=tuple(ground_end)
    ground_name="V5 Cell 12 ground lead"
    objects.append(_polyline(ground_name,ground_points,.012,m["black"]))
    ground={"name":ground_name,"cell":12,"kind":"ground lead","radius_m":.012,"points":ground_points,
        "endpoint_attachment":list(ground_end),"floor_rest_height_m":ground_rest,
        "current_path":"source return -> bolted copper foot lug -> upright steel pedestal/cap -> high workpiece; bypasses robot bearings"}
    stub,stub_meta=_socket_stub(prefix+"ground return source socket",ground_points[0],Vector(ground_points[1])-Vector(ground_points[0]),source,(.36,.52,.52),.015,m["black"])
    objects.append(stub);connections.append(stub_meta)
    a,b=Vector(stub_meta["housing_entry"]),Vector(stub_meta["cable_endpoint"])
    proxies.append({"name":stub.name,"shape":"cylinder","center":list((a+b)/2),"radius":.015,"height":(b-a).length,"axis":list((b-a).normalized()),"frame":"world"})
    certificate=[{"name":prefix+"elevated fixture conservative envelope","kind":"table",
                  "min":list(off+Vector((-.9,-.8,1.6))),"max":list(off+Vector((.9,.8,1.69)))}]
    for proxy in proxies:
        if proxy["shape"]=="box" and ("portal column" in proxy["name"] or "floor anchor baseplate" in proxy["name"] or "upright pedestal bolted foot" in proxy["name"]):
            center,size=Vector(proxy["center"]),Vector(proxy["size"])
            certificate.append({"name":proxy["name"],"kind":"leg","min":list(center-size/2),"max":list(center+size/2)})
    return {"part_id":metadata["id"],"family":metadata["family"],"offset":list(offset),
            "static_objects":objects,"static_proxies":proxies,"rotating_objects":[],"rotating_proxies":[],
            "contact_surfaces":[{"name":p["name"],"contact":p["intended_contact"]} for p in proxies if p.get("intended_contact")],"part_translation_m":list(part_matrix.translation),
            "part_rotation":"normal upright R=I; only the robot is inverted",
            "workpiece_support_path":"upper plate -> pedestal cap -> four RHS walls -> anti-tip foot/bolts -> perforated worktable -> table frame/legs -> floor",
            "cables":[feed,ground],"cable_guides":guides,"source_connections":connections,
            "certificate_obstacles":certificate,
            "robot_mount_contact_names":[mount.name]+[p["name"] for p in proxies if "native flange" in p["name"]],
            "mount_scope":"geometry/collision study; nominal4native +8adapter fastenings, no manufacturer approval/load rating/FEA",
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def merge_workholding_metadata(factory,holdings,metadata_dir=None):
    """Append special station cables/guides and export the exact final layout."""
    target=Path(metadata_dir) if metadata_dir else Path(__file__).resolve().parent/"visuals/v5"
    target.mkdir(parents=True,exist_ok=True)
    cables=list(factory["cable_metadata"]);guides=list(factory.get("cable_guides",[]))
    connections=list(factory.get("source_connections",[]));obstacles=list(factory["certificate_obstacles"])
    for holding in holdings:
        cables.extend(holding.get("cables",[]));guides.extend(holding.get("cable_guides",[]))
        connections.extend(holding.get("source_connections",[]));obstacles.extend(holding.get("certificate_obstacles",[]))
    validation=validate_cables(cables,obstacles,factory["floor_z"])
    if not validation["passes"]:raise RuntimeError("Final station lead check failed: "+json.dumps([r for r in validation["cables"] if not r["passes"]]))
    factory.update(cable_metadata=cables,cable_guides=guides,source_connections=connections,cable_validation=validation)
    (target/"static_cables.json").write_text(json.dumps({"cables":cables,"obstacles":obstacles},indent=2),encoding="utf-8")
    (target/"cable_validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    (target/"cable_guides.json").write_text(json.dumps({"guides":guides,"source_connections":connections,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding="utf-8")
    excluded={"static_objects","rotating_objects"}
    serial=[{k:v for k,v in holding.items() if k not in excluded} for holding in holdings]
    (target/"workholding_proxies.json").write_text(json.dumps({"fixtures":serial},indent=2),encoding="utf-8")
    return validation


def build_factory(cell_offsets,floor_z=-.82,table_z=0.,seed=27,*,quality="preview",metadata_dir=None,robot_bases=None,overhead_cells=()):
    offsets=[Vector(v) for v in cell_offsets]
    if not offsets:raise ValueError("At least one cell is required")
    # The canonical16-cell order interleaves butt/T/pipe/curved families.
    # Curved robots have a validated120 mm rearward base offset to give their
    # real moving dress pack clearance. Explicit bases support other layouts.
    bases=[Vector(v) for v in robot_bases] if robot_bases is not None else [Vector((-.62 if i%4==3 else -.5,0,.018)) for i in range(len(offsets))]
    if len(bases)!=len(offsets):raise ValueError("robot_bases must match cell_offsets")
    overhead_set=set(overhead_cells)
    rng=random.Random(seed)
    mx=min(v.x for v in offsets)-3.0;xx=max(v.x for v in offsets)+3.0
    my=min(v.y for v in offsets)-3.4;yy=max(v.y for v in offsets)+3.6
    cx,cy=(mx+xx)/2,(my+yy)/2
    roof=floor_z+7.0
    m={"floor":_floor_material("V5 | worn graphite epoxy",(.085,.095,.102)),
       "green":_floor_material("V5 | green pedestrian epoxy",(.024,.15,.065)),
       "wall":material("V5 | warm white walls",(.69,.70,.67),0,.78,.06),
       "lower":material("V5 | grey lower wall band",(.16,.18,.19),0,.60,.08),
       "classroom":material("V5 | classroom grey interior paint",(.19,.22,.24),0,.78,.05),
       "frame":material("V5 | black painted structure",(.035,.043,.048),.48,.43,.12),
       "black":material("V5 | black rubber polymer",(.014,.018,.021),.02,.58,.05),
       "steel":material("V5 | machined brushed steel",(.26,.28,.29),.80,.33,.19),
       "red":material("V5 | red powder coated table legs",(.41,.022,.027),.2,.32,.12),
       "navy":material("V5 | JITRI navy lettering",(.009,.034,.15),.08,.4),
       "yellow":material("V5 | safety yellow floor paint",(.8,.43,.028),0,.38,.12),
       "ivory":material("V5 | ivory office furniture",(.66,.67,.62),.1,.36,.05),
       "lamp":material("V5 | opal lamp lenses",(.94,.96,1),0,.2,emission=5),
       "glass":_glass(),"copper":material("V5 | brass connectors",(.41,.23,.07),.8,.32),
       "source":material("V5 | welding source forest green",(.035,.16,.11),.26,.37,.1),
       "screen":material("V5 | controller display",(.025,.080,.115),.2,.18,emission=.12)}
    # Existing calibrated T-joint fixture consumes steel/red/dark slots.
    m["dark"]=m["black"]
    _cube("V5 polished main floor",(cx,cy,floor_z-.12),(xx-mx+1,yy-my+1,.24),m["floor"])
    corridor_x=(sorted(set(round(v.x,3) for v in offsets))[1]+sorted(set(round(v.x,3) for v in offsets))[-2])/2 if len(set(v.x for v in offsets))>=4 else cx
    corridor_width=3.0
    _cube("V5 green central training aisle",(corridor_x,cy,floor_z+.0015),(corridor_width,yy-my-.1,.003),m["green"])
    for side in (-1,1):
        _cube("V5 central yellow aisle border",(corridor_x+side*(corridor_width/2+.055),cy,floor_z+.002),( .11,yy-my-.1,.004),m["yellow"])
    ys=sorted(set(round(v.y,3) for v in offsets))
    cross_y=(ys[len(ys)//2-1]+ys[len(ys)//2])/2 if len(ys)>1 else cy
    for n,yp,width in (("middle",cross_y,1.6),("entrance",my+1.05,1.8)):
        _cube("V5 green cross aisle "+n,(cx,yp,floor_z+.002),(xx-mx-.12,width,.004),m["green"])
        for side in (-1,1):_cube("V5 cross aisle yellow border "+n,(cx,yp+side*(width/2+.045),floor_z+.0025),(xx-mx-.12,.09,.005),m["yellow"])
    # Glazed rooms have an actual opening behind them and visible furnishings.
    glass_bottom=floor_z+.30;glass_top=floor_z+3.35
    for wall,axis,coord,start,end in (("Rear","Y",yy,mx,xx),("West","X",mx,my,yy)):
        width=end-start;mid=(start+end)/2
        door_x=(start+end)/2
        pos=(mid,coord,(roof+glass_top)/2) if axis=="Y" else (coord,mid,(roof+glass_top)/2)
        size=(width,.18,roof-glass_top) if axis=="Y" else (.18,width,roof-glass_top)
        _cube("V5 "+wall+" white upper wall",pos,size,m["wall"])
        if wall=="Rear":
            for a,b in ((start,door_x-.53),(door_x+.53,end)):
                _cube("V5 Rear glazing grey sill",((a+b)/2,coord,(floor_z+glass_bottom)/2),(b-a,.15,glass_bottom-floor_z),m["lower"])
        else:
            _cube("V5 West glazing grey sill",(coord,mid,(floor_z+glass_bottom)/2),(.15,width,glass_bottom-floor_z),m["lower"])
        for k in range(math.ceil(width/2.5)):
            a=start+k*width/math.ceil(width/2.5)
            b=start+(k+1)*width/math.ceil(width/2.5)
            mid=(a+b)/2;h=glass_top-glass_bottom
            center=(mid,coord,(glass_top+glass_bottom)/2) if axis=="Y" else (coord,mid,(glass_top+glass_bottom)/2)
            pane_size=(b-a-.035,.016,h) if axis=="Y" else (.016,b-a-.035,h)
            if wall=="Rear" and a<=door_x<=b:
                door_top=floor_z+2.50;door_bottom=floor_z+.045
                for label,l,r in (("left sidelight",a+.0175,door_x-.53),("right sidelight",door_x+.53,b-.0175)):
                    _cube(f"V5 Rear real glass pane {k} {label}",((l+r)/2,coord,(glass_top+glass_bottom)/2),(r-l,.016,h),m["glass"])
                _cube(f"V5 Rear real glass pane {k} transom",(door_x,coord,(door_top+glass_top)/2),(.94,.016,glass_top-door_top-.045),m["glass"])
                _cube(f"V5 Rear real glass pane {k} door leaf",(door_x,coord-.018,(door_top+door_bottom)/2),(.90,.016,door_top-door_bottom-.035),m["glass"])
                for side in (-1,1):
                    _cube("V5 glazed classroom door jamb",(door_x+side*.50,coord,(floor_z+door_top)/2),(.055,.075,door_top-floor_z),m["frame"])
                _cube("V5 glazed classroom door head",(door_x,coord,door_top),(1.055,.075,.055),m["frame"])
                _span("V5 classroom door handle",(door_x+.34,coord-.075,floor_z+1.00),(door_x+.34,coord-.075,floor_z+1.32),.009,m["steel"])
                for z in (floor_z+1.0,floor_z+1.32):
                    _span("V5 classroom handle standoff",(door_x+.34,coord-.023,z),(door_x+.34,coord-.075,z),.007,m["steel"])
            else:_cube(f"V5 {wall} real glass pane {k}",center,pane_size,m["glass"])
            postcenter=(a,coord,(glass_top+glass_bottom)/2) if axis=="Y" else (coord,a,(glass_top+glass_bottom)/2)
            _glazing_mullion(f"V5 {wall} glazing mullion {k}",axis,postcenter,h+.15,m["frame"],m["black"])
        for z in (glass_bottom,glass_top):
            center=((start+end)/2,coord,z) if axis=="Y" else (coord,(start+end)/2,z)
            size=(width,.07,.055) if axis=="Y" else (.07,width,.055)
            if wall=="Rear" and z==glass_bottom:
                for a,b in ((start,door_x-.53),(door_x+.53,end)):
                    _cube("V5 Rear glazing lower rail",((a+b)/2,coord,z),(b-a,.07,.055),m["frame"])
            else:_cube("V5 "+wall+" glazing rail",center,size,m["frame"])
    # External room envelopes are farther than the glass and create depth.
    _cube("V5 rear classroom floor",(cx,yy+1.7,floor_z-.06),(xx-mx,3.4,.12),m["floor"])
    _cube("V5 rear classroom wall",(cx,yy+3.3,floor_z+1.8),(xx-mx,.15,3.6),m["classroom"])
    _cube("V5 west classroom floor",(mx-1.6,cy,floor_z-.06),(3.2,yy-my,.12),m["floor"])
    _cube("V5 west classroom wall",(mx-3.2,cy,floor_z+1.8),(.15,yy-my,3.6),m["classroom"])
    # Enclose the rooms physically: open-topped boxes admitted full world
    # illumination and made the glass read as an opaque bright grey sheet.
    room_roof=glass_top+.12
    _cube("V5 rear classroom ceiling",(cx,yy+1.7,room_roof),(xx-mx,3.4,.12),m["ivory"])
    _cube("V5 west classroom ceiling",(mx-1.6,cy,room_roof),(3.2,yy-my,.12),m["ivory"])
    for px in (mx,xx):_cube("V5 rear classroom end wall",(px,yy+1.7,(floor_z+room_roof)/2),(.15,3.4,room_roof-floor_z),m["classroom"])
    for py in (my,yy):_cube("V5 west classroom end wall",(mx-1.6,py,(floor_z+room_roof)/2),(3.2,.15,room_roof-floor_z),m["classroom"])
    _cube("V5 rear classroom lower band",(cx,yy+3.215,floor_z+.48),(xx-mx,.015,.96),m["lower"])
    _cube("V5 west classroom lower band",(mx-3.115,cy,floor_z+.48),(.015,yy-my,.96),m["lower"])
    for i in range(5):
        _desk(f"V5 rear classroom desk {i}",(mx+1.7+i*(xx-mx-3.4)/4,yy+1.6,floor_z),m)
        _chair(f"V5 rear classroom chair {i}",(mx+1.7+i*(xx-mx-3.4)/4,yy+2.3,floor_z),m)
    for i in range(4):_desk(f"V5 west classroom desk {i}",(mx-1.8,my+2+i*(yy-my-4)/3,floor_z),m)
    for i,px in enumerate((mx+(xx-mx)*.19,cx,mx+(xx-mx)*.81)):
        _cube(f"V5 rear classroom storage cabinet {i}",(px,yy+2.87,floor_z+.9),(.92,.44,1.80),m["frame"],.008)
        for side in (-1,1):
            _cube(f"V5 classroom cabinet door {i}",(px+side*.224,yy+2.642,floor_z+.9),(.442,.018,1.72),m["classroom"],.003)
            _span(f"V5 classroom cabinet handle {i}",(px+side*.045,yy+2.615,floor_z+.84),(px+side*.045,yy+2.615,floor_z+1.04),.006,m["steel"])
    # The camera remains inside y=-3.4. A genuine front wall and glazed
    # entrance therefore appear in rear/side reflections instead of an open
    # stage reflecting a uniform world environment behind the camera.
    entrance_top=floor_z+2.80
    _cube("V5 front perimeter upper wall",(cx,my,(roof+entrance_top)/2),(xx-mx,.18,roof-entrance_top),m["wall"])
    for a,b in ((mx,corridor_x-1.25),(corridor_x+1.25,xx)):
        _cube("V5 front perimeter side wall",((a+b)/2,my,(floor_z+entrance_top)/2),(b-a,.18,entrance_top-floor_z),m["wall"])
        _cube("V5 front perimeter grey band",((a+b)/2,my+.10,floor_z+.48),(b-a,.025,.96),m["lower"])
    for side in (-1,1):
        _cube("V5 entrance door jamb",(corridor_x+side*1.19,my,(floor_z+entrance_top)/2),(.065,.09,entrance_top-floor_z),m["frame"])
        _cube(f"V5 entrance real glass pane {side}",(corridor_x+side*.575,my+.012,(floor_z+.045+entrance_top-.055)/2),(1.10,.016,entrance_top-floor_z-.10),m["glass"])
        _span("V5 entrance push handle",(corridor_x+side*.12,my+.075,floor_z+1.02),(corridor_x+side*.12,my+.075,floor_z+1.28),.009,m["steel"])
    _cube("V5 entrance central mullion",(corridor_x,my,(floor_z+entrance_top)/2),(.055,.075,entrance_top-floor_z),m["frame"])
    _cube("V5 entrance door header",(corridor_x,my,entrance_top),(2.50,.09,.065),m["frame"])
    # East wall has daylight windows; lower band follows the photo references.
    _cube("V5 east white upper wall",(xx,cy,(roof+3.275)/2),(.18,yy-my,roof-3.275),m["wall"])
    _cube("V5 east white window sill wall",(xx,cy,(floor_z+.925)/2),(.18,yy-my,.925-floor_z),m["wall"])
    _cube("V5 east grey lower wall",(xx-.10,cy,floor_z+.48),(.025,yy-my,.96),m["lower"])
    lights=[]
    for j,px in enumerate((mx+(xx-mx)*.25,mx+(xx-mx)*.75)):
        _cube(f"V5 rear classroom actual ceiling lamp {j}",(px,yy+1.7,room_roof-.075),(1.0,.25,.025),m["lamp"])
        lights.append(_area(f"V5 dim rear classroom light {j}",(px,yy+1.7,room_roof-.095),(1.0,.25),18,(1,.94,.85)))
    for j,py in enumerate((my+(yy-my)*.25,my+(yy-my)*.75)):
        _cube(f"V5 west classroom actual ceiling lamp {j}",(mx-1.6,py,room_roof-.075),(.25,1.0,.025),m["lamp"])
        lights.append(_area(f"V5 dim west classroom light {j}",(mx-1.6,py,room_roof-.095),(.25,1.0),14,(.89,.94,1)))
    for i in range(5):
        y=my+2+i*(yy-my-4)/4
        # A perimeter frame leaves the entire pane genuinely transmissive.
        for side in (-1,1):
            _cube(f"V5 east window jamb {i}",(xx-.06,y+side*1.115,2.1),(.10,.07,2.35),m["frame"])
            _cube(f"V5 east window head sill {i}",(xx-.06,y,2.1+side*1.14),(.10,2.3,.07),m["frame"])
        _cube(f"V5 east daylight glazing {i}",(xx-.02,y,2.1),(.016,2.16,2.20),m["glass"])
        lights.append(_area(f"V5 east window daylight {i}",(xx+.20,y,2.1),(2.0,2.1),420,(.73,.84,1),(cx,y,.5)))
    window_centres=[my+2+i*(yy-my-4)/4 for i in range(5)]
    bounds=[my]+[v+d for v in window_centres for d in (-1.15,1.15)]+[yy]
    for i in range(0,len(bounds)-1,2):
        a,b=bounds[i:i+2]
        if b>a:_cube(f"V5 east wall pier {i}",(xx,(a+b)/2,2.1),(.18,b-a,2.35),m["wall"])
    # A real service courtyard exists beyond the east windows. Its thick
    # masonry wall and slab provide a spatially consistent diffuse exterior,
    # rather than a camera-facing reflection card or a baked window image.
    _cube("V5 exterior courtyard slab",(xx+2.8,cy,floor_z-.12),(4.6,yy-my+1,.24),m["floor"])
    _cube("V5 exterior courtyard masonry wall",(xx+4.6,cy,floor_z+2.8),(.22,yy-my+1,5.6),m["wall"])
    _cube("V5 exterior courtyard wall coping",(xx+4.6,cy,floor_z+5.62),(.34,yy-my+1,.08),m["ivory"])
    for i in range(6):
        yp=my+i*(yy-my)/5
        _cube(f"V5 exterior masonry pier {i}",(xx+4.45,yp,floor_z+2.8),(.12,.22,5.6),m["ivory"])
    # Slender white structural piers and exposed open black ceiling services.
    _cube("V5 dark roof deck",(cx,cy,roof+.13),(xx-mx+.3,yy-my+.3,.2),m["frame"])
    for j,y in enumerate([my+(yy-my)*i/4 for i in range(5)]):
        _ibox(f"V5 transverse I beam {j}",(cx,y,roof-.3),xx-mx,.27,.46,m["frame"])
        for x in (mx+.12,xx-.12):
            _cube(f"V5 white structural pier {j}",(x,y,floor_z+3.4),(.26,.32,6.8),m["wall"])
            _cube(f"V5 pier grey base {j}",(x,y,floor_z+.48),(.28,.34,.96),m["lower"])
    for i in range(8):
        x=mx+.4+i*(xx-mx-.8)/7
        _cube(f"V5 longitudinal ceiling joist {i}",(x,cy,roof-.13),(.11,yy-my,.23),m["frame"])
    for side in (-1,1):
        x=corridor_x+side*2.2
        _span("V5 exposed ventilation trunk",(x,my,roof-.66),(x,yy,roof-.66),.19,m["frame"],24)
        _cube("V5 overhead cable tray",(x+side*.4,cy,roof-.80),(.28,yy-my,.10),m["frame"])
        for j in range(5):
            y=my+j*(yy-my)/4
            _cylinder("V5 duct coupling band",(x,y,roof-.66),.197,.055,m["steel"],24,(0,1,0))
    # Modest navy wall text, matching the educational setting instead of a billboard.
    sign_z=4.02
    _text("V5 集萃智造焊接训练场","集萃智造焊接训练场",(cx,yy-.115,sign_z),.6,m["navy"],5.8,True)
    _text("V5 English hall sign","JITRI · WELDING TRAINING CENTER",(cx,yy-.116,sign_z-.50),.12,m["navy"],4.7,True)
    _text("V5 process wall label","工艺教学  /  机器人实训  /  过程验证",(cx,yy-.117,sign_z-1.00),.15,m["navy"],3.6,True)
    # A visible strip and pendant alternation, with suspension rods as in photos.
    for j,y in enumerate(ys):
        for k,x in enumerate(sorted(set(round(v.x,3) for v in offsets))):
            z=roof-1.18
            _cube(f"V5 strip light housing {j} {k}",(x,y,z),(1.90,.16,.06),m["frame"])
            _cube(f"V5 strip light lens {j} {k}",(x,y,z-.036),(1.82,.12,.012),m["lamp"])
            for dx in (-.78,.78):_span("V5 strip suspension",(x+dx,y,z),(x+dx,y,roof-.1),.004,m["frame"])
            lights.append(_area(f"V5 strip illumination {j} {k}",(x,y,z-.05),(1.82,.12),205,(.95,.96,1)))
        z=roof-1.28
        _cylinder(f"V5 central pendant shade {j}",(corridor_x,y,z),.20,.15,m["frame"],32)
        _cylinder(f"V5 central pendant lens {j}",(corridor_x,y,z-.082),.177,.012,m["lamp"],32)
        _span("V5 pendant suspension",(corridor_x,y,z),(corridor_x,y,roof-.1),.004,m["frame"])
        lights.append(_area(f"V5 pendant illumination {j}",(corridor_x,y,z-.095),(.34,.34),120,(1,.94,.84)))
    # The robot mount retains the calibrated18 mm reference base offset.
    cables=[];obstacles=[];proxy_boxes=[];guide_rings=[];source_connections=[]
    xs=sorted(set(round(v.x,3) for v in offsets))
    for i,off in enumerate(offsets):
        x,y,z=off;z+=table_z
        def at(a,b,c):return (x+a,y+b,z+c)
        _table(f"V5 Cell {i:02} perforated table",(x,y,z),m["steel"])
        obstacles.append({"name":f"V5 Cell {i:02} table slab","kind":"table","min":[x-.9,y-.8,z-.09],"max":[x+.9,y+.8,z]})
        base=bases[i]
        if i not in overhead_set:
            _cube(f"V5 Cell {i:02} robot mounting spacer",at(base.x,base.y,base.z/2),(.20,.20,base.z),m["steel"],.001)
            for bx in (-.084,.084):
                for by in (-.084,.084):_cylinder(f"V5 Cell {i:02} robot mount bolt",at(base.x+bx,base.y+by,base.z+.003),.0055,.006,m["black"],6)
        anchor=Vector(at(base.x,base.y+.26,base.z+.15))
        guide_axis=Vector((0,.29,.339)).normalized()
        if i not in overhead_set:
            _cube(f"V5 Cell {i:02} cable guide foot",at(base.x,base.y+.26,.006),(.08,.07,.012),m["frame"],.002)
            for side in (-1,1):
                _cube(f"V5 Cell {i:02} cable guide fork",at(base.x+side*.027,base.y+.26,(base.z+.15+.012)/2),(.010,.020,base.z+.15-.012),m["frame"],.001)
            ring,ring_meta=_guide_ring(f"V5 Cell {i:02} open dresspack guide ring",anchor,guide_axis,m["steel"])
            ring_meta["cell"]=i;ring_meta["cable_radius_m"]=.009;guide_rings.append(ring_meta)
        for lx in (-.72,.72):
            for ly in (-.62,.62):
                bottom=floor_z+.06;top=z-.09
                _cylinder(f"V5 Cell {i:02} red table leg",(x+lx,y+ly,(bottom+top)/2),.041,top-bottom,m["red"],24)
                _cylinder(f"V5 Cell {i:02} adjustable foot",(x+lx,y+ly,floor_z+.03),.065,.06,m["frame"],20)
                obstacles.append({"name":f"V5 Cell {i:02} leg {lx} {ly}","kind":"leg",
                                  "min":[x+lx-.065,y+ly-.065,floor_z],"max":[x+lx+.065,y+ly+.065,z-.09]})
        for lx in (-.72,.72):_cube(f"V5 Cell {i:02} lower brace",(x+lx,y,floor_z+.18),(.03,1.25,.03),m["frame"])
        for py in (-1.35,1.35):_cube(f"V5 Cell {i:02} workstation boundary",(x,y+py,floor_z+.002),(2.9,.045,.004),m["yellow"])
        # Accessories occupy service strips away from the central corridor.
        column=xs.index(round(x,3));side=1 if column%2==0 else -1
        sx=x+side*1.38
        _desk(f"V5 Cell {i:02} operator desk",(sx,y+.15,floor_z),m)
        _chair(f"V5 Cell {i:02} operator chair",(sx,y+.83,floor_z),m)
        source=(x+side*1.35,y-.72,floor_z+.33)
        _cube(f"V5 Cell {i:02} welding source",source,(.36,.52,.52),m["source"],.018)
        _cube(f"V5 Cell {i:02} source front panel",(source[0],y-.987,floor_z+.34),(.30,.015,.40),m["frame"])
        _cube(f"V5 Cell {i:02} source display",(source[0],y-.998,floor_z+.45),(.13,.004,.055),m["screen"])
        for k in range(6):_cube(f"V5 Cell {i:02} cooling grille",(source[0],y-.998,floor_z+.17+k*.023),(.23,.007,.006),m["black"])
        for dx in (-.12,.12):
            for dy in (-.18,.18):_cylinder(f"V5 Cell {i:02} source wheel",(source[0]+dx,source[1]+dy,floor_z+.043),.043,.03,m["black"],12,(1,0,0))
        bottle=(x+side*1.75,y+1.12)
        _cylinder(f"V5 Cell {i:02} gas cylinder",(*bottle,floor_z+.59),.115,1.18,m["frame"],24)
        _cylinder(f"V5 Cell {i:02} gas shoulder",(*bottle,floor_z+1.18),.085,.09,m["frame"],24)
        _cylinder(f"V5 Cell {i:02} gas valve",(*bottle,floor_z+1.27),.022,.10,m["copper"],16)
        _cube(f"V5 Cell {i:02} white cylinder label",(bottle[0],bottle[1]-.116,floor_z+.79),(.13,.008,.18),m["ivory"])
        # Small real station placards, legible close up and visually secondary.
        _cylinder(f"V5 Cell {i:02} placard base",(x+.99,y-1.0,floor_z+.018),.12,.036,m["steel"],24)
        _span(f"V5 Cell {i:02} placard pole",(x+.99,y-1.0,floor_z+.036),(x+.99,y-1.0,.24),.012,m["steel"])
        _cube(f"V5 Cell {i:02} station placard",(x+.99,y-1.0,.25),(.29,.018,.34),m["ivory"],.003)
        _text(f"V5 Cell {i:02} station name",f"WELD {i+1:02}",(x+.99,y-1.011,.32),.07,m["navy"],.24,True)
        _text(f"V5 Cell {i:02} station detail","机器人焊接实训",(x+.99,y-1.011,.18),.04,m["navy"],.23,True)
        # Front-edge earth connector is outside the table's solid envelope.
        if i not in overhead_set:_cube(f"V5 Cell {i:02} earth clamp",(x+side*.65,y-.827,z-.045),(.075,.054,.060),m["copper"],.002)
        radius=.012;floor_center=floor_z+radius+.004
        ground=[(source[0],y-1.025,floor_z+.32),(source[0],y-1.10,floor_z+.13),
                (source[0]+side*.08,y-1.13,floor_center),(x+side*1.14,y-1.19,floor_center),
                (x+side*.89,y-1.12,floor_center),(x+side*.65,y-1.03,floor_center),
                (x+side*.65,y-1.03,z-.18),(x+side*.65,y-.93,z-.075),(x+side*.65,y-.865,z-.045)]
        radius_gas=.008;gas_floor=floor_z+radius_gas+.004
        gas=[(bottle[0]+side*.027,bottle[1],floor_z+1.28),
             (x+side*2.02,y+1.10,floor_z+1.16),(x+side*2.03,y+.95,floor_z+.30),
             (x+side*2.03,y+.70,gas_floor),(x+side*1.91,y+.15,gas_floor),
             (x+side*1.63,y-.18,gas_floor),(source[0],y-.34,gas_floor),
             (source[0],y-.34,floor_z+.20),(source[0],y-.425,floor_z+.36)]
        for suffix,path,r in (("ground lead",ground,radius),("shielding gas hose",gas,radius_gas)):
            if i in overhead_set and suffix=="ground lead":continue
            points=_sample_path(path)
            name=f"V5 Cell {i:02} {suffix}"
            _polyline(name,points,r,m["black"])
            cables.append({"name":name,"cell":i,"kind":suffix,"radius_m":r,"points":points,
                           "interpolation":"POLY, piecewise linear; every segment checked",
                           "floor_rest_height_m":floor_z+r+.004})
            endpoint=points[0] if suffix=="ground lead" else points[-1]
            direction=Vector(points[1])-Vector(points[0]) if suffix=="ground lead" else Vector(points[-2])-Vector(points[-1])
            stub,stub_meta=_socket_stub(f"V5 Cell {i:02} {suffix} source socket",endpoint,direction,source,(.36,.52,.52),r+.003,m["black"])
            source_connections.append(stub_meta)
            if suffix=="shielding gas hose":
                valve_center=(*bottle,floor_z+1.27)
                stub,stub_meta=_socket_stub(f"V5 Cell {i:02} gas valve outlet",points[0],Vector(points[1])-Vector(points[0]),valve_center,(.044,.044,.10),r+.003,m["copper"])
                source_connections.append(stub_meta)
        # One continuous source feed reaches the actual fixed guide anchor.
        # It goes around the service-strip perimeter on the floor, rises
        # outside the table's rear edge, then follows a raised rear route.
        # The two final R70 mm circular bends align exactly with the first
        # moving dress-pack tangent, rather than backtracking at the joint.
        if i in overhead_set:continue
        feed_radius=.009;rest=floor_z+feed_radius+.004
        end=anchor-guide_axis*.038;center=end-Vector((.07,0,0))
        arc_start=center-guide_axis*.07
        xy_center=Vector((anchor.x-.15,arc_start.y+.07,arc_start.z))
        xy_start=xy_center-Vector((.07,0,0))
        feed_knots=[(source[0],y-.425,floor_z+.43),(source[0]+side*.45,y-.15,floor_z+.10),
                    (x+side*2.12,y+.10,rest),(x+side*2.12,y+1.28,rest),
                    (anchor.x-.22,y+1.28,rest),(anchor.x-.22,y+1.0,rest),
                    (anchor.x-.22,y+1.0,arc_start.z),tuple(xy_start)]
        points=_rounded_path(feed_knots,.07,.025)
        for j in range(1,9):
            a=j*math.pi/16;points.append(tuple(xy_center+Vector((-.07*math.cos(a),-.07*math.sin(a),0))))
        points.extend(_sample_path([points[-1],arc_start])[1:])
        for j in range(1,9):
            a=j*math.pi/16;points.append(tuple(center+Vector((.07*math.sin(a),0,0))-guide_axis*(.07*math.cos(a))))
        points.extend(_sample_path([points[-1],anchor])[1:])
        feed_name=f"V5 Cell {i:02} welding source feed"
        _polyline(feed_name,points,feed_radius,m["black"])
        cables.append({"name":feed_name,"cell":i,"kind":"welding source feed","radius_m":feed_radius,
            "points":points,"interpolation":"POLY, explicit bounded circular bends and linear samples",
            "floor_rest_height_m":rest,"final_bend_radius_m":.07,"source_socket":list(feed_knots[0]),
            "endpoint_attachment":list(anchor),"endpoint_tangent":list(guide_axis),
            "continuity":"same endpoint and tangent as moving dresspack first anchor; rear-table route stays above solid slab"})
        stub,stub_meta=_socket_stub(f"V5 Cell {i:02} source feed strain relief",points[0],Vector(points[1])-Vector(points[0]),source,(.36,.52,.52),feed_radius+.003,m["black"])
        source_connections.append(stub_meta)
    # Practical control cabinets and fire protection match the references.
    for j,x in enumerate((mx+1.0,xx-1.0)):
        _cube(f"V5 wall electrical cabinet {j}",(x,yy-.35,floor_z+1.04),(.75,.45,2.08),m["ivory"],.012)
        _cube(f"V5 cabinet door seam {j}",(x,yy-.585,floor_z+1.04),(.006,.01,1.91),m["frame"])
        _text(f"V5 high voltage label {j}","400 V",(x,yy-.595,floor_z+1.42),.11,m["navy"],.3,True)
    # Full fixed station hardware accompanies the exact cable path records;
    # the smaller table/leg list remains the cable clearance certificate input.
    proxy_boxes=export_station_collision_proxies()
    validation=validate_cables(cables,obstacles,floor_z)
    if not validation["passes"]:
        raise RuntimeError("Static lead clearance check failed: "+json.dumps([r for r in validation["cables"] if not r["passes"]]))
    target=Path(metadata_dir) if metadata_dir else Path(__file__).resolve().parent/"visuals"/"v5"
    target.mkdir(parents=True,exist_ok=True)
    (target/"cable_validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    (target/"static_cables.json").write_text(json.dumps({"cables":cables,"obstacles":obstacles},indent=2),encoding="utf-8")
    (target/"cable_guides.json").write_text(json.dumps({"guides":guide_rings,
        "source_connections":source_connections,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding="utf-8")
    (target/"station_static_proxies.json").write_text(json.dumps({
        "source_file":str(Path(__file__).resolve()),
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method":"conservative world AABB of every fixed V5 Cell mesh, excluding cable curves",
        "objects":proxy_boxes},indent=2),encoding="utf-8")
    glazing={"material":"solid dielectric; Principled transmission=1, IOR=1.46, roughness=.008",
             "pane_thickness_m":.016,"pane_geometry":"closed outward-normal cubes; positive scale; no double surfaces",
             "reflection_source":"actual robots, tables, furniture, roof and physical light geometry in the same scene",
             "fake_reflection_textures":False,"reflection_cards":False,
             "openings":"rear/west enclosed classrooms and rear actual glass door; east genuine openings; front perimeter with actual glazed entrance behind camera",
             "daylight_source":"area lights outside the east glazing; no interior floating window lights",
             "shadow_transport":"straight shadow attenuation per surface (.964,.978,.984); camera/glossy/transmission rays use full dielectric",
             "recommended_cycles":{"max_bounces":8,"transmission_bounces":6,"glossy_bounces":4,"transparent_max_bounces":8},
             "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    panes=[o for o in bpy.data.objects if o.type=="MESH" and
           ("real glass pane" in o.name or "east daylight glazing" in o.name)]
    pane_checks=[]
    for pane in panes:
        # The six closed cube faces must point away from the solid's centre.
        normals_ok=all(p.normal.dot(p.center)>0 for p in pane.data.polygons)
        positive_scale=pane.matrix_world.to_3x3().determinant()>0
        pane_checks.append({"name":pane.name,"center":list(pane.location),
                            "dimensions_m":list(pane.dimensions),"faces":len(pane.data.polygons),
                            "outward_normals":normals_ok,"positive_transform":positive_scale,
                            "visible_to_glossy":getattr(pane,"visible_glossy",True),
                            "visible_to_transmission":getattr(pane,"visible_transmission",True)})
    glazing["pane_count"]=len(pane_checks);glazing["panes"]=pane_checks
    glazing["geometry_passes"]=all(p["outward_normals"] and p["positive_transform"] and p["faces"]==6 for p in pane_checks)
    if not glazing["geometry_passes"]:raise RuntimeError("Architectural glazing normals/solid audit failed")
    (target/"glazing_audit.json").write_text(json.dumps(glazing,indent=2),encoding="utf-8")
    return {"materials":m,"lights":lights,"bounds":((mx,my,floor_z),(xx,yy,roof)),
            "sign_target":(cx,yy-.12,sign_z),"hall_center":(cx,cy,.6),"floor_z":floor_z,
            "roof_z":roof,"cell_count":len(offsets),"sign_text":"集萃智造焊接训练场",
            "english_sign":"JITRI · WELDING TRAINING CENTER","reference_files":REFERENCE_FILES,
            "cable_metadata":cables,"proxy_boxes":proxy_boxes,"cable_validation":validation,
            "cable_guides":guide_rings,"table_hole_diameter_m":.028,"table_hole_pitch_m":.1,
            "source_connections":source_connections,
            "glazing_metadata":glazing,
            "robot_base_positions":[list(v) for v in bases],
            "overhead_cells":list(overhead_cells),"certificate_obstacles":obstacles,
            "central_aisle_x":corridor_x,"cross_aisle_y":cross_y,"seed":seed}
