"""Deterministic Blender factory set for the welding showcase.

Geometry is in metres. Each cell offset is the centre of its workpiece, the
table surface is z=0, and the robot remains on its existing calibrated base.
The set is presentation geometry, not a newly validated collision world.
No external textures, add-ons, or network access are required.
"""
from pathlib import Path
import math
import random

import bpy
from mathutils import Vector


_CUBE_MESH = None
_CYLINDERS = {}
_FONT = None


def _material(name, color, metallic=0.0, roughness=0.5, noise=0.0,
              emission=None):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    if noise:
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 38 if metallic else 5
        tex.inputs["Detail"].default_value = 3
        tex.inputs["Roughness"].default_value = 0.72
        geometry = nodes.new("ShaderNodeNewGeometry")
        links.new(geometry.outputs["Position"], tex.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.15
        ramp.color_ramp.elements[0].color = tuple(c * (1-noise) for c in color) + (1,)
        ramp.color_ramp.elements[1].position = 0.85
        ramp.color_ramp.elements[1].color = tuple(min(1, c*(1+noise)) for c in color)+(1,)
        links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16 if metallic else 0.25
        bump.inputs["Distance"].default_value = 0.00025 if metallic else 0.002
        links.new(tex.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def _assign(obj, material):
    # Per-object slot keeps shared primitive meshes cheap without rebinding all.
    if not obj.data.materials:
        obj.data.materials.append(material)
    obj.material_slots[0].link = "OBJECT"
    obj.material_slots[0].material = material
    return obj


def _cube(name, center, size, material, bevel=0):
    global _CUBE_MESH
    if _CUBE_MESH is None or _CUBE_MESH.name not in bpy.data.meshes:
        mesh = bpy.data.meshes.new("FactoryUnitCube")
        mesh.from_pydata([(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),
                          (-.5,-.5,.5),(.5,-.5,.5),(.5,.5,.5),(-.5,.5,.5)], [],
                         [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
        mesh.update()
        _CUBE_MESH = mesh
    obj = bpy.data.objects.new(name, _CUBE_MESH)
    bpy.context.collection.objects.link(obj)
    obj.location = center
    obj.scale = size
    _assign(obj, material)
    # Keep only close-up workbench edges bevelled; distant architecture uses
    # shared geometry and is deliberately cheap enough for a CPU render.
    if bevel:
        obj.data = obj.data.copy()
        for vertex in obj.data.vertices:
            vertex.co.x *= size[0]
            vertex.co.y *= size[1]
            vertex.co.z *= size[2]
        obj.scale = (1,1,1)
        mod = obj.modifiers.new("Machined edge", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj


def _cylinder(name, center, radius, depth, material, vertices=16, direction=None):
    key = (round(radius,6), round(depth,6), vertices)
    mesh = _CYLINDERS.get(key)
    if mesh is None or mesh.name not in bpy.data.meshes:
        points = [(radius*math.cos(a*math.tau/vertices), radius*math.sin(a*math.tau/vertices), z)
                  for z in (-depth/2,depth/2) for a in range(vertices)]
        faces = [tuple(range(vertices-1,-1,-1)), tuple(range(vertices,vertices*2))]
        faces += [(i,(i+1)%vertices,(i+1)%vertices+vertices,i+vertices) for i in range(vertices)]
        mesh = bpy.data.meshes.new("FactoryCylinder")
        mesh.from_pydata(points, [], faces)
        mesh.update()
        for p in list(mesh.polygons)[2:]: p.use_smooth = True
        _CYLINDERS[key] = mesh
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center
    if direction is not None:
        obj.rotation_euler = Vector(direction).to_track_quat("Z","Y").to_euler()
    return _assign(obj, material)


def _span(name, a, b, radius, material, vertices=12):
    a,b = Vector(a),Vector(b)
    return _cylinder(name,(a+b)/2,radius,(b-a).length,material,vertices,b-a)


def _cable(name, points, radius, material):
    curve = bpy.data.curves.new(name,"CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 8
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points)-1)
    for p,co in zip(spline.bezier_points,points):
        p.co = co
        p.handle_left_type = p.handle_right_type = "AUTO"
    obj = bpy.data.objects.new(name,curve)
    bpy.context.collection.objects.link(obj)
    curve.materials.append(material)
    return obj


def _font():
    global _FONT
    if _FONT is None:
        for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                     "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
            if Path(path).exists():
                _FONT = bpy.data.fonts.load(path)
                break
    return _FONT


def _text(name, text, pos, size, material, max_width=None, fit_width=False):
    data = bpy.data.curves.new(name,"FONT")
    data.body = text
    if _font(): data.font = _font()
    data.align_x = "CENTER"
    data.align_y = "BOTTOM_BASELINE"
    data.size = size
    data.extrude = 0.0008
    data.resolution_u = 4
    obj = bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.location = pos
    # Text lies in local XY, with its front normal toward the camera at -Y.
    obj.rotation_euler = (math.pi/2,0,0)
    data.materials.append(material)
    if max_width:
        bpy.context.view_layer.update()
        if obj.dimensions.x > max_width or fit_width:
            obj.scale *= max_width/obj.dimensions.x
    bpy.context.view_layer.update()
    # CJK font metrics vary markedly across font collections. Centre the
    # actual glyph bounds, rather than trusting the font's ascender metrics.
    corners=[Vector(v) for v in obj.bound_box]
    middle=Vector(tuple((min(v[i] for v in corners)+max(v[i] for v in corners))/2 for i in range(3)))
    obj.location=Vector(pos)-obj.matrix_world.to_3x3()@middle
    return obj


def _area(name, pos, size, energy, color=(.86,.92,1), target=None):
    data = bpy.data.lights.new(name,"AREA")
    data.energy = energy
    data.color = color
    data.shape = "RECTANGLE"
    data.size, data.size_y = size
    obj = bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.location = pos
    if target is not None:
        obj.rotation_euler = (Vector(target)-Vector(pos)).to_track_quat("-Z","Y").to_euler()
    return obj


def build_factory(cell_offsets, floor_z=-0.82, table_z=0.0, seed=27, *, quality="preview"):
    """Build a complete factory; return materials, bounds, and camera targets.

    Caller supplies world-space workpiece offsets. Offsets should be separated
    by at least 3.0 m across and 3.1 m along the hall. Tables are 1.8 x 1.6 m.
    The returned ``sign_target`` is a world coordinate useful for a reveal shot.
    """
    rng = random.Random(seed)
    offsets = [Vector(v) for v in cell_offsets]
    if not offsets: raise ValueError("At least one cell offset is required")
    mx = min(v.x for v in offsets)-2.5
    xx = max(v.x for v in offsets)+2.5
    my = min(v.y for v in offsets)-3.0
    yy = max(v.y for v in offsets)+3.0
    cx,cy = (mx+xx)/2,(my+yy)/2
    height = 6.7
    roof = floor_z+height
    m = {
        "concrete":_material("Workshop | mineral concrete",(.24,.255,.25),0,.83,.28),
        "wall":_material("Workshop | painted ribbed steel",(.39,.43,.44),.22,.54,.12),
        "beam":_material("Workshop | graphite structure",(.055,.073,.08),.58,.42,.12),
        "teal":_material("Workshop | teal powder coat",(.028,.16,.17),.30,.39,.07),
        "steel":_material("Workshop | ground tool steel",(.27,.29,.30),.78,.37,.18),
        "dark":_material("Workshop | rubber and cable",(.012,.017,.02),.02,.67,.13),
        "yellow":_material("Workshop | worn safety ochre",(.8,.49,.055),.08,.61,.15),
        "white":_material("Workshop | off-white labels",(.78,.81,.78),.05,.45),
        "red":_material("Workshop | oxide red",(.32,.035,.022),.18,.46,.08),
        "blue":_material("Workshop | curtain blue",(.017,.085,.15),.05,.42,.16),
        "copper":_material("Workshop | brass fittings",(.43,.25,.08),.83,.29),
        "lamp":_material("Workshop | LED diffuser",(.82,.91,1),0,.25,emission=4),
        "sign":_material("Workshop | porcelain sign letters",(.92,.94,.92),.25,.31),
        "glass":_material("Workshop | clerestory glazing",(.18,.31,.38),.1,.18),
    }
    _cube("Factory concrete slab",(cx,cy,floor_z-.12),(xx-mx+3,yy-my+3,.24),m["concrete"])
    for i,x in enumerate(range(math.floor(mx),math.ceil(xx)+1,3)):
        _cube(f"Floor expansion X {i}",(x,cy,floor_z+.0004),(.006,yy-my,.0008),m["beam"])
    for i,y in enumerate(range(math.floor(my),math.ceil(yy)+1,3)):
        _cube(f"Floor expansion Y {i}",(cx,y,floor_z+.0005),(xx-mx,.006,.001),m["beam"])
    # Factory skin, lower kick plates, and corrugations cast real fine shadows.
    _cube("Rear insulated wall",(cx,yy,floor_z+height/2),(xx-mx,.13,height),m["wall"])
    for side,x in (("West",mx),("East",xx)):
        _cube(side+" insulated wall",(x,cy,floor_z+height/2),(.13,yy-my,height),m["wall"])
        _cube(side+" wall plinth",(x,cy,floor_z+.36),(.15,yy-my,.72),m["beam"])
        for j in range(math.ceil((yy-my)/.43)):
            _cube(f"{side} cladding rib {j}",(x-.08 if side=="East" else x+.08,my+j*.43,floor_z+3.4),(.035,.045,5.7),m["wall"])
    _cube("Rear wall plinth",(cx,yy-.08,floor_z+.36),(xx-mx,.09,.72),m["beam"])
    for j in range(math.ceil((xx-mx)/.43)):
        _cube(f"Rear cladding rib {j}",(mx+j*.43,yy-.08,floor_z+3.4),(.045,.035,5.7),m["wall"])
    # Roof stays above the inside camera path, with explicit purlins and trusses.
    _cube("Insulated roof",(cx,cy,roof+.10),(xx-mx+.2,yy-my+.2,.15),m["wall"])
    for j,y in enumerate([my+(yy-my)*i/max(1,math.ceil((yy-my)/4.2))
                           for i in range(math.ceil((yy-my)/4.2)+1)]):
        for x in (mx+.18,xx-.18):
            _cube(f"Portal column {j} {x:.1f}",(x,y,floor_z+height/2),(.22,.24,height),m["beam"])
            _cube(f"Column base {j} {x:.1f}",(x,y,floor_z+.018),(.44,.44,.036),m["steel"])
            _cube(f"Column yellow guard {j} {x:.1f}",(x,y,floor_z+.45),(.25,.27,.72),m["yellow"])
        _cube(f"Portal top beam {j}",(cx,y,roof-.26),(xx-mx,.18,.24),m["beam"])
        _cube(f"Portal tie beam {j}",(cx,y,roof-.85),(xx-mx,.08,.08),m["beam"])
        divisions=max(2,math.ceil((xx-mx)/2))
        for k in range(divisions):
            a=mx+k*(xx-mx)/divisions
            b=mx+(k+1)*(xx-mx)/divisions
            _span(f"Truss diagonal {j} {k}",(a,y,roof-.85),(b,y,roof-.30),.028,m["beam"])
    # Clerestory: divided panes and large luminous daylight openings.
    lights=[]
    for j,x in enumerate([mx+1.5+(xx-mx-3)*i/max(1,math.ceil((xx-mx)/3.8))
                          for i in range(math.ceil((xx-mx)/3.8)+1)]):
        _cube(f"Rear window frame {j}",(x,yy-.095,roof-1.35),(2.15,.10,1.05),m["beam"])
        _cube(f"Rear glass {j}",(x,yy-.155,roof-1.35),(2.02,.018,.92),m["glass"])
        _cube(f"Rear window mullion {j}",(x,yy-.18,roof-1.35),(.045,.045,1.0),m["white"])
        lights.append(_area(f"Window daylight {j}",(x,yy-.25,roof-1.35),(1.9,.85),270,(.67,.82,1),(x,cy,0)))
    # Fixture bodies and light sources are spatially matched.
    for j,y in enumerate(sorted(set(round(v.y,3) for v in offsets))):
        for k,x in enumerate(sorted(set(round(v.x,3) for v in offsets))):
            z=roof-1.15
            _span(f"Lamp suspension A {j} {k}",(x-.8,y,z),(x-.8,y,roof-.1),.006,m["beam"])
            _span(f"Lamp suspension B {j} {k}",(x+.8,y,z),(x+.8,y,roof-.1),.006,m["beam"])
            _cube(f"Strip housing {j} {k}",(x,y,z),(1.9,.23,.065),m["beam"])
            _cube(f"Strip diffuser {j} {k}",(x,y,z-.037),(1.78,.18,.012),m["lamp"])
            lights.append(_area(f"Practical strip {j} {k}",(x,y,z-.05),(1.75,.20),230,(.9,.94,1)))
    # Prominent physical sign, not a composited video caption.
    sign_z=min(roof-2.7,3.4)
    sign_w=min(9.4,xx-mx-1.4)
    _cube("Training hall sign backing",(cx,yy-.23,sign_z),(sign_w,.13,1.12),m["teal"],.012)
    _cube("Sign lower ochre rule",(cx,yy-.31,sign_z-.46),(sign_w-.2,.018,.025),m["yellow"])
    _text("集萃智造焊接训练场","集萃智造焊接训练场",(cx,yy-.315,sign_z+.14),.64,m["sign"],min(sign_w-1.1,7.3),True)
    _text("Hall sign English","JI CUI  /  ROBOTIC WELDING TRAINING",(cx,yy-.318,sign_z-.40),.12,m["white"],min(sign_w-.6,4.4),True)
    lights.append(_area("Sign wash",(cx,yy-1.2,sign_z+1.0),(min(sign_w,6),.5),180,(1,.89,.72),(cx,yy,sign_z)))
    # Marked continuous lanes, clear of worktables and robot base footprints.
    for j,y in enumerate(sorted(set(round(v.y,3) for v in offsets))):
        for d in (-1.4,1.4):
            _cube(f"Aisle edge {j} {d}",(cx,y+d,floor_z+.0015),(xx-mx-.7,.055,.003),m["yellow"])
    for j,off in enumerate(offsets):
        x,y,z=off
        top=z+table_z
        local_floor=floor_z
        def at(a,b,c):return (x+a,y+b,top+c)
        # Slab top is the calibrated z=0 plane; geometric holes are dark recess
        # discs that remain cheap and convincing in the process close-up.
        _cube(f"Cell {j:02} machined table",at(0,0,-.045),(1.8,1.6,.09),m["steel"],.006)
        # The reference robot base is calibrated 18 mm above the z=0 table.
        # A real spacer bridges that gap without moving the CAD or trajectory.
        _cube(f"Cell {j:02} robot mounting spacer",at(-.5,0,.009),(.20,.20,.018),m["steel"],.001)
        for bx in (-.084,.084):
            for by in (-.084,.084):
                _cylinder(f"Cell {j:02} robot mount bolt",at(-.5+bx,by,.021),.0055,.006,m["dark"],6)
        _cube(f"Cell {j:02} front apron",at(0,-.76,-.12),(1.72,.055,.16),m["teal"],.003)
        for a in (-.72,.72):
            for b in (-.62,.62):
                leg_bottom=local_floor+.04
                leg_top=top-.09
                _cube(f"Cell {j:02} leg {a} {b}",(x+a,y+b,(leg_top+leg_bottom)/2),(.075,.075,leg_top-leg_bottom),m["beam"])
                _cylinder(f"Cell {j:02} levelling foot",(x+a,y+b,local_floor+.023),.065,.046,m["dark"])
            _cube(f"Cell {j:02} lower rail {a}",(x+a,y,local_floor+.23),(.045,1.25,.045),m["beam"])
        _cube(f"Cell {j:02} lower cross rail",(x,y+.63,local_floor+.23),(1.5,.045,.045),m["beam"])
        # Concentrate the fine drilled grid near the hero; the others reuse the
        # same 12-sided discs and need no expensive Boolean evaluation.
        step=.1 if j==0 else .2
        for a in range(-7,8,1 if j==0 else 2):
            for b in range(-6,7,1 if j==0 else 2):
                _cylinder(f"Cell {j:02} fixture hole",at(a*.1,b*.1,.0005),.009,.001,m["dark"],12)
        _cube(f"Cell {j:02} number plate",at(.55,-.792,-.115),(.40,.012,.10),m["white"])
        _text(f"Cell {j:02} number",f"WELD / {j+1:02}",at(.55,-.801,-.115),.046,m["beam"],.34,True)
        # Two compact stops and toggle clamps stay outside the workpiece and
        # the robot's calibrated approach volume.
        for a,b in ((.40,-.35),(.40,.35)):
            _cube(f"Cell {j:02} clamp base",at(a,b,.016),(.15,.09,.032),m["steel"],.002)
            _span(f"Cell {j:02} clamp screw",at(a,b,.02),at(a,b,.115),.009,m["steel"])
            _span(f"Cell {j:02} clamp handle",at(a,b,.10),at(a+.10,b,.13),.012,m["red"])
        # Arc curtains behind and on one side of the cell; front access stays
        # clear, with a service gap and floor markings around each station.
        for a,b,c,d in ((-1.12,.35,-1.12,1.1),(-1.12,1.1,1.12,1.1)):
            for px,py in ((a,b),(c,d)):
                _span(f"Cell {j:02} screen post",(x+px,y+py,local_floor+.05),(x+px,y+py,1.75),.024,m["beam"])
            _span(f"Cell {j:02} screen rail",(x+a,y+b,1.72),(x+c,y+d,1.72),.018,m["beam"])
            center=((a+c)/2,(b+d)/2)
            size=(abs(c-a) or .018,abs(d-b) or .018,2.12)
            _cube(f"Cell {j:02} blue arc curtain",(x+center[0],y+center[1],local_floor+1.37),size,m["blue"])
        # Articulated extraction hood placed behind the work envelope.
        _span(f"Cell {j:02} extractor upright",at(.90,.88,.0),at(.90,.88,1.75),.052,m["teal"])
        _span(f"Cell {j:02} extraction upper arm",at(.90,.88,1.65),at(.45,.65,1.25),.062,m["dark"])
        _span(f"Cell {j:02} extraction lower arm",at(.45,.65,1.25),at(.25,.45,.72),.065,m["dark"])
        _cylinder(f"Cell {j:02} extraction hood",at(.25,.45,.66),.135,.11,m["teal"],24,(0,0,1))
        # The power source, gas cylinder and grounded lead make this read as
        # an operational workcell instead of a display stand.
        gx,gy=x+1.28,y+.65
        _cylinder(f"Cell {j:02} CO2 cylinder",(gx,gy,local_floor+.56),.115,1.04,m["beam"],24)
        _cylinder(f"Cell {j:02} gas shoulder",(gx,gy,local_floor+1.08),.085,.10,m["beam"],20)
        _cylinder(f"Cell {j:02} cylinder neck",(gx,gy,local_floor+1.17),.028,.09,m["copper"],16)
        _span(f"Cell {j:02} valve bar",(gx-.06,gy,local_floor+1.22),(gx+.06,gy,local_floor+1.22),.012,m["copper"])
        _cylinder(f"Cell {j:02} regulator gauge",(gx-.065,gy-.033,local_floor+1.14),.038,.024,m["white"],20,(0,-1,0))
        _cube(f"Cell {j:02} welding source",(x+1.22,y-.28,local_floor+.28),(.34,.63,.47),m["teal"],.018)
        _cube(f"Cell {j:02} source front",(x+1.22,y-.602,local_floor+.28),(.29,.015,.37),m["beam"])
        _cube(f"Cell {j:02} source display",(x+1.22,y-.612,local_floor+.38),(.13,.004,.056),m["dark"])
        for k in range(5):
            _cube(f"Cell {j:02} source cooling slit {k}",(x+1.22,y-.613,local_floor+.18+k*.018),(.21,.006,.004),m["dark"])
        for wx in (-.12,.12):
            for wy in (-.22,.22):
                _cylinder(f"Cell {j:02} source caster",(x+1.22+wx,y-.28+wy,local_floor+.046),.043,.032,m["dark"],12,(1,0,0))
        _cable(f"Cell {j:02} gas hose",[(gx,gy,local_floor+1.16),(gx+.08,gy-.15,.35),(x+1.44,y+.12,local_floor+.08),(x+1.3,y-.1,local_floor+.23)],.009,m["dark"])
        _cable(f"Cell {j:02} ground lead",[(x+1.2,y-.6,local_floor+.25),(x+.9,y-.96,local_floor+.015),(x+.38,y-.94,local_floor+.015),(x+.70,y-.72,top-.11),(x+.70,y-.72,top+.015)],.012,m["dark"])
        _cube(f"Cell {j:02} earth clamp",at(.70,-.72,.018),(.09,.04,.036),m["copper"],.002)
    # Back-wall service cabinet and fire protection, outside operating bays.
    _cube("Electrical cabinet",(mx+.65,yy-.42,floor_z+.90),(.67,.45,1.8),m["white"],.01)
    _cube("Cabinet door seam",(mx+.65,yy-.654,floor_z+.95),(.007,.008,1.63),m["beam"])
    _text("High voltage label","400 V",(mx+.65,yy-.66,floor_z+1.45),.10,m["beam"],.5)
    for k in range(2):
        px=xx-.55-k*.33
        _cylinder("Fire extinguisher",(px,yy-.35,floor_z+.45),.095,.57,m["red"],20)
        _span("Extinguisher handle",(px-.06,yy-.35,floor_z+.77),(px+.06,yy-.35,floor_z+.77),.018,m["dark"])
    return {"materials":m,"lights":lights,"bounds":((mx,my,floor_z),(xx,yy,roof)),
            "sign_target":(cx,yy-.32,sign_z),"hall_center":(cx,cy,.6),
            "cell_count":len(offsets),"floor_z":floor_z,"roof_z":roof,
            "sign_text":"集萃智造焊接训练场","seed":seed}


def build_tee_fixture(offset=(0,0,0), materials=None):
    """Add a dedicated fixture for the unmodified ``tee_joint_03`` geometry.

    Two hold-down pads contact the 6 mm base plate from above at x=0.14 m.
    Their threaded pedestals bolt into the table at x=0.23 m, beyond the plate.
    The upright backstop contacts its positive-X face, leaving the negative-X
    fillet and the full +Y weld travel unobstructed. All other clearances are
    positive. Proxy boxes are conservative world-space AABBs for a separate
    robot/torch sweep check; intended plate contact surfaces are identified.
    """
    off=Vector(offset)
    if materials is None:
        materials={
            "steel":_material("Tee fixture | tool steel",(.28,.30,.31),.78,.34,.10),
            "red":_material("Tee fixture | red handles",(.30,.025,.018),.12,.45),
            "dark":_material("Tee fixture | black pads",(.026,.032,.038),.35,.49),
        }
    objects=[]
    proxies=[]
    contacts=[]
    def pt(v):return off+Vector(v)
    def add_box(name,center,size,material,contact=None):
        center=pt(center)
        obj=_cube(name,center,size,material,.001)
        objects.append(obj)
        proxies.append({"name":name,"min":[float(center[i]-size[i]/2) for i in range(3)],
                        "max":[float(center[i]+size[i]/2) for i in range(3)],
                        "shape":"box","intended_contact":contact})
        if contact: contacts.append({"name":name,"surface":contact})
        return obj
    def add_cylinder(name,center,radius,depth,material,contact=None):
        center=pt(center)
        obj=_cylinder(name,center,radius,depth,material,24)
        objects.append(obj)
        proxies.append({"name":name,"min":[float(center.x-radius),float(center.y-radius),float(center.z-depth/2)],
                        "max":[float(center.x+radius),float(center.y+radius),float(center.z+depth/2)],
                        "shape":"cylinder_aabb","intended_contact":contact})
        if contact: contacts.append({"name":name,"surface":contact})
        return obj
    for j,y in enumerate((-.08,.08)):
        # Clamping force is normal to the existing baseplate; no lift or
        # offset is applied to the workpiece or calibrated reference motion.
        add_box(f"Tee fixture {j} bolted foot",(.23,y,.010),(.065,.060,.020),materials["steel"],"table z=0")
        add_cylinder(f"Tee fixture {j} threaded pedestal",(.23,y,.042),.010,.064,materials["steel"])
        add_box(f"Tee fixture {j} bridge",(.185,y,.050),(.112,.030,.018),materials["steel"])
        add_cylinder(f"Tee fixture {j} pressure screw",(.14,y,.043),.005,.054,materials["steel"])
        add_cylinder(f"Tee fixture {j} swivel pressure pad",(.14,y,.011),.014,.010,materials["dark"],"baseplate top z=0.006")
        add_box(f"Tee fixture {j} hand lever",(.163,y,.075),(.070,.012,.012),materials["red"])
        # Visible fastening bolt heads stay fully on the external foot.
        for py in (y-.019,y+.019):
            add_cylinder(f"Tee fixture {j} fixing bolt",(.245,py,.024),.0055,.008,materials["dark"])
    add_box("Tee fixture upright backstop",(-.041,.070,.035),(.025,.040,.058),
            materials["steel"],"upright positive-X face x=-0.0535; baseplate z=0.006")
    add_box("Tee fixture backstop foot",(-.015,.070,.012),(.027,.058,.012),
            materials["steel"],"baseplate top z=0.006")
    return {"objects":objects,"proxy_boxes":proxies,"contact_surfaces":contacts,
            "workpiece_id":"tee_joint_03","offset":list(offset),
            "preserves_workpiece_pose":True,"seam_side":"negative X; clear; travel +Y"}
