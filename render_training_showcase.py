"""Photoreal factory film from the supplied IIMT5 geometry and weld programs.

Run with Blender, e.g. blender -b -t 16 --python render_training_showcase.py --
  --device OPTIX --stills --save-scene
This is a deterministic visualization of validated reference motion, not a new
PhysX training run or a prediction of weld quality. Original recordings survive.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import bpy
import numpy as np
from mathutils import Matrix, Vector

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=B / 'visuals' / 'v4')
    p.add_argument('--device', choices=['AUTO', 'OPTIX', 'CUDA', 'CPU'], default='AUTO')
    p.add_argument('--cells', type=int, default=12)
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--samples', type=int, default=48)
    p.add_argument('--fps', type=int, default=24)
    p.add_argument('--duration', type=float, default=24.)
    p.add_argument('--stills', action='store_true', help='Render four review images only')
    p.add_argument('--save-scene', action='store_true')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--end-frame', type=int)
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--shot', choices=['film', 'hall', 'macro', 'station', 'detail'], default='film')
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    if not 1 <= args.cells <= 40:
        p.error('--cells must be 1..40 (unique jobs, never duplicated)')
    if min(args.width, args.height, args.fps, args.samples) <= 0 or args.duration <= 0:
        p.error('resolution, fps, samples and duration must be positive')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def material(name, color, metal=0., rough=.4):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.)
    m.use_nodes = True
    s = m.node_tree.nodes.get('Principled BSDF')
    s.inputs['Base Color'].default_value = (*color, 1)
    s.inputs['Metallic'].default_value = metal
    s.inputs['Roughness'].default_value = rough
    return m


def worn_steel():
    """Mill-scale steel, with subtle oxidized variation and directional marks."""
    m = material('Workpiece | mill scale / cleaned edges', (.13, .15, .17), .79, .38)
    n, l = m.node_tree.nodes, m.node_tree.links
    s = n.get('Principled BSDF')
    tex = n.new('ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value = 180
    tex.inputs['Detail'].default_value = 3
    coord = n.new('ShaderNodeTexCoord')
    l.new(coord.outputs['Generated'], tex.inputs['Vector'])
    ramp = n.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = .12
    ramp.color_ramp.elements[0].color = (.035, .047, .060, 1)
    ramp.color_ramp.elements[1].position = .85
    ramp.color_ramp.elements[1].color = (.22, .24, .26, 1)
    l.new(tex.outputs['Fac'], ramp.inputs[0])
    # Existing CC0 source textures add irregular mill-scale patches, never a
    # uniformly rusty coating over the area receiving the weld.
    path = B / 'assets/pbr/rusty_metal_sheet_diff_2k.jpg'
    if path.exists():
        image = n.new('ShaderNodeTexImage')
        image.image = bpy.data.images.load(str(path), check_existing=True)
        image.projection = 'BOX'
        image.projection_blend = .25
        l.new(coord.outputs['Generated'], image.inputs['Vector'])
        mix = n.new('ShaderNodeMixRGB')
        mix.blend_type = 'MIX'
        mix.inputs[0].default_value = .15
        l.new(ramp.outputs['Color'], mix.inputs[1])
        l.new(image.outputs['Color'], mix.inputs[2])
        l.new(mix.outputs[0], s.inputs['Base Color'])
    else:
        l.new(ramp.outputs['Color'], s.inputs['Base Color'])
    bump = n.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .13
    bump.inputs['Distance'].default_value = .00009
    l.new(tex.outputs['Fac'], bump.inputs['Height'])
    l.new(bump.outputs['Normal'], s.inputs['Normal'])
    s.inputs['Anisotropic'].default_value = .28
    return m


def mesh_object(name, vertices, faces, materials, indices=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices).tolist(), [], np.asarray(faces).tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in materials:
        mesh.materials.append(m)
    if indices is not None:
        mesh.polygons.foreach_set('material_index', np.asarray(indices, np.int32))
    return obj


def dae_meshes(path, cache):
    """Minimal COLLADA reader preserving per-component colors and node matrices.

    Blender 5 installations need no optional COLLADA extension for these assets.
    Normals are imported per corner to retain CAD hard edges.
    """
    key = str(path)
    if key in cache:
        return cache[key]
    root = ET.parse(path).getroot()
    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
    effects = {}
    for e in root.findall('c:library_effects/c:effect', ns):
        col = e.find('.//c:diffuse/c:color', ns)
        effects[e.get('id')] = np.fromstring(col.text, sep=' ')[:3] if col is not None else np.full(3, .3)
    mats = {}
    for e in root.findall('c:library_materials/c:material', ns):
        col = effects[e.find('c:instance_effect', ns).get('url').lstrip('#')]
        m = material('Robot coating | ' + path.stem + ' | ' + e.get('id'), col, .28 if col.max() > .1 else .15, .3)
        m.node_tree.nodes.get('Principled BSDF').inputs['Coat Weight'].default_value = .3
        mats[e.get('id')] = m
    geoms = {g.get('id'): g for g in root.findall('c:library_geometries/c:geometry', ns)}
    result = []
    for node in root.findall('.//c:library_visual_scenes/c:visual_scene/c:node', ns):
        ins = node.find('c:instance_geometry', ns)
        if ins is None:
            continue
        geom = geoms[ins.get('url').lstrip('#')].find('c:mesh', ns)
        sources = {}
        for source in geom.findall('c:source', ns):
            acc = source.find('c:technique_common/c:accessor', ns)
            sources[source.get('id')] = np.fromstring(source.find('c:float_array', ns).text, sep=' ').reshape(-1, int(acc.get('stride', 1)))
        positions = {v.get('id'): sources[v.find('c:input[@semantic="POSITION"]', ns).get('source').lstrip('#')] for v in geom.findall('c:vertices', ns)}
        bind = {m.get('symbol'): m.get('target').lstrip('#') for m in ins.findall('.//c:instance_material', ns)}
        transform_node = node.find('c:matrix', ns)
        transform = np.eye(4) if transform_node is None else np.fromstring(transform_node.text, sep=' ').reshape(4, 4)
        for tri in geom.findall('c:triangles', ns):
            inputs = tri.findall('c:input', ns)
            stride = 1 + max(int(i.get('offset')) for i in inputs)
            raw = np.fromstring(tri.find('c:p', ns).text, sep=' ', dtype=np.int32).reshape(-1, stride)
            vi = next(i for i in inputs if i.get('semantic') == 'VERTEX')
            vertices = positions[vi.get('source').lstrip('#')]
            faces = raw[:, int(vi.get('offset'))].reshape(-1, 3)
            mat_id = bind.get(tri.get('material'), tri.get('material'))
            obj = mesh_object(path.stem + ' / ' + node.get('name', 'mesh'), vertices, faces, [mats[mat_id]])
            ni = next((i for i in inputs if i.get('semantic') == 'NORMAL'), None)
            if ni is not None:
                normals = sources[ni.get('source').lstrip('#')][raw[:, int(ni.get('offset'))], :3]
                for polygon in obj.data.polygons:
                    polygon.use_smooth = True
                obj.data.normals_split_custom_set(normals.tolist())
            result.append((obj.data, transform.copy()))
            bpy.data.objects.remove(obj, do_unlink=True)
    cache[key] = result
    return result


def stl_mesh(path, cache, mat):
    key = str(path)
    if key not in cache:
        with path.open('rb') as f:
            f.read(80)
            count = struct.unpack('<I', f.read(4))[0]
            raw = np.fromfile(f, dtype=np.dtype([('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=count)
        vertices, inverse = np.unique(np.round(raw['v'].reshape(-1, 3), 7), axis=0, return_inverse=True)
        obj = mesh_object(path.stem, vertices, inverse.reshape(-1, 3), [mat])
        # Only average nearby CAD faces; avoid faceted cylindrical torch metal.
        for p in obj.data.polygons:
            p.use_smooth = True
        obj.data.set_sharp_from_angle(angle=math.radians(40))
        cache[key] = [(obj.data, np.eye(4))]
        bpy.data.objects.remove(obj, do_unlink=True)
    return cache[key]


def robot_objects(model, number, cache, torch_material):
    objects = []
    for visual in model.visuals:
        path = Path(visual['path'])
        if not path.exists():
            raise FileNotFoundError(path)
        parts = dae_meshes(path, cache) if path.suffix.lower() == '.dae' else stl_mesh(path, cache, torch_material)
        for j, (mesh, local) in enumerate(parts):
            obj = bpy.data.objects.new(f'Cell {number + 1:02} | {visual["link"]} | {j}', mesh)
            bpy.context.collection.objects.link(obj)
            scale = np.diag([*visual['scale'], 1.])
            objects.append((obj, visual['link'], np.asarray(visual['origin']) @ scale @ local))
    return objects


def line_curve(name, points, radius, mat):
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    s = curve.splines.new('BEZIER')
    s.bezier_points.add(len(points) - 1)
    for p, co in zip(s.bezier_points, points):
        p.co = co
        p.handle_left_type = p.handle_right_type = 'AUTO'
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    curve.materials.append(mat)
    return obj


def aim(camera, eye, target, lens=38):
    camera.location = eye
    camera.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    camera.data.lens = lens
    camera.data.dof.focus_distance = (Vector(target) - Vector(eye)).length


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (u * 6 - 15) + 10)


def configure(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.samples = args.samples
    s.cycles.use_denoising = True
    s.cycles.adaptive_threshold = .04
    s.cycles.max_bounces = 6
    s.cycles.diffuse_bounces = 3
    s.cycles.glossy_bounces = 3
    s.cycles.transparent_max_bounces = 6
    s.cycles.volume_bounces = 1
    s.cycles.sample_clamp_indirect = 4
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = args.width, args.height
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.render.fps = args.fps
    s.view_settings.view_transform = 'AgX'
    s.view_settings.look = 'AgX - Medium High Contrast'
    s.view_settings.exposure = .1
    s.world = bpy.data.worlds.new('Factory daylight')
    s.world.use_nodes = True
    s.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.52, .65, .82, 1)
    s.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .28
    backend = 'CPU'
    if args.device != 'CPU':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for candidate in ([args.device] if args.device != 'AUTO' else ['OPTIX', 'CUDA']):
            try:
                prefs.compute_device_type = candidate
                prefs.get_devices()
                devices = [d for d in prefs.devices if d.type == candidate]
                if devices:
                    for d in prefs.devices:
                        d.use = d.type == candidate
                    s.cycles.device = 'GPU'
                    backend = candidate
                    break
            except (TypeError, RuntimeError):
                continue
        if args.device != 'AUTO' and backend == 'CPU':
            raise RuntimeError(f'Requested {args.device} GPU unavailable. Run outside the sandbox or use --device CPU.')
    print('RENDER_DEVICE', backend, flush=True)
    if backend == 'OPTIX':
        s.cycles.denoiser = 'OPTIX'
        s.cycles.denoising_use_gpu = True
    return s, backend


def main():
    args = arguments()
    scene, backend = configure(args)
    from showcase_motion import RobotModel, WeldTrajectory
    from showcase_factory import build_factory, build_tee_fixture
    from showcase_welding_fx import WeldingFX
    catalog = json.loads((B / 'catalog.json').read_text())
    # Visible close-up is a horizontal T fillet; subsequent bays use unique
    # geometries including a circumferential pipe fillet and vertical rib work.
    ids = ['tee_joint_03', 'pipe_flange_03', 'butt_coupon_03', 'lap_joint_03',
           'corner_bracket_03', 'u_channel_03', 'cross_stiffener_03',
           'stiffened_panel_03', 'box_corner_03', 'grid_frame_03']
    ids += [r['id'] for r in catalog if r['id'] not in ids]
    ids = ids[:args.cells]
    cols = min(4 if args.cells <= 16 else 8, args.cells)
    offsets = np.array([[(i % cols) * 3.2, (i // cols) * 3.6, 0.] for i in range(args.cells)])
    factory = build_factory(offsets, floor_z=-.82, quality='final')
    build_tee_fixture(offsets[0], materials=factory['materials'])
    steel = worn_steel()
    torch = material('Torch | brushed stainless steel', (.38, .41, .44), .83, .27)
    copper = material('Electrode | copper coated steel', (.55, .31, .15), .85, .28)
    rubber = material('Dress pack | black EPDM', (.012, .015, .019), .05, .53)
    model = RobotModel()
    cache, cells = {}, []
    for i, (part_id, off) in enumerate(zip(ids, offsets)):
        trajectory = WeldTrajectory(part_id, model=model)
        geo = np.load(B / 'parts' / part_id / 'geometry.npz')
        count = len([k for k in geo.files if k.startswith('v')])
        for j in range(count):
            obj = mesh_object(f'Cell {i+1:02} | {part_id} | component {j}', geo[f'v{j}'], geo[f'f{j}'], [steel])
            obj.location = off
            bevel = obj.modifiers.new('Manufactured edge | 0.25 mm', 'BEVEL')
            bevel.width = .00025
            bevel.segments = 2
        objects = robot_objects(model, i, cache, torch)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=float(trajectory.process.get('wire_diameter_mm', .9))/2000, depth=.015)
        wire = bpy.context.object
        wire.name = f'Cell {i+1:02} | {trajectory.process.get("wire_diameter_mm", .9):g}mm welding wire'
        wire.data.materials.append(copper)
        fx = WeldingFX(f'Cell {i+1:02}', trajectory.metal, trajectory.outward, offset=off,
                       process=trajectory.process, quality='hero' if i == 0 else 'standard', seed=27+i)
        cable = line_curve(f'Cell {i+1:02} | moving torch dress pack', [[0,0,0]] * 5, .011, rubber)
        # One continuous job at manufacturer-reference speed. Different start
        # clocks keep the bays independent; there is no modulo or pose reset.
        start = trajectory.weld_start + (2.0 if i == 0 else (.13 + .44 * ((i * .37) % 1)) * (trajectory.weld_end-trajectory.weld_start))
        cells.append(dict(id=part_id, offset=off, trajectory=trajectory, objects=objects,
                          wire=wire, fx=fx, cable=cable, start=start))
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.name = 'Factory film camera'
    scene.camera = camera
    camera.data.clip_start, camera.data.clip_end = .003, 250
    camera.data.sensor_width = 36
    camera.data.dof.use_dof = True
    camera.data.dof.aperture_fstop = 7.1
    center = offsets.mean(axis=0)
    sign_target = np.asarray(factory['sign_target'])
    rows = int(np.ceil(args.cells / cols))
    hall_eye = np.array([center[0] + 4.2, -10.8, 4.7])
    hall_target = np.array([center[0], center[1] + .9, 1.1])
    if args.cells > 16:
        hall_eye = np.array([center[0]+7., -18., 5.1])
        hall_target = np.array([center[0], center[1], 1.5])
    logs = []

    def update(movie_time, forced_shot=None):
        states = []
        for c in cells:
            clock = c['start'] + movie_time
            st = c['trajectory'].sample(clock, offset=c['offset'])
            states.append(st)
            for obj, link, local in c['objects']:
                obj.matrix_world = Matrix((st.frames[link] @ local).tolist())
            wire = c['wire']
            wire.location = (st.nozzle + st.wire_tip) * .5
            wire.rotation_euler = Vector(st.wire_tip - st.nozzle).to_track_quat('Z', 'Y').to_euler()
            wire.scale.z = np.linalg.norm(st.wire_tip - st.nozzle) / .015
            c['fx'].update(clock, st.contact-c['offset'], st.wire_tip-c['offset'],
                           st.emitting, st.progress, normal=st.outward, travel_speed=st.surface_travel_speed_m_s)
            # Dress pack follows arm frames with enough bend radius above tool.
            f = st.frames
            shoulder = f['shoulder_link'][:3, 3]
            elbow = f['forearm_link'][:3, 3]
            wrist = f['wrist_3_link'][:3, 3]
            pts = [shoulder + [-.04,.10,.08], (shoulder+elbow)*.5+[0,.12,.16],
                   elbow+[0,.12,.12], (elbow+wrist)*.5+[0,.14,.12], wrist+[0,.035,.04]]
            for p, pos in zip(c['cable'].data.splines[0].bezier_points, pts):
                p.co = pos
        hero = states[0]
        contact = hero.contact
        # The seam is on the negative-X face of the T web. Use the actual
        # accessible joint bisector to avoid filming through the upright plate.
        macro_eye = contact + hero.outward*.22 - hero.tangent*.16 + np.array([0,0,.035])
        macro_target = contact + np.array([0,0,.012])
        station_eye = np.array([-1.55,-2.65,1.55])
        station_target = np.array([-.15,0,.25])
        mode = forced_shot or args.shot
        if mode == 'hall':
            aim(camera, hall_eye, hall_target, 30)
            camera.data.dof.aperture_fstop = 12
        elif mode == 'macro':
            aim(camera, macro_eye, macro_target, 58)
            camera.data.dof.aperture_fstop = 9
        elif mode == 'detail':
            aim(camera, contact+hero.outward*.33-hero.tangent*.28+[0,0,.07], contact+[0,0,.03], 50)
            camera.data.dof.aperture_fstop = 10
        elif mode == 'station':
            aim(camera, station_eye, station_target, 42)
            camera.data.dof.aperture_fstop = 9
        else:
            u = movie_time / args.duration
            if u < .20:
                a = ease(u/.20)
                aim(camera, hall_eye+np.array([-1.2*(1-a),0,.2*(1-a)]), hall_target, 30)
                camera.data.dof.aperture_fstop = 12
            elif u < .54:
                a = ease((u-.20)/.34)
                aim(camera, macro_eye+np.array([.02*(1-a),-.03*(1-a),.01*(1-a)]), macro_target, 58)
                camera.data.dof.aperture_fstop = 9
            elif u < .78:
                a = ease((u-.54)/.24)
                aim(camera, macro_eye*(1-a)+station_eye*a, macro_target*(1-a)+station_target*a, 58-16*a)
                camera.data.dof.aperture_fstop = 9
            else:
                a = ease((u-.78)/.22)
                aim(camera, station_eye*(1-a)+hall_eye*a, station_target*(1-a)+hall_target*a, 42-12*a)
                camera.data.dof.aperture_fstop = 12
        if mode in ('macro', 'detail'):
            exposure = -1.
        elif mode == 'film':
            u = movie_time / args.duration
            exposure = (.1 if u < .20 else -1. if u < .54
                        else -1.+1.1*float(ease((u-.54)/.24)))
        else:
            exposure = .1
        scene.view_settings.exposure = exposure
        return states

    # Warm the effects chronologically, including prior deposits, rather than
    # declaring an entire static seam welded before ignition.
    for c in cells:
        for clock in np.arange(c['trajectory'].weld_start, c['start'], .1):
            st = c['trajectory'].sample(float(clock))
            c['fx'].update(float(clock), st.contact, st.wire_tip, st.emitting, st.progress,
                           normal=st.outward, travel_speed=st.surface_travel_speed_m_s)
    update(0)
    if args.save_scene:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output / 'welding_training_factory.blend'))
    print('FACTORY_READY', len(cells), 'cells', len(bpy.data.objects), 'objects', flush=True)
    frames = args.output / 'frames'
    frames.mkdir(exist_ok=True)
    if args.stills:
        shots = [(0., 'hall'), (5., 'macro'), (8., 'detail'), (12., 'station')]
    else:
        end = min(round(args.duration*args.fps), args.end_frame if args.end_frame is not None else 10**9)
        shots = [(i/args.fps, None) for i in range(args.start_frame, end)]
    began = time.perf_counter()
    for moment, shot in shots:
        # Populate skipped intervals so emitted particles and deposit ages are
        # consistent in stills and resumed runs as well as consecutive frames.
        previous = logs[-1]['time_s'] if logs else 0.
        for t in np.arange(previous+.1, moment, .1):
            update(float(t), shot)
        states = update(moment, shot)
        file = args.output / f'{shot}.png' if shot else frames / f'{round(moment*args.fps):05d}.png'
        if not (args.skip_existing and file.exists()):
            scene.render.filepath = str(file)
            bpy.ops.render.render(write_still=True)
        logs.append(dict(time_s=moment, image=str(file.relative_to(args.output)),
                         active_cells=sum(st.emitting for st in states),
                         hero_gap_mm=states[0].gap_m*1000,
                         hero_phase=states[0].phase))
        print('SHOWCASE_FRAME', json.dumps(logs[-1]), 'elapsed_s', round(time.perf_counter()-began,2), flush=True)
    if not args.stills and args.start_frame == 0 and args.end_frame is None:
        video = args.output / 'training_showcase_v4.mp4'
        subprocess.run(['ffmpeg','-y','-v','warning','-framerate',str(args.fps),'-i',str(frames/'%05d.png'),
                        '-frames:v',str(round(args.duration*args.fps)),
                        '-c:v','libx264','-preset','slow','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)], check=True)
    report = dict(source_video='visuals/training_showcase.mp4', source_script='film_showcase.py',
                  renderer='Blender Cycles', device=backend, resolution=[args.width,args.height],
                  samples=args.samples, fps=args.fps, duration_s=args.duration, unique_cells=ids,
                  motion='URDF forward kinematics of existing collision-checked reference programs; no looping, independent start clocks; 1 second video = 1 second program',
                  limitations='Reference motion visualization, not a new physics/training run. Appearance cooling and smoke are procedural; no free-surface melt-pool CFD or certified WPS.',
                  factory_sign='集萃智造焊接训练场', frames=logs)
    (args.output / ('stills_report.json' if args.stills else 'render_report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
