"""Photo-referenced training hall and complete, physically timed weld programs.

Blender 5: blender --factory-startup -b -t 16 --python this_file.py -- --stills
The film samples all motion at 60 Hz; welding is never accelerated or looped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B))
from render_training_showcase import material, mesh_object, robot_objects, aim, ease, configure
from showcase_motion_v5 import RobotModel, FAMILIES
from showcase_motion_v6 import WeldTrajectoryV5
from showcase_factory_v5 import build_factory, _polyline

FILM_SHOTS=[('butt',0),('weave',1),('curved',3),('overhead',12),('pipe',2)]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=B/'visuals/v5')
    p.add_argument('--device', choices=['AUTO','OPTIX','CUDA','CPU'], default='OPTIX')
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--fps', type=int, default=60)
    p.add_argument('--cells', type=int, default=16)
    p.add_argument('--stills', action='store_true')
    p.add_argument('--save-scene', action='store_true')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--end-frame', type=int)
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--encode-only', action='store_true')
    p.add_argument('--no-encode', action='store_true')
    p.add_argument('--require-3d', action='store_true', help='Reject final hero renders unless all five actual-geometry 3D phase caches exist')
    p.add_argument('--shot', choices=['film','hall','butt','tee','weave','pipe','curved','overhead','closing'], default='film')
    p.add_argument('--time', type=float, help='Render one review frame at this movie time')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if args.cells != 16:
        p.error('The photograph-referenced layout and audited program contain exactly16 cells')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    return args


def plate_material():
    """World-scale brushed mill steel; fine marks are sub-millimetre, not gravel."""
    mat=material('V5 workpiece | rolled low carbon steel',(.20,.205,.205),.84,.36)
    n,l=mat.node_tree.nodes,mat.node_tree.links;s=n.get('Principled BSDF')
    coord=n.new('ShaderNodeTexCoord')
    scale=n.new('ShaderNodeVectorMath');scale.operation='MULTIPLY'
    scale.inputs[1].default_value=(14,2600,40)
    l.new(coord.outputs['Object'],scale.inputs[0])
    fine=n.new('ShaderNodeTexNoise');fine.inputs['Scale'].default_value=1
    fine.inputs['Detail'].default_value=2
    l.new(scale.outputs['Vector'],fine.inputs['Vector'])
    bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.14
    bump.inputs['Distance'].default_value=.000018
    l.new(fine.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],s.inputs['Normal'])
    macro=n.new('ShaderNodeTexNoise');macro.inputs['Scale'].default_value=32
    macro.inputs['Detail'].default_value=3
    l.new(coord.outputs['Object'],macro.inputs['Vector'])
    ramp=n.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.15;ramp.color_ramp.elements[0].color=(.095,.107,.116,1)
    ramp.color_ramp.elements[1].position=.85;ramp.color_ramp.elements[1].color=(.255,.249,.228,1)
    l.new(macro.outputs['Fac'],ramp.inputs['Fac']);l.new(ramp.outputs['Color'],s.inputs['Base Color'])
    rough=n.new('ShaderNodeMapRange');rough.inputs['To Min'].default_value=.29
    rough.inputs['To Max'].default_value=.43
    l.new(fine.outputs['Fac'],rough.inputs['Value']);l.new(rough.outputs['Result'],s.inputs['Roughness'])
    s.inputs['Anisotropic'].default_value=.32
    return mat


def schedule_jobs():
    ids=[family+suffix for suffix in ('','_01','_02','_03') for family in FAMILIES]
    for slot,part in {0:'butt_short_v5',1:'tee_weave_v5',2:'pipe_small_v5',3:'curved_short_v5',12:'overhead_v5'}.items():ids[slot]=part
    durations=[json.loads((B/'parts_v5'/part/'part.json').read_text())['schedule']['duration_s'] for part in ids]
    starts=np.zeros(16)
    background=[i for i in range(16) if i not in {index for _,index in FILM_SHOTS}]
    for rank,i in enumerate(background):starts[i]=.2+rank*.55
    cursor=5.
    for _,i in FILM_SHOTS:starts[i]=cursor;cursor+=durations[i]
    return ids,starts,cursor+3.


def shot_label(t, starts, durations):
    if t<starts[0]:return 'hall',-1
    for label,i in FILM_SHOTS:
        if t<starts[i]+durations[i]:return label,i
    return 'closing',-1


def camera_joint_frame(trajectory, progress, rotation):
    """Continuous nominal seam frame, independent of sampled IK/weave motion."""
    metal=trajectory.metal
    if not hasattr(trajectory,'_camera_joint_tangents'):
        tangent=np.gradient(metal,axis=0)
        if np.linalg.norm(metal[0]-metal[-1])<1e-6:
            tangent[0]=tangent[-1]=(metal[1]-metal[-2])*.5
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-12)
        trajectory._camera_joint_tangents=tangent
    position=float(np.clip(progress,0,1))*(len(metal)-1)
    first=int(math.floor(position));last=min(first+1,len(metal)-1);blend=position-first
    tangent=(1-blend)*trajectory._camera_joint_tangents[first]+blend*trajectory._camera_joint_tangents[last]
    outward=(1-blend)*trajectory.outward[first]+blend*trajectory.outward[last]
    return (rotation@(tangent/max(np.linalg.norm(tangent),1e-12)),
            rotation@(outward/max(np.linalg.norm(outward),1e-12)))


def render_camera(camera, scene, t, states, cells, starts, total, forced='film'):
    durations=[c['trajectory'].duration for c in cells]
    mode,index=shot_label(t,starts,durations)
    if forced!='film':
        mode=forced;index={'butt':0,'tee':1,'weave':1,'pipe':2,'curved':3,'overhead':12}.get(mode,-1)
    if mode=='hall':
        u=float(ease(t/5))
        eye=np.array([6.8,-2.85,1.45])*(1-u)+np.array([7.15,1.5,2.25])*u
        target=np.array([7.4,12.9,1.55])
        aim(camera,eye,target,24.5)
        camera.data.dof.aperture_fstop=13
        scene.view_settings.exposure=-.55
    elif mode=='closing':
        u=float(ease((t-(total-3))/3))
        eye=np.array([8.4,2.15,2.2])*(1-u)+np.array([6.7,-2.9,3.15])*u
        aim(camera,eye,np.array([7.4,11.5,1.4]),24.5)
        camera.data.dof.aperture_fstop=13
        scene.view_settings.exposure=-.55
    else:
        c=cells[index];st=states[index];local=max(0,t-starts[index]);tr=c['trajectory']
        off=c['offset'];progress=float(np.clip(local/tr.duration,0,1))
        # A slow, continuous macro dolly follows the joint through both ends.
        # The final camera holds the entire completed seam during post-flow.
        follow=.78 if mode!='pipe' else .30
        joint_mid=(tr.metal[0]+tr.metal[-1])*.5
        if mode=='pipe':joint_mid=np.array([-.014,0,.003])
        world_mid=(st.part_transform @ np.r_[joint_mid,1])[:3]
        tracking_contact=st.contact
        if mode in ('tee','weave') and hasattr(st,'nominal_contact'):
            tracking_contact=st.nominal_contact
        elif mode in ('tee','weave'):
            definition=tr.metadata['seam_definition']
            if definition['kind']=='line':
                nominal=np.asarray(definition['start'])*(1-st.progress)+np.asarray(definition['end'])*st.progress
                tracking_contact=(st.part_transform@np.r_[nominal,1])[:3]
        target=tracking_contact*follow+world_mid*(1-follow)+(st.outward*.005 if mode=='overhead' else [0,0,.005])
        # Look from the deposited side so the frame contains liquid pool,
        # fusion transition and cooled parent-connected metal together. Use
        # the nominal joint tangent so a weave never shakes the camera.
        tangent,outward=camera_joint_frame(tr,st.progress,st.part_transform[:3,:3])
        lateral=np.array([outward[0],outward[1],0.])
        lateral=lateral/np.linalg.norm(lateral) if np.linalg.norm(lateral)>.1 else np.array([-1.,0,0])
        relative=lateral*.075-tangent*.24+np.array([0,0,.100])
        lens=74. if mode=='pipe' else 72.
        # Stand back with a longer focal length so the nozzle does not loom
        # across the field through extreme close-range perspective.
        relative*=1.65
        lens*=1.5
        eye=target+relative
        # Establish the actual robot/fixture during approach, then arrive at
        # macro scale BEFORE ignition. No teleporting camera inside a weld.
        station_eye=off+np.array([-1.05,-1.25,.72])
        station_target=off+np.array([-.16,0,.16])
        if mode=='overhead':
            station_eye=off+np.array([.1,-3.7,1.1])
            station_target=off+np.array([.1,0,.6])
        approach=float(ease(local/1.85))
        if forced!='film':approach=1.
        eye=station_eye*(1-approach)+eye*approach
        target=station_target*(1-approach)+target*approach
        back=0.
        if mode=='overhead' and forced=='film':
            back=float(ease((local-tr.schedule['retreat_start_s'])/(tr.duration-tr.schedule['retreat_start_s'])))
            eye=eye*(1-back)+station_eye*back;target=target*(1-back)+station_target*back
        station_lens=26. if mode=='overhead' else 43.
        aim(camera,eye,target,station_lens+(lens-station_lens)*approach*(1-back))
        camera.data.dof.aperture_fstop=22.
        scene.view_settings.exposure=-.55-.65*approach
    return mode,index


def encode(args, starts, durations, total):
    """Frame-accurate 60fps stream; chapter labels remain subtle and useful."""
    frames=args.output/'frames';count=math.ceil(total*args.fps)
    missing=[i for i in range(count) if not (frames/f'{i:05d}.png').exists()]
    if missing:raise RuntimeError(f'Cannot encode incomplete film: {len(missing)} missing frames, first {missing[0]}')
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    segments=[(0.,4.7,'集萃智造焊接训练场','JITRI  /  GENERATIVE WELDING'),
              (starts[0]+.2,starts[0]+durations[0]-.2,'01  薄板对接 · 低余高脉冲 MAG','FULL SEAM  /  PULSED MAG'),
              (starts[1]+.2,starts[1]+durations[1]-.2,'02  横向摆焊 · 热源随轨迹移动','OSCILLATION  /  CONTROLLED WEAVE'),
              (starts[3]+.2,starts[3]+durations[3]-.2,'03  曲面加强筋 · 连续圆弧焊','CURVED JOINT  /  CONTINUOUS ORIENTATION'),
              (starts[12]+.2,starts[12]+durations[12]-.2,'04  倒装机器人 · 高位焊接','INVERTED ROBOT  /  UPRIGHT HIGH JOINT'),
              (starts[2]+.2,starts[2]+durations[2]-.2,'05  转台协同 · 360° 闭合环焊','FULL CIRCLE  /  COORDINATED MOTION'),
              (total-2.8,total,'生成式焊件 · 多工位焊接训练','16 CELLS  /  DIVERSE WELDING TASKS')]
    filters=[]
    for i,(a,b,headline,subtitle) in enumerate(segments):
        for j,txt in enumerate((headline,subtitle)):
            path=args.output/f'caption_{i}_{j}.txt';path.write_text(txt)
            filters.append(f"drawtext=fontfile='{font}':textfile='{path}':fontsize={26 if j==0 else 15}:fontcolor=white@0.86:x=56:y=h-{94 if j==0 else 57}:shadowcolor=black@0.65:shadowx=1:shadowy=1:enable='between(t,{a:.4f},{b:.4f})'")
    video=args.output/'training_showcase_v5.mp4'
    subprocess.run(['ffmpeg','-y','-v','warning','-framerate',str(args.fps),'-i',str(frames/'%05d.png'),
                    '-frames:v',str(count),'-vf',','.join(filters),'-c:v','libx264','-preset','slow','-crf','17',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    return video


def main():
    args=arguments();ids,starts,total=schedule_jobs()
    duration=[json.loads((B/'parts_v5'/p/'part.json').read_text())['schedule']['duration_s'] for p in ids]
    if args.encode_only:
        encode(args,starts,duration,total);return
    scene,backend=configure(args)
    # OIDN with auxiliary passes removes residual glass/arc speckle that
    # OptiX left in the same40-sample review frames; geometry stays unchanged.
    scene.cycles.denoiser='OPENIMAGEDENOISE'
    scene.cycles.denoising_input_passes='RGB_ALBEDO_NORMAL'
    scene.cycles.denoising_prefilter='ACCURATE'
    scene.cycles.denoising_quality='HIGH'
    scene.cycles.seed=31
    scene.cycles.use_animated_seed=False
    scene.cycles.adaptive_threshold=.025
    scene.cycles.max_bounces=8
    scene.cycles.transmission_bounces=6
    scene.cycles.glossy_bounces=4
    scene.cycles.transparent_max_bounces=8
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.render.image_settings.compression=15
    # A weak optical bloom affects only clipped highlights (arc and lamps).
    # Blender 5 uses an explicit compositor group output.
    group=bpy.data.node_groups.new('V5 sensor highlight bloom','CompositorNodeTree')
    group.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
    scene.compositing_node_group=group
    source=group.nodes.new('CompositorNodeRLayers')
    glare=group.nodes.new('CompositorNodeGlare')
    glare.inputs['Type'].default_value='Fog Glow'
    glare.inputs['Quality'].default_value='Medium'
    glare.inputs['Threshold'].default_value=2.5
    glare.inputs['Strength'].default_value=.12
    glare.inputs['Size'].default_value=.13
    out=group.nodes.new('NodeGroupOutput')
    group.links.new(source.outputs['Image'],glare.inputs['Image'])
    group.links.new(glare.outputs['Image'],out.inputs['Image'])
    from showcase_welding_fx_v5 import WeldingFX
    import showcase_factory_v5 as factory_module
    import showcase_motion_v6 as motion_module
    offsets=np.array([[x,y,0.] for y in (0,4.4,8.8,13.2) for x in (0,4.4,10.4,14.8)])
    model=RobotModel()
    trajectories=[WeldTrajectoryV5(p,model=model) for p in ids]
    scene_metadata_dir=args.output/'scene_metadata'
    factory=build_factory(offsets,floor_z=-.82,quality='final',metadata_dir=scene_metadata_dir,
                          robot_bases=[t.base_position for t in trajectories],overhead_cells=[12])
    steel=plate_material()
    torch=material('V5 torch | brushed stainless',(.34,.36,.37),.9,.24)
    copper=material('V5 wire | copper coated steel',(.46,.25,.12),.87,.28)
    rubber=material('V5 dress pack | EPDM',(.009,.012,.014),.04,.49)
    cache={};cells=[];holdings=[]
    for i,(part_id,off) in enumerate(zip(ids,offsets)):
        tr=trajectories[i]
        geo=np.load(B/'parts_v5'/part_id/'geometry.npz');parts=[]
        for j in range(tr.metadata['components']):
            obj=mesh_object(f'V5 cell {i+1:02} | {part_id} | {j}',geo[f'v{j}'],geo[f'f{j}'],[steel])
            bevel=obj.modifiers.new('Machined edge radius 0.10mm','BEVEL');bevel.width=.00010;bevel.segments=2
            parts.append(obj)
        holders=[]
        if hasattr(factory_module,'build_workholding'):
            holder=factory_module.build_workholding(part_id,tr.metadata,off,factory['materials'])
            holders=holder.get('rotating_objects',[]);holdings.append(holder)
        robots=robot_objects(model,i,cache,torch)
        if hasattr(factory_module,'build_dresspack_connector'):
            robots.extend(factory_module.build_dresspack_connector(tr,off,factory['materials'])['objects'])
        bpy.ops.mesh.primitive_cylinder_add(vertices=16,radius=tr.process['wire_diameter_mm']/2000,depth=.015)
        wire=bpy.context.object;wire.name=f'V5 cell {i+1:02} visible electrode';wire.data.materials.append(copper)
        process=dict(tr.process)
        hero_station=i in {0,1,2,3,12}
        phase_cache=B/'parts_v5'/part_id/'thermal_3d_v7.npz'
        if hero_station and phase_cache.exists():
            with np.load(phase_cache) as data:phase_params=json.loads(str(data['params']))
            geometry_sha=phase_params.get('geometry_source_sha256')
            if geometry_sha and geometry_sha!=hashlib.sha256((B/'parts_v5'/part_id/'geometry.npz').read_bytes()).hexdigest():raise RuntimeError('Stale actual-CAD 3D geometry cache: '+part_id)
            expected=phase_params.get('schedule_sha256',phase_params.get('source_schedule_sha256'))
            actual=hashlib.sha256((B/'parts_v5'/part_id/'source_schedule.npz').read_bytes()).hexdigest()
            if expected and expected!=actual:raise RuntimeError('Stale actual-geometry 3D phase schedule: '+part_id)
            if args.require_3d:
                provenance=json.loads(phase_cache.with_suffix('.provenance.json').read_text())
                if provenance['cache_sha256']!=hashlib.sha256(phase_cache.read_bytes()).hexdigest():
                    raise RuntimeError('Thermal cache/provenance mismatch: '+part_id)
                for name,digest in provenance['inputs_sha256'].items():
                    if digest!=hashlib.sha256((phase_cache.parent/name).read_bytes()).hexdigest():
                        raise RuntimeError('Stale actual-geometry 3D input: '+part_id+'/'+name)
                for key,name in [('source_sha256','weld_pool_3d.py'),('voxelizer_source_sha256','weld_volume_geometry.py')]:
                    if phase_params.get(key)!=hashlib.sha256((B/name).read_bytes()).hexdigest():
                        raise RuntimeError('Stale actual-geometry 3D solver: '+part_id+'/'+name)
            process['thermal_cache_path']=str(phase_cache)
        else:
            if hero_station and args.require_3d:raise RuntimeError('Missing actual-geometry 3D phase cache: '+str(phase_cache))
            process['thermal_cache_path']=str(B/'parts_v5'/part_id/'thermal_v5.npz')
        process['thermal_schedule']=str(B/'parts_v5'/part_id/'source_schedule.npz')
        process['duration_s']=tr.duration
        process['exposure_s']=1/(2*args.fps)
        fx=WeldingFX(f'V5 cell {i+1:02}',tr.metal,tr.outward,offset=off,process=process,
                     quality='hero' if hero_station else 'standard',seed=117+i)
        if hero_station:fx.attach_workpieces(parts)
        else:fx.set_spatter_workpieces(parts)
        st=tr.sample(0,offset=off)
        if hasattr(motion_module,'dresspack_points'):
            points=motion_module.dresspack_points(st)
        else:
            f=st.frames;s=f['shoulder_link'][:3,3];e=f['forearm_link'][:3,3];w=f['wrist_3_link'][:3,3]
            points=np.array([s+[0,.12,.10],(s+e)/2+[0,.14,.16],e+[0,.14,.14],(e+w)/2+[0,.14,.12],w+[0,.06,.05]])
        cable=_polyline(f'V5 cell {i+1:02} robot torch dress pack',points,.009,rubber)
        cells.append(dict(id=part_id,offset=off,trajectory=tr,parts=parts,robots=robots,holders=holders,wire=wire,fx=fx,cable=cable))
    if hasattr(factory_module,'merge_workholding_metadata'):
        factory_module.merge_workholding_metadata(factory,holdings,metadata_dir=scene_metadata_dir)
    for mat in bpy.data.materials:
        if not mat.name.startswith('Robot coating |'):continue
        shader=mat.node_tree.nodes.get('Principled BSDF')
        color=np.asarray(shader.inputs['Base Color'].default_value[:3])
        if color.max()-color.min()>.10:
            shader.inputs['Metallic'].default_value=.04
            shader.inputs['Roughness'].default_value=.37
            shader.inputs['Coat Weight'].default_value=.12
        elif color.max()<.10:
            shader.inputs['Metallic'].default_value=0
            shader.inputs['Roughness'].default_value=.45
            shader.inputs['Coat Weight'].default_value=.10
        else:
            shader.inputs['Metallic'].default_value=.75
            shader.inputs['Roughness'].default_value=.30
    bpy.ops.object.camera_add();camera=bpy.context.object;camera.name='V5 cinematic camera';scene.camera=camera
    camera.data.clip_start=.001;camera.data.clip_end=150;camera.data.sensor_width=36
    camera.data.dof.use_dof=True
    logs=[]

    def update(t,forced='film'):
        states=[]
        for i,c in enumerate(cells):
            tr=c['trajectory'];clock=t-starts[i];st=tr.sample(clock,offset=c['offset']);states.append(st)
            moved='last_q' not in c or not np.array_equal(st.q,c['last_q'])
            if moved:
                for obj,link,local in c['robots']:obj.matrix_world=Matrix((st.frames[link]@local).tolist())
                c['last_q']=st.q.copy()
            if 'last_part' not in c or not np.array_equal(st.part_transform,c['last_part']):
                for obj in c['parts']:obj.matrix_world=Matrix(st.part_transform.tolist())
                for item in c['holders']:
                    if isinstance(item,dict):obj,local=item['object'],item['local_matrix']
                    else:obj,local=item if isinstance(item,tuple) else (item,np.eye(4))
                    obj.matrix_world=Matrix((st.part_transform@np.asarray(local)).tolist())
                c['last_part']=st.part_transform.copy()
            transform=st.part_transform.copy();transform[:3,3]-=c['offset']
            c['fx'].update(max(0,clock),st.contact-c['offset'],st.wire_tip-c['offset'],st.emitting,st.progress,
                           normal=st.outward,travel_speed=st.surface_travel_speed_m_s,
                           power_fraction=st.power_fraction,part_transform=transform,nozzle_world=st.nozzle)
            actual_tip=c['fx'].electrode_tip_world
            wire_state=np.r_[st.nozzle,actual_tip]
            if 'last_wire' not in c or not np.array_equal(wire_state,c['last_wire']):
                wire=c['wire'];wire.location=(st.nozzle+actual_tip)*.5
                wire.rotation_euler=Vector(actual_tip-st.nozzle).to_track_quat('Z','Y').to_euler()
                wire.scale.z=np.linalg.norm(actual_tip-st.nozzle)/.015
                c['last_wire']=wire_state.copy()
            if moved and hasattr(motion_module,'dresspack_points'):
                points=motion_module.dresspack_points(st)
                for p,co in zip(c['cable'].data.splines[0].points,points):p.co=(*co,1)
        mode,index=render_camera(camera,scene,t,states,cells,starts,total,forced)
        return states,mode,index

    update(0)
    if args.save_scene:bpy.ops.wm.save_as_mainfile(filepath=str(args.output/'welding_training_factory_v5.blend'))
    print('V5_READY',json.dumps(dict(cells=len(cells),objects=len(bpy.data.objects),duration_s=total,fps=args.fps)),flush=True)
    frame_dir=args.output/'frames';frame_dir.mkdir(exist_ok=True)
    if args.time is not None:shots=[(args.time,args.shot)]
    elif args.stills:
        shots=[(2.5,'hall')]+[(starts[i]+min(6,duration[i]*.5),name) for name,i in FILM_SHOTS]+[(total-1,'closing')]
    else:
        end=min(math.ceil(total*args.fps),args.end_frame if args.end_frame is not None else 10**9)
        shots=[(i/args.fps,'film') for i in range(args.start_frame,end)]
    began=time.perf_counter();previous=0.
    for moment,forced in shots:
        update_began=time.perf_counter()
        # Rehydrate ballistic particles over skipped preview/resume intervals;
        # thermal fields and attached bead state are random-access caches.
        if moment<previous:previous=max(0,moment-.7)-1/args.fps
        begin=max(previous,moment-.7)
        if moment-previous>.10:
            for i,c in enumerate(cells):
                if not getattr(c['fx'],'fusion_enabled',False):continue
                clock=max(0,begin-starts[i]);state=c['trajectory'].sample(clock,offset=c['offset'])
                local=state.part_transform.copy();local[:3,3]-=c['offset']
                c['fx'].advance_fusion_history(clock,part_transform=local)
        for t in np.arange(begin+1/args.fps,moment,1/args.fps):update(float(t),forced)
        states,mode,index=update(moment,forced);previous=moment
        file=(args.output/f'{forced}.png') if args.stills or args.time is not None else frame_dir/f'{round(moment*args.fps):05d}.png'
        update_seconds=time.perf_counter()-update_began
        render_began=time.perf_counter()
        if not(args.skip_existing and file.exists()):
            scene.render.filepath=str(file);bpy.ops.render.render(write_still=True)
        hero=states[index] if index>=0 else states[0]
        row=dict(frame=round(moment*args.fps),time_s=moment,shot=mode,phase=hero.phase,progress=hero.progress,
                 update_s=update_seconds,render_s=time.perf_counter()-render_began,
                 active_cells=sum(st.emitting for st in states),image=str(file.relative_to(args.output)),
                 camera_position=list(camera.location),camera_rotation=list(camera.rotation_euler),
                 focal_length_mm=camera.data.lens,exposure=scene.view_settings.exposure,
                 welding_effects=cells[index]['fx'].last_diagnostics if index>=0 else None)
        logs.append(row)
        print('V5_FRAME',json.dumps(row),'elapsed_s',round(time.perf_counter()-began,2),flush=True)
    report=dict(renderer='Blender Cycles',device=backend,denoiser=scene.cycles.denoiser,resolution=[args.width,args.height],samples=args.samples,
                fps=args.fps,duration_s=total,frames_expected=math.ceil(total*args.fps),unique_cells=ids,
                starts_s=starts.tolist(),complete_hero_jobs=[ids[i] for _,i in FILM_SHOTS],factory_sign='集萃智造焊接训练场 / JITRI',
                thermal_model='Hero actual-CAD 3D enthalpy/phase caches when present, with volume-conserving quasi-static capillary fusion boundaries; background reduced enthalpy fields. No liquid momentum/MHD solver.',
                per_cell_thermal=[dict(part=c['id'],cache=c['fx'].thermal_cache_path,model_version=c['fx'].field.params.get('model_version',5),unified_fusion=bool(getattr(c['fx'],'fusion_enabled',False))) for c in cells],
                motion='full approach, ignition, full physical joint, crater, postflow and retreat; 1 film second = 1 program second',
                frames=logs)
    tag='stills' if args.stills or args.time is not None else f'render_{args.start_frame:05d}'
    (args.output/f'{tag}_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if not args.stills and args.time is None and args.start_frame==0 and args.end_frame is None and not args.no_encode:
        encode(args,starts,duration,total)


if __name__=='__main__':main()
