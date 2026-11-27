"""Complete end-to-end weld jobs, with an explicit one-axis pipe positioner.

Runtime sampling uses numpy only.  The optional generation/planning CLI uses
the existing scipy/trimesh/mplib environment, the supplied URDF and full CAD
collision meshes. V4 assets, trajectories and reports are never overwritten.
"""
from __future__ import annotations

from project_paths import WELDING_CELL_ROOT
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from showcase_motion import RobotModel, _unit, _rotation, _quat, _slerp_matrix

PARTS = ROOT / "parts_v5"
HERO_IDS = ["butt_full_v5", "tee_full_v5", "pipe_circle_v5"]
FAMILIES = ["butt_full_v5", "tee_full_v5", "pipe_circle_v5", "curved_rib_full_v5"]


def ease(value):
    value = np.clip(value, 0., 1.)
    return value**3 * (10. + value * (-15. + 6.*value))


def travel_profile(elapsed, length, speed, ramp=.3):
    """Cosine acceleration/deceleration; exact full distance, bounded speed."""
    total = length/speed + ramp
    elapsed = float(np.clip(elapsed, 0., total))
    if elapsed < ramp:
        distance = speed*.5*(elapsed-ramp/np.pi*np.sin(np.pi*elapsed/ramp))
        velocity = speed*.5*(1-np.cos(np.pi*elapsed/ramp))
    elif elapsed > total-ramp:
        remaining = total-elapsed
        distance = length-speed*.5*(remaining-ramp/np.pi*np.sin(np.pi*remaining/ramp))
        velocity = speed*.5*(1-np.cos(np.pi*remaining/ramp))
    else:
        distance, velocity = speed*(elapsed-ramp*.5), speed
    return float(distance), float(velocity), float(total)


def _part_transform(metadata, angle=0., offset=(0., 0., 0.)):
    transform = np.eye(4)
    transform[:3, :3] = _rotation([0, 0, 1], angle)
    transform[:3, 3] = np.asarray(metadata.get("part_translation_m", [0, 0, 0]))+offset
    return transform


def _path_at(metadata, progress):
    geometry = metadata["seam_definition"]
    if geometry["kind"] == "line":
        a, b = np.asarray(geometry["start"]), np.asarray(geometry["end"])
        return a*(1-progress)+b*progress, _unit(geometry["outward"]), _unit(b-a)
    angle = geometry["start_angle_rad"]+progress*geometry["sweep_angle_rad"]
    radial = np.array([np.cos(angle), np.sin(angle), 0.])
    contact = radial*geometry["radius_m"]+[0., 0., geometry["z_m"]]
    normal = _unit(radial+np.array([0., 0., 1.]))
    tangent = np.array([-np.sin(angle), np.cos(angle), 0.])
    return contact, normal, tangent


def program_state(metadata, time):
    """Analytic process clock and part-attached contact, before robot FK."""
    schedule = metadata["schedule"]
    clock = float(np.clip(time, 0., schedule["duration_s"]))
    travel_time = clock-schedule["weld_start_s"]
    distance, speed, _ = travel_profile(travel_time, metadata["seam_length_m"],
                                       metadata["process_card"]["simulation_travel_speed_m_s"])
    progress = distance/metadata["seam_length_m"]
    if time < 0:
        phase = "waiting"
    elif time < schedule["ignition_start_s"]:
        phase = "approach"
    elif time < schedule["weld_start_s"]:
        phase = "ignition"
    elif time < schedule["weld_end_s"]:
        phase = "welding"
    elif time < schedule["arc_end_s"]:
        phase = "crater"
    elif time < schedule["retreat_start_s"]:
        phase = "postflow"
    elif time < schedule["duration_s"]:
        phase = "retreat"
    else:
        phase = "complete"
    if phase == "ignition":
        power = .25+.75*ease((clock-schedule["ignition_start_s"])
                             /(schedule["weld_start_s"]-schedule["ignition_start_s"]))
    elif phase == "welding":
        power = 1.
    elif phase == "crater":
        power = 1.-.75*ease((clock-schedule["weld_end_s"])
                            /(schedule["arc_end_s"]-schedule["weld_end_s"]))
    else:
        power = 0.
    wfs = power
    if phase == "crater":
        # Stop wire before final arc cutoff to avoid freezing it into the pool.
        wfs *= float(np.clip((schedule["arc_end_s"]-clock)
                             /schedule.get("burnback_duration_s",.05),0.,1.))
    contact_part, normal_part, tangent_part = _path_at(metadata, progress)
    positioner_angle = -2*np.pi*progress if metadata.get("positioner") else 0.
    part = _part_transform(metadata, positioner_angle)
    contact = (part @ np.r_[contact_part, 1.])[:3]
    normal = part[:3, :3] @ normal_part
    tangent = part[:3, :3] @ tangent_part
    tilt = np.radians(metadata["process_card"]["travel_angle_applied_deg"])
    stand_off = metadata["process_card"]["sim_tcp_standoff_mm"]/1000
    away = _unit(normal*np.cos(tilt)-tangent*np.sin(tilt))
    target = contact+away*stand_off
    if phase in ("waiting", "approach"):
        target += (normal*.045+[0, 0, .065])*(1-ease(clock/schedule["ignition_start_s"]))
    elif phase in ("retreat", "complete"):
        target += (normal*.045+[0, 0, .065])*ease(
            (clock-schedule["retreat_start_s"])/(schedule["duration_s"]-schedule["retreat_start_s"]))
    z = -away
    x = _unit(tangent-z*np.dot(tangent, z))
    y = np.cross(z, x)
    rotation = np.stack([x, y, z], axis=1)
    return dict(clock=clock, phase=phase, progress=progress, power_fraction=float(power),
                wfs_fraction=float(wfs), surface_speed=speed if phase == "welding" else 0.,
                contact_part=contact_part, outward_part=normal_part,
                tangent_part=tangent_part, positioner_angle=positioner_angle,
                part_transform=part, contact=contact, outward=normal,
                tangent=tangent, target=target, rotation=rotation)


@dataclass
class MotionStateV5:
    q: np.ndarray
    frames: dict
    tcp: np.ndarray
    wire_tip: np.ndarray
    nozzle: np.ndarray
    wire_axis: np.ndarray
    contact: np.ndarray
    outward: np.ndarray
    tangent: np.ndarray
    phase: str
    progress: float
    emitting: bool
    gap_m: float
    position_error_m: float
    orientation_error_rad: float
    travel_speed_m_s: float
    arc_alignment_deg: float
    clock: float
    surface_travel_speed_m_s: float
    part_transform: np.ndarray
    contact_part: np.ndarray
    outward_part: np.ndarray
    tangent_part: np.ndarray
    positioner_angle: float
    positioner_speed_rad_s: float
    power_fraction: float
    wfs_fraction: float
    shielding_gas: bool
    part_id: str

    def __getitem__(self, key):
        return getattr(self, key)


class WeldTrajectoryV5:
    """A complete job from safe approach through crater, postflow and retreat."""
    def __init__(self, part_id, model=None):
        self.part_id, self.folder = part_id, PARTS/part_id
        self.model = model or RobotModel()
        self.metadata = json.loads((self.folder/"part.json").read_text())
        self.process = self.metadata["process_card"]
        self.path = self.folder/"trajectory.npz"
        with np.load(self.path, allow_pickle=False) as data:
            self.data = {key: data[key] for key in data.files}
        self.time, self.base_position = self.data["time"], self.data["base_position"]
        self.metal, self.outward = self.data["metal"], self.data["outward"]
        self.arc_length = self.data["metal_s"]
        self.length = float(self.metadata["seam_length_m"])
        self.schedule = self.metadata["schedule"]
        self.duration = float(self.schedule["duration_s"])
        self.weld_start, self.weld_end = (self.schedule[key] for key in ("weld_start_s", "weld_end_s"))
        self.arc_start, self.arc_end = (self.schedule[key] for key in ("ignition_start_s", "arc_end_s"))
        self.positioner = bool(self.metadata.get("positioner"))
        self.quaternions = np.asarray([_quat(matrix) for matrix in self.data["rotation"]])

    def sample(self, time, offset=(0., 0., 0.), joint_positions=None):
        p = program_state(self.metadata, time)
        clock, offset = p["clock"], np.asarray(offset)
        k = int(np.clip(np.searchsorted(self.time, clock, side="right")-1, 0, len(self.time)-2))
        dt = self.time[k+1]-self.time[k]
        u = float(np.clip((clock-self.time[k])/dt, 0, 1))
        q = self.data["q"][k]*(1-u)+self.data["q"][k+1]*u
        if joint_positions is not None:
            q = np.asarray(joint_positions)
        frames = self.model.frames(q, self.base_position+offset)
        tcp = frames["welding_tcp"][:3, 3]
        wire_axis = frames["welding_tcp"][:3, 2]
        rotation = _slerp_matrix(self.quaternions[k], self.quaternions[k+1], u)
        error = float(np.linalg.norm(tcp-p["target"]-offset))
        angle = float(np.arccos(np.clip((np.trace(rotation.T@frames["welding_tcp"][:3,:3])-1)/2,-1,1)))
        contact = p["contact"]+offset
        gap = float(np.linalg.norm(tcp-contact))
        alignment = float(np.degrees(np.arccos(np.clip(np.dot(wire_axis,_unit(contact-tcp)),-1,1))))
        limits = bool(np.all(q >= self.model.lower-1e-8) and np.all(q <= self.model.upper+1e-8))
        emitting = (p["phase"] in ("ignition","welding","crater") and limits
                    and error < .0005 and angle < np.radians(2)
                    and .0005 < gap < .008 and alignment < 8)
        qdot = (self.data["q"][k+1]-self.data["q"][k])/dt
        velocity = np.zeros(3)
        for joint in self.model.joints:
            i = joint["index"]
            if i is not None:
                frame = frames[joint["parent"]]@joint["origin"]
                velocity += np.cross(frame[:3,:3]@joint["axis"],tcp-frame[:3,3])*qdot[i]
        part = p["part_transform"].copy()
        part[:3,3] += offset
        speed = float(np.linalg.norm(velocity)) if 0 <= time < self.duration else 0.
        return MotionStateV5(
            q,frames,tcp,tcp.copy(),frames["torch_wire"][:3,3],wire_axis,contact,
            p["outward"],p["tangent"],p["phase"],p["progress"],bool(emitting),gap,
            error,angle,speed,alignment,clock,p["surface_speed"],part,p["contact_part"],
            p["outward_part"],p["tangent_part"],p["positioner_angle"],
            -p["surface_speed"]/self.metadata["seam_definition"].get("radius_m",1.) if self.positioner else 0.,
            p["power_fraction"],p["wfs_fraction"],
            self.schedule["ignition_start_s"]-self.schedule.get("preflow_duration_s",.2)
            <= time < self.schedule["retreat_start_s"],self.part_id)


def dresspack_attachment(state):
    """World port, outward normal, and the physical service-coupler contract.

    Curved jobs and the reversed-roll Tee variant use an explicit robotic
    adapter side connector. The renderer must model that connector; its axis
    and dimensions are returned here instead of hiding an internal cable jump.
    """
    part_id=getattr(state,"part_id","")
    if (part_id.startswith("curved_rib") or part_id=="tee_full_v5_01"
            or part_id.startswith("pipe_circle_v5_")):
        axis=np.array([1.,0.,0.]) if part_id.startswith("curved_rib") else np.array([0.,-1.,0.])
        frame=state.frames["wrist_3_link"]
        point=axis*.065+[0,0,.024]
        port=(frame@np.r_[point,1.])[:3]
        spec=dict(kind="robotic adapter side service connector",frame="wrist_3_link",
                  axis_local=axis.tolist(),start_local_m=(axis*.035+[0,0,.024]).tolist(),
                  end_local_m=point.tolist(),radius_m=.011,
                  assembly="fixed elbow/coupler supplies torch internally from the robotic adapter; must be modeled explicitly")
        return port,frame[:3,:3]@axis,spec
    frame=state.frames["torch_body"]
    port=(frame@np.array([-.23,0.,.158,1.]))[:3]
    return port,frame[:3,:3]@np.array([-1.,0.,0.]),dict(kind="original CAD rear grip port",frame="torch_body")


def dresspack_points(state, samples_per_span=7):
    """Actual WORLD polyline for a 9 mm dress pack, shared with its audit.

    The route follows a raised rear-side loop rather than crossing the table.
    The final CAD port is on the upper torch body; only the last 25 mm is an
    intentional attachment region in robot/cable contact checks.
    """
    frames=state.frames
    base=frames["base_link"][:3,3]
    shoulder=frames["shoulder_link"][:3,3]
    elbow=frames["forearm_link"][:3,3]
    wrist=frames["wrist_3_link"][:3,3]
    # CAD grip's flat rear end is an actual surface at x=-.23. Approaching
    # along -X stays outside the complete torch, unlike an arbitrary side port.
    port,normal,_=dresspack_attachment(state)
    safe_z=max(float(frame[2,3]) for frame in frames.values())+.45
    outer=port+normal*.50
    controls=np.asarray([base+[0,.26,.15],shoulder+[0,.55,.35],
                         elbow+[0,.55,.35],
                         [outer[0],outer[1],safe_z],
                         port+normal*.30,port+normal*.15,port+normal*.009])
    # Circular corner fillets bound curvature and remain in the control polygon
    # hull. Uniform final resampling gives the renderer exactly 96 POLY points.
    angles=[];cuts=np.zeros(len(controls));lengths=np.linalg.norm(np.diff(controls,axis=0),axis=1)
    for i,(a,b,c) in enumerate(zip(controls[:-2],controls[1:-1],controls[2:]),1):
        angle=float(np.arccos(np.clip(np.dot(_unit(b-a),_unit(c-b)),-1.,1.)))
        angles.append(angle)
        if angle>1e-4:
            cuts[i]=min(.07*np.tan(angle/2),.85*lengths[i-1],.85*lengths[i])
    for _ in range(3):
        for i,length in enumerate(lengths):
            if cuts[i]+cuts[i+1]>length*.96:
                scale=length*.96/(cuts[i]+cuts[i+1]);cuts[i]*=scale;cuts[i+1]*=scale
    points=[controls[0]]
    for i,(a,b,c) in enumerate(zip(controls[:-2],controls[1:-1],controls[2:]),1):
        incoming,outgoing=_unit(b-a),_unit(c-b)
        angle=float(np.arccos(np.clip(np.dot(incoming,outgoing),-1.,1.)))
        if angle<1e-4:
            points.append(b);continue
        cut=cuts[i]
        radius=cut/np.tan(angle/2)
        start=b-incoming*cut
        inward=_unit(outgoing-incoming*np.dot(incoming,outgoing))
        center=start+inward*radius
        axis=_unit(np.cross(incoming,outgoing))
        points.append(start)
        for theta in np.linspace(0.,angle,max(4,int(np.ceil(angle/.12)))+1)[1:]:
            points.append(center+_rotation(axis,theta)@(start-center))
    points.append(controls[-1])
    points=np.asarray(points)
    distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    # Remove zero-length joins before one-dimensional interpolation.
    keep=np.r_[True,np.diff(distances)>1e-10]
    points,distances=points[keep],distances[keep]
    sample=np.linspace(0.,distances[-1],96)
    return np.stack([np.interp(sample,distances,points[:,i]) for i in range(3)],axis=1)


def _sector_mesh(ri, ro, height, bottom, start, end, sections=96):
    import trimesh
    angles = np.linspace(start,end,sections+1)
    vertices = np.array([[r*np.cos(a),r*np.sin(a),z] for a in angles
                         for z in (bottom,bottom+height) for r in (ri,ro)])
    faces = []
    for i in range(sections):
        a,b = i*4,(i+1)*4
        for face in ((a,a+1,b+1,b),(a+2,b+2,b+3,a+3),
                     (a,b,b+2,a+2),(a+1,a+3,b+3,b+1)):
            faces.extend([(face[0],face[1],face[2]),(face[0],face[2],face[3])])
    for face in ((0,2,3,1),(sections*4,sections*4+1,sections*4+3,sections*4+2)):
        faces.extend([(face[0],face[1],face[2]),(face[0],face[2],face[3])])
    mesh = trimesh.Trimesh(vertices,faces,process=True)
    mesh.fix_normals()
    return mesh


def generate_parts(variants=4):
    import trimesh
    catalog = []
    for variant in range(variants):
        for family in FAMILIES:
            ident = family if variant == 0 else f"{family}_{variant:02}"
            folder = PARTS/ident
            folder.mkdir(parents=True, exist_ok=True)
            t, components = .003, []
            def box(name,size,center):
                mesh=trimesh.creation.box(size);mesh.apply_translation(center);components.append((name,mesh))
            process = dict(wire_diameter_mm=.9,wfs_m_min=5.7,current_A_approx=160,voltage_V=21,
                           travel_m_min=.5,simulation_travel_speed_m_s=.5/60,
                           process="MAG / GMAW short-circuit",transfer_mode="short_circuit",
                           transfer_frequency_Hz=110,shielding_gas="100% CO2",polarity="DCEP",
                           sim_tcp_standoff_mm=3.,travel_angle_applied_deg=10.,
                           status="unqualified simulation preset; no weld quality or certified WPS claim",
                           source_url="https://ch-delivery.lincolnelectric.com/api/public/content/3966f03d7d874608a20d73baf0795626?v=f6ebcd4e",
                           source_printed_page=67,base_material="generic low-carbon steel",thickness_m=t,
                           ctwd_status="CAD nozzle and visible wire; contact tip not physically calibrated")
            translation, positioner = [0.,0.,0.], None
            if family == "butt_full_v5":
                length, width, gap = .08+.004*variant,.22+.01*variant,.0003
                box("left square-edge plate",[width/2-gap/2,length,t],[-width/4-gap/4,0,t/2])
                box("right square-edge plate",[width/2-gap/2,length,t],[width/4+gap/4,0,t/2])
                seam=dict(kind="line",start=[0,-length/2,t],end=[0,length/2,t],outward=[0,0,1])
                label="完整平板对接"
            elif family == "tee_full_v5":
                length, width, height = .08+.004*variant,.20+.01*variant,.065+.005*variant
                box("base plate",[width,.14,t],[0,0,t/2])
                box("upright web",[t,length,height],[-.045+t/2,0,t+height/2])
                seam=dict(kind="line",start=[-.045,-length/2,t],end=[-.045,length/2,t],outward=[-2**-.5,0,2**-.5])
                process.update(process="Pulsed MAG / GMAW-P",transfer_mode="pulsed",current_A_approx=150,
                               voltage_V=23,shielding_gas="92% Ar / 8% CO2",transfer_frequency_Hz=150,
                               pulse_peak_current_A=320,pulse_base_current_A=60,pulse_duty_fraction=90/260,
                               pulse_scope="illustrative single-wire pulsed MAG preset; hardware synergic line and WPS require qualification")
                label="完整T形角焊（脉冲MAG）"
            elif family == "pipe_circle_v5":
                radius, height = .024+.002*variant,.07+.005*variant
                for name,inner,outer,h,z in [("flange",radius-t,radius+.045,t,t/2),
                                              ("tube",radius-t,radius,height,t+height/2)]:
                    mesh=trimesh.creation.annulus(inner,outer,h,sections=192);mesh.apply_translation([0,0,z]);components.append((name,mesh))
                seam=dict(kind="circle",radius_m=radius,z_m=t,start_angle_rad=float(np.pi),sweep_angle_rad=float(2*np.pi),closed=True)
                length = 2*np.pi*radius
                translation=[0.,0.,.12]
                positioner=dict(axis=[0,0,1],translation_m=translation,angle_start_rad=0.,angle_end_rad=float(-2*np.pi),
                                rotating_part="entire flange and tube",support_radius_m=.105,support_top_z_m=.12,
                                motion="continuous unwrapped full turn; cosine acceleration/deceleration; no hidden rotation or pose reset")
                label="完整360度管板环焊（单轴变位机）"
            else:
                radius,height=.06+.002*variant,.06+.005*variant
                box("base plate",[.22,.22,t],[0,0,t/2])
                components.append(("rolled curved rib",_sector_mesh(radius-t,radius,height,t,np.pi*.75,np.pi*1.25)))
                seam=dict(kind="arc",radius_m=radius,z_m=t,start_angle_rad=float(np.pi*.75),sweep_angle_rad=float(np.pi*.5),closed=False)
                length=radius*np.pi*.5
                label="完整曲线加强筋角焊"
            if seam["kind"] == "line":
                length=float(np.linalg.norm(np.asarray(seam["end"])-seam["start"]))
            duration=length/process["simulation_travel_speed_m_s"]+.3
            schedule=dict(ignition_start_s=2.2,weld_start_s=2.35,weld_end_s=2.35+duration,
                          arc_end_s=2.65+duration,retreat_start_s=3.15+duration,duration_s=5.15+duration,
                          speed_ramp_s=.3,crater_duration_s=.3,postflow_duration_s=.5,
                          preflow_duration_s=.2,burnback_duration_s=.05,
                          phases=["approach","ignition","welding","crater","postflow","retreat","complete"])
            process.update(ignition_start_s=schedule["ignition_start_s"],weld_start_s=schedule["weld_start_s"],
                           weld_end_s=schedule["weld_end_s"],arc_end_s=schedule["arc_end_s"],
                           weld_duration_s=duration,thickness_m=t,
                           physical_plate_thickness_m=t,
                           thermal_effective_thickness_m=t*(1. if family=="butt_full_v5" else 1.5),
                           thermal_branch_factor=1. if family=="butt_full_v5" else 1.5,
                           thermal_geometry_model="unfolded 2D effective two-branch butt joint" if family=="butt_full_v5" else "unfolded 2D effective 3-branch junction; no 3D CFD")
            metadata=dict(id=ident,family=family,variant=variant,label_zh=label,
                          source="v5 complete-joint procedural solids, no trimmed endpoints",seam_definition=seam,
                          seam_length_m=length,seam_scope="entire physical selected joint, first boundary to last boundary; no 15 mm endpoint truncation",
                          components=len(components),component_names=[name for name,_ in components],
                          part_translation_m=translation,positioner=positioner,process_card=process,schedule=schedule,
                          closed_components=all(mesh.is_watertight and mesh.volume>0 for _,mesh in components),
                          run_on_off_tabs="not required for this small demonstration joint; arc initiates at exact edge, stationary crater fill at exact final edge; production tabs/WPS require design qualification")
            if family=="butt_full_v5":
                metadata.update(root_gap_m=gap,fit_up_scope="selected 0.3 mm close fit-up for these 3 mm training plates; not a universal WPS or qualified production tolerance")
            if not metadata["closed_components"]:
                raise ValueError(f"Invalid component solid: {ident}")
            arrays={key:value for i,(_,mesh) in enumerate(components) for key,value in
                    [(f"v{i}",mesh.vertices.astype(np.float32)),(f"f{i}",mesh.faces.astype(np.int32))]}
            np.savez_compressed(folder/"geometry.npz",**arrays)
            combined=trimesh.util.concatenate([mesh for _,mesh in components])
            combined.export(folder/"assembly.ply");combined.export(folder/"assembly.stl")
            progress=np.linspace(0,1,max(81,int(np.ceil(length/.0005))+1))
            path=[_path_at(metadata,float(value)) for value in progress]
            np.savez_compressed(folder/"seam.npz",points=np.asarray([p[0] for p in path]),
                                outward=np.asarray([p[1] for p in path]),s=progress*length)
            (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
            catalog.append(metadata)
    (PARTS/"catalog.json").write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+"\n")
    return catalog


def _planner(metadata, base):
    import mplib
    from mplib.collision_detection import fcl
    folder=PARTS/metadata["id"]
    pose=_part_transform(metadata);pose[:3,3]-=base
    mesh=fcl.load_mesh_as_BVH(str(folder/"assembly.ply"),np.ones(3))
    workpiece=fcl.FCLObject("v5 workpiece",mplib.Pose(pose),[fcl.CollisionObject(mesh)],[mplib.Pose()])
    table=np.eye(4);table[:3,3]=[0,0,-.045]-base
    objects=[workpiece,fcl.FCLObject("v5 table",mplib.Pose(table),[fcl.CollisionObject(fcl.Box(1.8,1.6,.09))],[mplib.Pose()])]
    if metadata.get("positioner"):
        pose=np.eye(4);pose[:3,3]=[0,0,.06]-base
        objects.append(fcl.FCLObject("v5 positioner support",mplib.Pose(pose),
                                    [fcl.CollisionObject(fcl.Cylinder(.105,.12))],[mplib.Pose()]))
    planner=mplib.Planner(urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),
                          srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),move_group="welding_tcp",objects=objects)
    return planner,mesh


def _set_part_pose(planner, mesh, metadata, base, angle):
    import mplib
    from mplib.collision_detection import fcl
    pose=_part_transform(metadata,angle);pose[:3,3]-=base
    planner.planning_world.remove_object("v5 workpiece")
    planner.planning_world.add_object(fcl.FCLObject("v5 workpiece",mplib.Pose(pose),
                                                  [fcl.CollisionObject(mesh)],[mplib.Pose()]))


def plan_one(part_id, check_cable=False):
    if str(WELDING_CELL_ROOT) not in sys.path:
        sys.path.insert(0,str(WELDING_CELL_ROOT))
    from iimt_kinematics import IIMT5
    folder=PARTS/part_id;metadata=json.loads((folder/"part.json").read_text())
    base=np.array([-.62 if metadata["family"]=="curved_rib_full_v5" else -.5,0.,.018])
    model=RobotModel();kin=IIMT5()
    tool=np.asarray(json.loads((WELDING_CELL_ROOT / 'robot/tool_report.json').read_text())["flange_to_tcp"])
    planner,mesh=_planner(metadata,base)
    if check_cable:
        from types import SimpleNamespace
        from showcase_v5_audit import capsule_object
        def cable_ok(q):
            points=dresspack_points(SimpleNamespace(frames=model.frames(q,base),part_id=part_id))
            cable=capsule_object("planned dresspack",points,.009,origin=base,trim_end=.025)
            planner.robot.set_qpos(q,True)
            return not planner.robot.get_fcl_model().check_collision_with(cable)
    schedule=metadata["schedule"]
    bounds=[0.,schedule["ignition_start_s"],schedule["weld_start_s"],schedule["weld_end_s"],
            schedule["arc_end_s"],schedule["retreat_start_s"],schedule["duration_s"]]
    times=np.unique(np.concatenate([np.linspace(a,b,max(3,int(np.ceil((b-a)/.06))+1))
                                    for a,b in zip(bounds[:-1],bounds[1:])]+[np.asarray(bounds)]))
    program=[program_state(metadata,float(t)) for t in times]
    old=ROOT/"parts"/({"butt_full_v5":"butt_coupon_00","tee_full_v5":"tee_joint_00",
                       "pipe_circle_v5":"pipe_flange_01","curved_rib_full_v5":"pipe_flange_03"}[metadata["family"]])/"trajectory.npz"
    oldq=np.load(old)["q"]
    rng=np.random.default_rng(507+sum(part_id.encode()))
    seeds=[oldq[0],oldq[len(oldq)//2],np.array([.2,-1.2,1.4,-1.1,1.,.3])]
    seeds += [rng.uniform(np.maximum(model.lower,-2.5),np.minimum(model.upper,2.5)) for _ in range(12)]
    failures={};found=None
    rolls=[0.,np.pi,-np.pi/2,np.pi/2,np.pi/4,-np.pi/4,3*np.pi/4,-3*np.pi/4]
    if check_cable:
        rolls += [float(a) for a in np.arange(-np.pi,np.pi,np.pi/12)
                  if all(abs(a-b)>1e-6 for b in rolls)]
    for roll in rolls:
        rotations=[p["rotation"]@_rotation([0,0,1],roll) for p in program]
        for seed in seeds:
            q=seed.copy();qs=[];ok=True
            for i,(p,rotation) in enumerate(zip(program,rotations)):
                target=np.eye(4);target[:3,:3]=rotation;target[:3,3]=p["target"]-base
                if i and np.allclose(target,previous_target,atol=1e-11):
                    qn=q.copy();ep=er=0.
                else:
                    qn,ep,er=kin.ik(target,q,tool)
                if ep>2e-5 or er>2e-4 or (qs and np.max(abs(qn-q))>.20):
                    ok=False;break
                if metadata.get("positioner"):
                    _set_part_pose(planner,mesh,metadata,base,p["positioner_angle"])
                contacts=planner.check_for_self_collision(qn)+planner.check_for_env_collision(qn)
                if contacts:
                    pair=str([(c.link_name1,c.link_name2) for c in contacts]);failures[pair]=failures.get(pair,0)+1
                    ok=False;break
                if check_cable and not cable_ok(qn):
                    failures["dresspack/robot contact"]=failures.get("dresspack/robot contact",0)+1
                    ok=False;break
                qs.append(qn);q=qn;previous_target=target.copy()
            if ok:
                qs=np.asarray(qs);velocity=np.diff(qs,axis=0)/np.diff(times)[:,None]
                if np.any(abs(velocity)>model.velocity*.8):
                    ok=False
                if ok:
                    found=(qs,np.asarray(rotations),roll);break
        if found is not None:
            break
    if found is None:
        (folder/"planning_failure.json").write_text(json.dumps(failures,indent=2))
        raise RuntimeError(f"No full collision-free branch: {part_id}: {failures}")
    q,rotations,roll=found
    seam=np.load(folder/"seam.npz")
    source_times=np.unique(np.r_[np.arange(0,schedule["duration_s"],.01),bounds])
    source=[program_state(metadata,float(t)) for t in source_times]
    np.savez_compressed(folder/"trajectory.npz",q=q,time=times,
                        tcp=np.asarray([p["target"] for p in program]),rotation=rotations,base_position=base,
                        metal=seam["points"],outward=seam["outward"],metal_s=seam["s"],
                        weld_start=schedule["weld_start_s"],weld_end=schedule["weld_end_s"],
                        positioner_angle=np.asarray([p["positioner_angle"] for p in program]),
                        progress=np.asarray([p["progress"] for p in program]),
                        source_time_s=source_times,source_progress=np.asarray([p["progress"] for p in source]),
                        source_power_fraction=np.asarray([p["power_fraction"] for p in source]),
                        source_wfs_fraction=np.asarray([p["wfs_fraction"] for p in source]))
    np.savez_compressed(folder/"source_schedule.npz",time_s=source_times,
                        progress=np.asarray([p["progress"] for p in source]),
                        power_fraction=np.asarray([p["power_fraction"] for p in source]),
                        wfs_fraction=np.asarray([p["wfs_fraction"] for p in source]))
    metadata["planning"]=dict(status="full program IK and sampled CAD collision checks passed",torch_roll_rad=roll,
                               base_position_m=base.tolist(),knots=len(q),continuous_collision_proof=False,
                               tool="resolved CAD nozzle + 15 mm visible wire; flange adapter +4 mm",arc_gap_mm=3.,
                               dresspack_checked_at_ik_knots=bool(check_cable))
    (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
    print("V5_PLANNED",part_id,"duration",round(schedule["duration_s"],4),"knots",len(q),"roll",roll,flush=True)
    return metadata


def audit_one(part_id, dt=.02):
    trajectory=WeldTrajectoryV5(part_id);model=trajectory.model
    planner,mesh=_planner(trajectory.metadata,trajectory.base_position)
    times=np.unique(np.r_[np.arange(0,trajectory.duration,dt),trajectory.time,
                          (trajectory.time[1:]+trajectory.time[:-1])/2,trajectory.duration,
                          list(trajectory.schedule[k] for k in ["ignition_start_s","weld_start_s","weld_end_s","arc_end_s","retreat_start_s"])])
    collisions=[];rejected=[];errors=[];gaps=[];limits=0;angles=[]
    for t in times:
        state=trajectory.sample(float(t));errors.append(state.position_error_m)
        if trajectory.positioner:
            _set_part_pose(planner,mesh,trajectory.metadata,trajectory.base_position,state.positioner_angle)
        contacts=planner.check_for_self_collision(state.q)+planner.check_for_env_collision(state.q)
        if contacts:
            collisions.append(dict(time_s=float(t),phase=state.phase,pairs=[(c.link_name1,c.link_name2) for c in contacts]))
        limits += bool(np.any(state.q<model.lower-1e-8) or np.any(state.q>model.upper+1e-8))
        if state.phase in ("ignition","welding","crater"):
            gaps.append(state.gap_m);angles.append(state.arc_alignment_deg)
            if not state.emitting:rejected.append(float(t))
    q,t=trajectory.data["q"],trajectory.time
    velocity=np.diff(q,axis=0)/np.diff(t)[:,None]
    acceleration=np.diff(velocity,axis=0)/((np.diff(t)[:-1]+np.diff(t)[1:])*.5)[:,None]
    start=trajectory.sample(trajectory.weld_start);end=trajectory.sample(trajectory.weld_end)
    coverage=dict(start_progress=start.progress,end_progress=end.progress,
                  start_part_m=start.contact_part.tolist(),end_part_m=end.contact_part.tolist(),
                  closed=bool(trajectory.metadata["seam_definition"].get("closed")),
                  endpoint_error_m=float(np.linalg.norm(end.contact_part-_path_at(trajectory.metadata,1.)[0])),
                  positioner_start_rad=start.positioner_angle,positioner_end_rad=end.positioner_angle)
    report=dict(part=part_id,duration_s=trajectory.duration,checked_states=len(times),
                collisions=collisions,colliding_states=len(collisions),joint_limit_violations=int(limits),
                velocity_limit_violations=int(np.any(abs(velocity)>model.velocity+1e-8,axis=1).sum()),
                max_joint_speed_rad_s=np.max(abs(velocity),axis=0).tolist(),
                max_reference_joint_acceleration_rad_s2=np.max(abs(acceleration),axis=0).tolist(),
                maximum_tcp_interpolation_error_mm=max(errors)*1000,
                active_gap_mm=[min(gaps)*1000,max(gaps)*1000],
                arc_axis_alignment_max_deg=max(angles),rejected_arc_states=rejected,
                full_joint_coverage=coverage,continuous_collision_proof=False,
                collision_scope="original full URDF robot/torch CAD, complete new solid assembly at actual rotating pose, table, conservative positioner cylinder",
                limitations="reference kinematics; no actual dynamics, cable certification or qualified WPS")
    report.update(trajectory_sha256=hashlib.sha256(trajectory.path.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  geometry_sha256=hashlib.sha256((trajectory.folder/"geometry.npz").read_bytes()).hexdigest(),
                  metadata_sha256=hashlib.sha256((trajectory.folder/"part.json").read_bytes()).hexdigest())
    (trajectory.folder/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("V5_AUDIT",part_id,"samples",len(times),"collisions",len(collisions),"rejected",len(rejected),"error_mm",round(max(errors)*1000,5),flush=True)
    return report


def refresh_source_schedule(part_id):
    """Refresh process-only source ledgers without altering a planned q path."""
    folder=PARTS/part_id
    metadata=json.loads((folder/"part.json").read_text())
    metadata["schedule"].update(preflow_duration_s=.2,burnback_duration_s=.05)
    (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
    with np.load(folder/"trajectory.npz",allow_pickle=False) as f:
        data={key:f[key] for key in f.files}
    source=[program_state(metadata,float(t)) for t in data["source_time_s"]]
    data["source_progress"]=np.asarray([p["progress"] for p in source])
    data["source_power_fraction"]=np.asarray([p["power_fraction"] for p in source])
    data["source_wfs_fraction"]=np.asarray([p["wfs_fraction"] for p in source])
    np.savez_compressed(folder/"trajectory.npz",**data)
    np.savez_compressed(folder/"source_schedule.npz",time_s=data["source_time_s"],
                        progress=data["source_progress"],power_fraction=data["source_power_fraction"],
                        wfs_fraction=data["source_wfs_fraction"])


def refresh_process_cards():
    """Process/thermal metadata only: preserve exact q paths and source ledgers."""
    catalog=[]
    for row in json.loads((PARTS/"catalog.json").read_text()):
        folder=PARTS/row["id"];metadata=json.loads((folder/"part.json").read_text())
        factor=1. if metadata["family"]=="butt_full_v5" else 1.5
        metadata["process_card"].update(physical_plate_thickness_m=.003,
                                       thermal_effective_thickness_m=.003*factor,thermal_branch_factor=factor,
                                       thermal_geometry_model="unfolded 2D effective two-branch butt joint" if factor==1. else "unfolded 2D effective 3-branch junction; no 3D CFD")
        if (folder/"trajectory.npz").exists():
            state=WeldTrajectoryV5(row["id"]).sample(0.)
            metadata["dresspack_connector"]=dresspack_attachment(state)[2]
        (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
        catalog.append(metadata)
    (PARTS/"catalog.json").write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--refresh-source",action="store_true")
    parser.add_argument("--refresh-cards",action="store_true")
    parser.add_argument("--plan-cables",action="store_true",
                        help="Reject robot IK branches that trap the actual displayed9mm dresspack")
    parser.add_argument("--variants",type=int,default=4)
    parser.add_argument("--parts",nargs="*")
    parser.add_argument("--dt",type=float,default=.02)
    args=parser.parse_args()
    if args.generate:
        generate_parts(args.variants)
    if not (args.generate or args.plan or args.validate or args.refresh_source or args.refresh_cards):
        parser.print_help();return
    ids=args.parts or [row["id"] for row in json.loads((PARTS/"catalog.json").read_text())]
    if args.plan:
        for ident in ids:plan_one(ident,check_cable=args.plan_cables)
    if args.refresh_source:
        for ident in ids:refresh_source_schedule(ident)
    if args.refresh_cards:
        refresh_process_cards()
    if args.validate:
        results=[audit_one(ident,args.dt) for ident in ids]
        out=ROOT/"visuals/v5";out.mkdir(parents=True,exist_ok=True)
        report=dict(jobs=len(results),checked_states=sum(r["checked_states"] for r in results),
                    colliding_states=sum(r["colliding_states"] for r in results),
                    rejected_arc_states=sum(len(r["rejected_arc_states"]) for r in results),results=results)
        (out/"motion_audit_v5.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        if report["colliding_states"] or report["rejected_arc_states"] or any(r["joint_limit_violations"] or r["velocity_limit_violations"] for r in results):
            raise SystemExit(1)


if __name__=="__main__":main()
