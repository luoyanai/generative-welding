"""Five complete jobs: short-circuit, narrow weave, arc, overhead and full ring.

The earlier sixteen v5 jobs and source files remain unchanged. This module
dispatches old jobs to their original sampler, and applies actual CAD/program
transforms for the ceiling-mounted overhead robot. It never flips gravity.
"""
from __future__ import annotations
from project_paths import WELDING_CELL_ROOT
import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import showcase_motion_v5 as old
from showcase_motion import RobotModel,_unit,_rotation,_quat,_slerp_matrix

PARTS=old.PARTS
NEW_IDS=["butt_short_v5","tee_weave_v5","curved_short_v5","overhead_v5","pipe_small_v5"]
ALIASES={"butt_short_v5":"butt_full_v5","tee_weave_v5":"tee_full_v5",
         "curved_short_v5":"curved_rib_full_v5","overhead_v5":"tee_full_v5_01",
         "pipe_small_v5":"pipe_circle_v5",
         "tee_straight_match_v15":"tee_full_v5"}


def part_program_transform(metadata,angle=0.):
    """Independent upright workpiece placement inside a robot program frame.

    A suspended robot's program frame may be inverted while its workpiece
    remains normally supported on the table.  The explicit cell pose prevents
    the previous accidental inversion of every body at that station.
    """
    if "part_cell_transform" not in metadata:
        return old._part_transform(metadata,angle)
    cell=np.asarray(metadata.get("cell_transform",np.eye(4)),float)
    result=np.linalg.inv(cell)@np.asarray(metadata["part_cell_transform"],float)
    result[:3,:3]=result[:3,:3]@_rotation([0,0,1],angle)
    return result


def program_state(metadata,time):
    p=old.program_state(metadata,time)
    termination=metadata.get("termination_control")
    if termination:
        schedule=metadata["schedule"]
        start=schedule["weld_end_s"]-schedule["speed_ramp_s"]
        end_power=termination["deceleration_end_power_fraction"]
        end_wfs=termination["deceleration_end_wfs_fraction"]
        if p["phase"]=="welding" and p["clock"]>=start:
            blend=float(np.clip(old.ease((p["clock"]-start)/schedule["speed_ramp_s"]),0,1))
            p["power_fraction"]=float(1-(1-end_power)*blend)
            p["wfs_fraction"]=float(1-(1-end_wfs)*blend)
        elif p["phase"]=="crater":
            blend=float(np.clip(old.ease((p["clock"]-schedule["weld_end_s"])
                           /(schedule["arc_end_s"]-schedule["weld_end_s"])),0,1))
            p["power_fraction"]=float(end_power*(1-blend))
            p["wfs_fraction"]=float(end_wfs*(1-blend)*np.clip(
                (schedule["arc_end_s"]-p["clock"])/schedule.get("burnback_duration_s",.05),0,1))
    if metadata.get("process_control_v7"):
        from showcase_process_controls_v7 import fractions
        p["power_fraction"],p["wfs_fraction"]=fractions(metadata,time,p,metadata["process_control_v7"])
    if "part_cell_transform" in metadata:
        part=part_program_transform(metadata,p["positioner_angle"])
        change=part@np.linalg.inv(p["part_transform"])
        for key in ("contact","target"):
            p[key]=(change@np.r_[p[key],1.])[:3]
        for key in ("outward","tangent"):
            p[key]=change[:3,:3]@p[key]
        p["rotation"]=change[:3,:3]@p["rotation"]
        p["part_transform"]=part
    p["nominal_contact"]=p["contact"].copy()
    p["nominal_contact_part"]=p["contact_part"].copy()
    across=0.
    if metadata.get("weave"):
        wave=metadata["weave"]
        across=wave["half_amplitude_m"]*np.sin(2*np.pi*wave["cycles"]*p["progress"])
        # Smooth 0.2 mm fillet-pool crown connects the two actual joint faces.
        # This avoids a nonphysical infinite-acceleration V corner at each
        # centre crossing, while remaining within 0.1 mm of either parent face.
        crown=wave["pool_crown_rounding_m"]
        delta=np.array([-(np.sqrt(across*across+crown*crown)-across)*.5,
                        0.,(np.sqrt(across*across+crown*crown)+across)*.5])
        p["contact_part"]+=delta
        p["contact"]+=p["part_transform"][:3,:3]@delta
        p["target"]+=p["part_transform"][:3,:3]@delta
    p["across_m"]=float(across)
    return p


@dataclass
class MotionStateV6(old.MotionStateV5):
    across_m: float
    nominal_contact: np.ndarray
    nominal_contact_part: np.ndarray
    robot_base_transform: np.ndarray
    program_transform: np.ndarray
    gravity_world: np.ndarray
    gravity_base: np.ndarray


class CompleteTrajectory(old.WeldTrajectoryV5):
    def __init__(self,part_id,model=None):
        super().__init__(part_id,model=model)
        self.base_position_local=self.data["base_position"].copy()
        self.cell_transform=np.asarray(self.metadata.get("cell_transform",np.eye(4)),dtype=float)
        self.robot_base_transform=self.cell_transform.copy()
        self.robot_base_transform[:3,3]=(self.cell_transform@np.r_[self.base_position_local,1.])[:3]
        self.base_position=self.robot_base_transform[:3,3].copy()

    def sample(self,time,offset=(0.,0.,0.),joint_positions=None):
        p=program_state(self.metadata,time);clock=p["clock"]
        k=int(np.clip(np.searchsorted(self.time,clock,side="right")-1,0,len(self.time)-2))
        dt=self.time[k+1]-self.time[k];u=float(np.clip((clock-self.time[k])/dt,0,1))
        q=self.data["q"][k]*(1-u)+self.data["q"][k+1]*u
        if joint_positions is not None:q=np.asarray(joint_positions)
        world=self.cell_transform.copy();world[:3,3]+=offset
        local=self.model.frames(q,self.base_position_local)
        frames={name:world@frame for name,frame in local.items()}
        tcp=frames["welding_tcp"][:3,3];wire_axis=frames["welding_tcp"][:3,2]
        target=(world@np.r_[p["target"],1.])[:3]
        contact=(world@np.r_[p["contact"],1.])[:3]
        nominal=(world@np.r_[p["nominal_contact"],1.])[:3]
        rotation=world[:3,:3]@_slerp_matrix(self.quaternions[k],self.quaternions[k+1],u)
        error=float(np.linalg.norm(tcp-target))
        orientation=float(np.arccos(np.clip((np.trace(rotation.T@frames["welding_tcp"][:3,:3])-1)/2,-1,1)))
        gap=float(np.linalg.norm(tcp-contact))
        alignment=float(np.degrees(np.arccos(np.clip(np.dot(wire_axis,_unit(contact-tcp)),-1,1))))
        limits=bool(np.all(q>=self.model.lower-1e-8) and np.all(q<=self.model.upper+1e-8))
        emitting=(p["phase"] in ("ignition","welding","crater") and limits and error<.0005
                  and orientation<np.radians(2) and .0005<gap<.008 and alignment<8)
        qdot=(self.data["q"][k+1]-self.data["q"][k])/dt;velocity=np.zeros(3)
        for joint in self.model.joints:
            i=joint["index"]
            if i is not None:
                frame=local[joint["parent"]]@joint["origin"]
                velocity+=np.cross(frame[:3,:3]@joint["axis"],local["welding_tcp"][:3,3]-frame[:3,3])*qdot[i]
        part=world@p["part_transform"]
        robot_base=self.robot_base_transform.copy();robot_base[:3,3]+=offset
        gravity=np.array([0.,0.,-9.81])
        return MotionStateV6(q,frames,tcp,tcp.copy(),frames["torch_wire"][:3,3],wire_axis,
             contact,world[:3,:3]@p["outward"],world[:3,:3]@p["tangent"],p["phase"],p["progress"],
             bool(emitting),gap,error,orientation,float(np.linalg.norm(velocity)) if 0<=time<self.duration else 0.,
             alignment,clock,p["surface_speed"],part,p["contact_part"],p["outward_part"],p["tangent_part"],
             p["positioner_angle"],-p["surface_speed"]/self.metadata["seam_definition"].get("radius_m",1.) if self.positioner else 0.,
             p["power_fraction"],p["wfs_fraction"],self.schedule["ignition_start_s"]-.2<=time<self.schedule["retreat_start_s"],
             self.part_id,p["across_m"],nominal,p["nominal_contact_part"],robot_base,world,gravity,robot_base[:3,:3].T@gravity)


class WeldTrajectoryV5:
    """Compatible constructor dispatching the original sixteen or new five."""
    def __new__(cls,part_id,model=None):
        return CompleteTrajectory(part_id,model=model) if part_id in ALIASES else old.WeldTrajectoryV5(part_id,model=model)


def _local_cable_state(state):
    if state.part_id not in ALIASES:return state,np.eye(4)
    world=state.program_transform
    inverse=np.linalg.inv(world)
    frames={name:inverse@frame for name,frame in state.frames.items()}
    return SimpleNamespace(frames=frames,part_id=ALIASES[state.part_id]),world


def dresspack_points(state,samples_per_span=7):
    local,world=_local_cable_state(state)
    points=old.dresspack_points(local,samples_per_span)
    return (world@np.c_[points,np.ones(len(points))].T).T[:,:3]


def dresspack_attachment(state):
    local,world=_local_cable_state(state)
    port,normal,spec=old.dresspack_attachment(local)
    return (world@np.r_[port,1.])[:3],world[:3,:3]@normal,spec


def _box(size,center):
    import trimesh
    mesh=trimesh.creation.box(size);mesh.apply_translation(center);return mesh


def collision_planner(metadata,base):
    """Build CAD BVHs from typed NPZ arrays, avoiding Assimp binary-PLY bugs."""
    import mplib
    from mplib.collision_detection import fcl
    data=np.load(PARTS/metadata["id"]/"geometry.npz")
    vertices=[];faces=[];count=0
    for i in range(metadata["components"]):
        v=data[f"v{i}"].astype(np.float64);f=data[f"f{i}"].astype(np.int32)
        vertices.extend(v);faces.extend(f+count);count+=len(v)
    mesh=fcl.BVHModel();mesh.begin_model(len(faces),len(vertices));mesh.add_sub_model(vertices,faces);mesh.end_model()
    pose=part_program_transform(metadata);pose[:3,3]-=base
    workpiece=fcl.FCLObject("v6 workpiece",mplib.Pose(pose),[fcl.CollisionObject(mesh)],[mplib.Pose()])
    table=np.linalg.inv(np.asarray(metadata.get("cell_transform",np.eye(4)),float))
    table[:3,3]+=(table[:3,:3]@np.array([0,0,-.045]))-base
    objects=[workpiece,fcl.FCLObject("v6 actual world table",mplib.Pose(table),[fcl.CollisionObject(fcl.Box(1.8,1.6,.09))],[mplib.Pose()])]
    for proxy in metadata.get("planning_support_boxes",[]):
        pose=np.linalg.inv(np.asarray(metadata.get("cell_transform",np.eye(4)),float))
        pose[:3,3]+=pose[:3,:3]@np.asarray(proxy["center"])-base
        objects.append(fcl.FCLObject(proxy["name"],mplib.Pose(pose),[fcl.CollisionObject(fcl.Box(*proxy["size"]))],[mplib.Pose()]))
    if metadata.get("positioner"):
        p=np.eye(4);p[:3,3]=np.array([0,0,.06])-base
        objects.append(fcl.FCLObject("v6 positioner support",mplib.Pose(p),[fcl.CollisionObject(fcl.Cylinder(.105,.12))],[mplib.Pose()]))
    planner=mplib.Planner(urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),move_group="welding_tcp",objects=objects)
    return planner,mesh


def set_part_pose(planner,mesh,metadata,base,angle):
    import mplib
    from mplib.collision_detection import fcl
    pose=part_program_transform(metadata,angle);pose[:3,3]-=base
    planner.planning_world.remove_object("v6 workpiece")
    planner.planning_world.add_object(fcl.FCLObject("v6 workpiece",mplib.Pose(pose),[fcl.CollisionObject(mesh)],[mplib.Pose()]))


def generate_new_jobs():
    import trimesh
    generated=[]
    for ident in NEW_IDS:
        if ident=="overhead_v5":
            from replan_overhead_upright_v7 import generate as generate_upright_high_joint
            generated.append(generate_upright_high_joint())
            continue
        template=ALIASES[ident]
        metadata=deepcopy(json.loads((PARTS/template/"part.json").read_text()))
        for key in ("planning","dresspack_connector"):metadata.pop(key,None)
        metadata.update(id=ident,variant=0,source="v6 complete short jobs; originals preserved",cell_transform=np.eye(4).tolist(),weave=None)
        t=.003;pieces=[]
        process=metadata["process_card"]
        if ident=="butt_short_v5":
            length=.04
            width=.20;gap=.0003
            pieces=[("left square plate",_box([width/2-gap/2,length,t],[-width/4-gap/4,0,t/2])),
                    ("right square plate",_box([width/2-gap/2,length,t],[width/4+gap/4,0,t/2]))]
            metadata["seam_definition"]=dict(kind="line",start=[0,-length/2,t],end=[0,length/2,t],outward=[0,0,1])
            metadata.update(job_mode="short_straight",label_zh="短焊缝完整对接（短路MAG）")
            metadata.update(root_gap_m=gap,fit_up_scope="selected 0.3 mm close fit-up for these 3 mm training plates; not a universal WPS or qualified production tolerance")
            from showcase_process_controls_v7 import selected_butt_card
            process=selected_butt_card(process);metadata["process_card"]=process
            metadata["label_zh"]="平缓余高完整对接（低送丝脉冲MAG）"
        elif ident=="tee_weave_v5":
            length=.04
            pieces=[("base plate",_box([.20,.10,t],[0,0,t/2])),
                    ("short upright web",_box([t,length,.055],[-.045+t/2,0,t+.055/2]))]
            metadata["seam_definition"]=dict(kind="line",start=[-.045,-length/2,t],end=[-.045,length/2,t],outward=[-2**-.5,0,2**-.5])
            metadata.update(job_mode="weave",label_zh="窄摆焊（脉冲MAG完整角焊）",weave=dict(half_amplitude_m=.001,
                             cycles=6,frequency_Hz_at_cruise=1.25,pool_crown_rounding_m=.0002,
                             convention="amplitude is half wave height, across_m is signed unfolded transverse heat position; nominal travel speed excludes weaving",
                             source_url="https://knowledge.motoman.com/hc/en-us/articles/23416458858898-Weld-Builder-Creating-a-Weaving-Weld"))
            process.update(weave_half_amplitude_m=.001,weave_frequency_Hz=1.25,weave_cycles=6,
                           weave_scope="narrow weave, smooth fillet-pool crown bridges parent faces; no serpentine heat-domain reparameterization")
        elif ident=="curved_short_v5":
            radius=.06;length=.04;sweep=length/radius;start=np.pi-sweep/2
            pieces=[("base plate",_box([.20,.15,t],[0,0,t/2])),
                    ("complete rolled short arc rib",old._sector_mesh(radius-t,radius,.055,t,start,start+sweep))]
            metadata["seam_definition"]=dict(kind="arc",radius_m=radius,z_m=t,start_angle_rad=float(start),sweep_angle_rad=float(sweep),closed=False)
            metadata.update(job_mode="open_arc",label_zh="完整圆弧角焊（真实曲面接头）")
        else:
            radius=.020;length=2*np.pi*radius
            for name,inner,outer,height,z in [("flange",radius-t,radius+.045,t,t/2),("small tube",radius-t,radius,.060,t+.030)]:
                mesh=trimesh.creation.annulus(inner,outer,height,sections=192);mesh.apply_translation([0,0,z]);pieces.append((name,mesh))
            metadata["seam_definition"]=dict(kind="circle",radius_m=radius,z_m=t,start_angle_rad=float(np.pi),sweep_angle_rad=float(2*np.pi),closed=True)
            metadata["positioner"].update(angle_start_rad=0.,angle_end_rad=float(-2*np.pi))
            metadata.update(job_mode="full_circle",label_zh="完整360度小管环焊（实体单轴变位机）")
        if ident in ("curved_short_v5","pipe_small_v5"):
            process.update(wfs_m_min=6.4,current_A_approx=175,reference_current_A=175,
                           reference_wfs_m_min=6.4,voltage_V=22,source_printed_page=67,source_pdf_page_index=66,
                           source_reference_plate_thickness_m=.004,
                           source_row_context="carbon/low-alloy steel, CO2 short-circuit horizontal fillets/flat butt joints; 4 mm plate, 0.9 mm wire, 6.4 m/min, 175 A, 22 V",
                           process_selection_note="higher prescribed input for this 3 mm branched simulation geometry, using the manufacturer's 4 mm reference row; uncalibrated, no experimental validation or qualified WPS claim")
        metadata["seam_length_m"]=float(length)
        metadata["components"]=len(pieces);metadata["component_names"]=[name for name,_ in pieces]
        metadata["closed_components"]=all(mesh.is_watertight and mesh.volume>0 for _,mesh in pieces)
        metadata["seam_scope"]="full physical selected joint boundary-to-boundary; closed ring exact360degrees; no missing endpoint segments"
        duration=length/process["simulation_travel_speed_m_s"]+.3
        metadata["schedule"].update(ignition_start_s=2.2,weld_start_s=2.35,weld_end_s=2.35+duration,
                                    arc_end_s=2.65+duration,retreat_start_s=3.15+duration,duration_s=5.15+duration)
        process.update(ignition_start_s=2.2,weld_start_s=2.35,weld_end_s=2.35+duration,arc_end_s=2.65+duration,weld_duration_s=duration)
        from showcase_process_controls_v7 import proposal
        metadata["process_control_v7"]=proposal(ident)
        from showcase_process_controls_v7 import apply_selected_fillet_process
        metadata=apply_selected_fillet_process(metadata)
        folder=PARTS/ident;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"geometry.npz",**{key:value for i,(_,mesh) in enumerate(pieces) for key,value in
                             [(f"v{i}",mesh.vertices.astype(np.float32)),(f"f{i}",mesh.faces.astype(np.int32))]})
        combined=trimesh.util.concatenate([mesh for _,mesh in pieces]);combined.export(folder/"assembly.ply",encoding="ascii");combined.export(folder/"assembly.stl")
        samples=np.linspace(0,1,max(81,int(np.ceil(length/.0004))+1))
        nominal=[old._path_at(metadata,float(u)) for u in samples]
        np.savez_compressed(folder/"seam.npz",points=np.asarray([p[0] for p in nominal]),outward=np.asarray([p[1] for p in nominal]),s=samples*length)
        (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
        generated.append(metadata)
    (PARTS/"catalog_v6.json").write_text(json.dumps(generated,indent=2,ensure_ascii=False)+"\n")
    return generated


def plan_one(ident,environment_builder=None,preserve_source_schedule=False):
    if str(WELDING_CELL_ROOT) not in sys.path:sys.path.insert(0,str(WELDING_CELL_ROOT))
    from iimt_kinematics import IIMT5
    from showcase_v5_audit import capsule_object
    folder=PARTS/ident;metadata=json.loads((folder/"part.json").read_text());family=metadata["family"]
    base=np.array([-.62 if family=="curved_rib_full_v5" else -.5,0,.018]);kin=IIMT5();model=RobotModel()
    tool=np.asarray(json.loads((WELDING_CELL_ROOT / 'robot/tool_report.json').read_text())["flange_to_tcp"])
    planner,mesh=collision_planner(metadata,base)
    if environment_builder is None and ident=="overhead_v5" and "part_cell_transform" in metadata:
        from replan_overhead_upright_v7 import factory_environment
        environment_builder=factory_environment
    environment=environment_builder(planner,metadata,base) if environment_builder is not None else {}
    allowed_mounts=set(environment.get("allowed_mount_names",[]))
    cable_obstacles=environment.get("cable_obstacles",[])
    schedule=metadata["schedule"]
    bounds=[0.,schedule["ignition_start_s"],schedule["weld_start_s"],schedule["weld_end_s"],schedule["arc_end_s"],schedule["retreat_start_s"],schedule["duration_s"]]
    times=np.unique(np.concatenate([np.linspace(a,b,max(3,int(np.ceil((b-a)/.025))+1)) for a,b in zip(bounds[:-1],bounds[1:])]+[np.asarray(bounds)]))
    program=[program_state(metadata,float(t)) for t in times]
    source_q=np.load(PARTS/ALIASES[ident]/"trajectory.npz")["q"]
    rng=np.random.default_rng(660+sum(ident.encode()));seeds=[source_q[0],source_q[len(source_q)//2]]
    seeds += [rng.uniform(np.maximum(model.lower,-2.5),np.minimum(model.upper,2.5)) for _ in range(36 if environment else 12)]
    rolls=[0.,-np.pi/2,np.pi/2,np.pi,-np.pi/4,np.pi/4,-3*np.pi/4,3*np.pi/4]
    failures={};found=None
    for roll in rolls:
        rotations=np.asarray([p["rotation"]@_rotation([0,0,1],roll) for p in program])
        for seed in seeds:
            q=seed.copy();qs=[];ok=True
            for i,(p,rotation) in enumerate(zip(program,rotations)):
                target=np.eye(4);target[:3,:3]=rotation;target[:3,3]=p["target"]-base
                if i and np.allclose(target,previous_target,atol=1e-11):qn=q.copy();ep=er=0.
                else:qn,ep,er=kin.ik(target,q,tool)
                if ep>2e-5 or er>2e-4 or (qs and np.max(abs(qn-q))>.2):ok=False;break
                if metadata.get("positioner"):set_part_pose(planner,mesh,metadata,base,p["positioner_angle"])
                contacts=planner.check_for_self_collision(qn)+[
                    c for c in planner.check_for_env_collision(qn)
                    if not ("base_link" in (c.link_name1,c.link_name2) and
                            any(n in (c.link_name1,c.link_name2) for n in allowed_mounts))]
                if contacts:
                    key=str([(c.link_name1,c.link_name2) for c in contacts]);failures[key]=failures.get(key,0)+1;ok=False;break
                cable_state=SimpleNamespace(frames=model.frames(qn,base),part_id=ALIASES[ident])
                points=old.dresspack_points(cable_state)
                cable=capsule_object("planned v6 dresspack",points,.009,origin=base,trim_end=.025)
                planner.robot.set_qpos(qn,True)
                if planner.robot.get_fcl_model().check_collision_with(cable):
                    failures["dresspack/robot"]=failures.get("dresspack/robot",0)+1;ok=False;break
                if cable_obstacles:
                    from mplib.collision_detection import fcl
                    if any(fcl.collide(cable,obj).is_collision() for obj in cable_obstacles):
                        failures["dresspack/factory"]=failures.get("dresspack/factory",0)+1;ok=False;break
                a,b=np.diff(points,axis=0)[:-1],np.diff(points,axis=0)[1:]
                radius=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1)/np.maximum(2*np.linalg.norm(np.cross(a,b),axis=1),1e-12)
                if radius.min()<.060:
                    failures["dresspack tight bend"]=failures.get("dresspack tight bend",0)+1;ok=False;break
                qs.append(qn);q=qn;previous_target=target.copy()
            if ok:
                qs=np.asarray(qs);velocity=np.diff(qs,axis=0)/np.diff(times)[:,None]
                if np.any(abs(velocity)>model.velocity*.8):continue
                found=qs,rotations,roll;break
        if found is not None:break
    if found is None:
        (folder/"planning_failure.json").write_text(json.dumps(failures,indent=2));raise RuntimeError(f"No complete v6 branch {ident}: {failures}")
    q,rotations,roll=found;seam=np.load(folder/"seam.npz")
    if preserve_source_schedule:
        # Posture search may overlap process-only heat validation. Refresh
        # source/card metadata before checking the frozen source ledger.
        metadata=json.loads((folder/"part.json").read_text())
    source_time=np.unique(np.r_[np.arange(0,schedule["duration_s"],.01),bounds]);source=[program_state(metadata,float(t)) for t in source_time]
    source_arrays=dict(time_s=source_time,progress=np.asarray([p["progress"] for p in source]),power_fraction=np.asarray([p["power_fraction"] for p in source]),
                       wfs_fraction=np.asarray([p["wfs_fraction"] for p in source]),across_m=np.asarray([p["across_m"] for p in source]))
    if preserve_source_schedule:
        with np.load(folder/"source_schedule.npz") as existing:
            if set(existing.files)!=set(source_arrays) or any(not np.array_equal(existing[k],v) for k,v in source_arrays.items()):
                raise RuntimeError("A q-only replan would change the frozen thermal source schedule")
    else:
        np.savez_compressed(folder/"source_schedule.npz",**source_arrays)
    np.savez_compressed(folder/"trajectory.npz",q=q,time=times,tcp=np.asarray([p["target"] for p in program]),rotation=rotations,base_position=base,
                        metal=seam["points"],outward=seam["outward"],metal_s=seam["s"],weld_start=schedule["weld_start_s"],weld_end=schedule["weld_end_s"],
                        positioner_angle=np.asarray([p["positioner_angle"] for p in program]),progress=np.asarray([p["progress"] for p in program]),
                        source_time_s=source_time,source_progress=source_arrays["progress"],source_power_fraction=source_arrays["power_fraction"],
                        source_wfs_fraction=source_arrays["wfs_fraction"],source_across_m=source_arrays["across_m"])
    transform=np.asarray(metadata["cell_transform"]);robot_base=transform.copy();robot_base[:3,3]=(transform@np.r_[base,1])[:3]
    metadata["robot_base_transform_cell"]=robot_base.tolist()
    if preserve_source_schedule:
        # Physics may be validating a process operating point concurrently;
        # a posture-only replan must not overwrite its current process card.
        metadata.update(json.loads((folder/"part.json").read_text()))
    metadata["planning"]=dict(status="complete IK and full CAD / cable-knot checks passed",torch_roll_rad=roll,base_position_local_m=base.tolist(),
                               robot_base_transform_cell=robot_base.tolist(),knots=len(q),continuous_collision_proof=False,
                               program_transform_applies_to="every robot/torch CAD link, part, weld contact and dresspack; not just camera or marker")
    (folder/"part.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
    print("V6_PLANNED",ident,"seconds",round(schedule["duration_s"],5),"knots",len(q),"roll",roll,flush=True)
    return metadata


def audit_one(ident,dt=.02):
    tr=CompleteTrajectory(ident);planner,mesh=collision_planner(tr.metadata,tr.base_position_local)
    times=np.unique(np.r_[np.arange(0,tr.duration,dt),tr.time,(tr.time[:-1]+tr.time[1:])*.5,tr.duration])
    collisions=[];rejected=[];errors=[];gaps=[];speeds=[];across=[]
    for t in times:
        st=tr.sample(float(t));errors.append(st.position_error_m);across.append(st.across_m)
        if tr.positioner:set_part_pose(planner,mesh,tr.metadata,tr.base_position_local,st.positioner_angle)
        contacts=planner.check_for_self_collision(st.q)+planner.check_for_env_collision(st.q)
        if contacts:collisions.append(dict(time_s=float(t),pairs=[(c.link_name1,c.link_name2) for c in contacts]))
        if st.phase in ("ignition","welding","crater"):
            gaps.append(st.gap_m);speeds.append(st.travel_speed_m_s)
            if not st.emitting:rejected.append(float(t))
    q,t=tr.data["q"],tr.time;velocity=np.diff(q,axis=0)/np.diff(t)[:,None]
    acceleration=np.diff(velocity,axis=0)/((np.diff(t)[:-1]+np.diff(t)[1:])*.5)[:,None]
    a,b=tr.sample(tr.weld_start),tr.sample(tr.weld_end)
    report=dict(part=ident,checked_states=len(times),duration_s=tr.duration,colliding_states=len(collisions),collisions=collisions,rejected_arc_states=rejected,
                joint_limit_violations=int(np.any((q<tr.model.lower-1e-8)|(q>tr.model.upper+1e-8),axis=1).sum()),
                velocity_limit_violations=int(np.any(abs(velocity)>tr.model.velocity+1e-8,axis=1).sum()),
                max_joint_speed_rad_s=np.max(abs(velocity),axis=0).tolist(),max_reference_joint_acceleration_rad_s2=np.max(abs(acceleration),axis=0).tolist(),
                max_tcp_interpolation_error_mm=max(errors)*1000,active_gap_mm=[min(gaps)*1000,max(gaps)*1000],
                actual_tip_speed_mm_s=[min(speeds)*1000,max(speeds)*1000],nominal_cruise_speed_mm_s=tr.process["simulation_travel_speed_m_s"]*1000,
                across_m=[min(across),max(across)],full_coverage=dict(start_progress=a.progress,end_progress=b.progress,start_part=a.contact_part.tolist(),end_part=b.contact_part.tolist(),
                nominal_start_part=a.nominal_contact_part.tolist(),nominal_end_part=b.nominal_contact_part.tolist(),positioner_end_rad=b.positioner_angle),
                robot_base_transform_cell=tr.robot_base_transform.tolist(),gravity_world=[0,0,-9.81],gravity_base=tr.sample(0).gravity_base.tolist(),
                scope="local full CAD collision checks remain exact under the declared rigid transform applied to every CAD body and fixture; gantry/clamps/cables checked in separate actual scene audit",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dependency_v5_source_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),
                trajectory_sha256=hashlib.sha256(tr.path.read_bytes()).hexdigest(),geometry_sha256=hashlib.sha256((tr.folder/"geometry.npz").read_bytes()).hexdigest(),
                continuous_collision_proof=False)
    (tr.folder/"audit_v6.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("V6_AUDIT",ident,len(times),"collisions",len(collisions),"arc_rejected",len(rejected),"error_mm",round(max(errors)*1000,5),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--generate",action="store_true");p.add_argument("--plan",action="store_true");p.add_argument("--validate",action="store_true");p.add_argument("--parts",nargs="*")
    args=p.parse_args();ids=args.parts or NEW_IDS
    if args.generate:generate_new_jobs()
    if args.plan:
        for ident in ids:plan_one(ident)
    if args.validate:
        results=[audit_one(ident) for ident in ids];out=ROOT/"visuals/v5";out.mkdir(parents=True,exist_ok=True)
        report=dict(jobs=len(results),checked_states=sum(r["checked_states"] for r in results),colliding_states=sum(r["colliding_states"] for r in results),
                    rejected_arc_states=sum(len(r["rejected_arc_states"]) for r in results),results=results)
        (out/"new_jobs_motion_audit_v6.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        if report["colliding_states"] or report["rejected_arc_states"]:raise SystemExit(1)


if __name__=="__main__":main()
