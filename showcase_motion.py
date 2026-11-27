"""Portable, numpy-only replay of the existing collision-checked weld programs.

This is a reference-trajectory renderer, not a PhysX rollout or training run.
The geometry-defined welding TCP in ``welding7/robot/tool_report.json`` is the
tip of the 15 mm visible wire.  It differs from the older nominal TCP in the
single-pass reproduction: silently interchanging those tools causes a 4 mm
mounting error as well as an orientation error.

Run ``venv/bin/python generative_welding/showcase_motion.py --validate`` to
audit every catalog program without starting Isaac or Blender.  Optional
``--collision-check`` also checks all saved knots and their midpoints with
the original full CAD collision meshes, assembly and table proxy.
"""
from __future__ import annotations

from project_paths import WELDING_CELL_ROOT
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parent
ROBOT_URDF = WELDING_CELL_ROOT / 'robot/iimt5_torch_resolved.urdf'


def _unit(value):
    value = np.asarray(value, dtype=float)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def _rotation(axis, angle):
    x, y, z = _unit(axis)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def _origin(element):
    result = np.eye(4)
    if element is None:
        return result
    result[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
    roll, pitch, yaw = np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
    # URDF fixed-axis RPY, Rz(yaw) Ry(pitch) Rx(roll).
    result[:3, :3] = (_rotation([0, 0, 1], yaw)
                      @ _rotation([0, 1, 0], pitch)
                      @ _rotation([1, 0, 0], roll))
    return result


def _quat(matrix):
    """Return a normalized wxyz quaternion without scipy."""
    m = np.asarray(matrix)
    trace = np.trace(m)
    if trace > 0:
        scale = np.sqrt(trace + 1) * 2
        result = [scale / 4, (m[2, 1] - m[1, 2]) / scale,
                  (m[0, 2] - m[2, 0]) / scale,
                  (m[1, 0] - m[0, 1]) / scale]
    else:
        k = int(np.argmax(np.diag(m)))
        j, l = (k + 1) % 3, (k + 2) % 3
        scale = np.sqrt(max(1 + m[k, k] - m[j, j] - m[l, l], 0)) * 2
        result = np.zeros(4)
        result[0] = (m[l, j] - m[j, l]) / scale
        result[k + 1] = scale / 4
        result[j + 1] = (m[j, k] + m[k, j]) / scale
        result[l + 1] = (m[l, k] + m[k, l]) / scale
    return _unit(result)


def _slerp_matrix(a, b, amount):
    dot = float(np.dot(a, b))
    if dot < 0:
        b = -b
        dot = -dot
    if dot > .9995:
        q = _unit(a * (1 - amount) + b * amount)
    else:
        theta = np.arccos(np.clip(dot, -1, 1))
        q = (np.sin((1 - amount) * theta) * a
             + np.sin(amount * theta) * b) / np.sin(theta)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class RobotModel:
    """All movable and fixed URDF joints, including the calibrated CAD tool."""

    def __init__(self, urdf=ROBOT_URDF):
        self.urdf = Path(urdf)
        xml = ET.parse(self.urdf).getroot()
        self.joints = []
        self.names, self.lower, self.upper, self.velocity = [], [], [], []
        for joint in xml.findall("joint"):
            movable = joint.get("type") in ("revolute", "continuous")
            item = dict(name=joint.get("name"), type=joint.get("type"),
                        parent=joint.find("parent").get("link"),
                        child=joint.find("child").get("link"),
                        origin=_origin(joint.find("origin")), index=None)
            if movable:
                item["index"] = len(self.names)
                axis = joint.find("axis")
                item["axis"] = _unit(np.fromstring(
                    axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" "))
                limit = joint.find("limit")
                self.names.append(item["name"])
                self.lower.append(float(limit.get("lower", "-inf")))
                self.upper.append(float(limit.get("upper", "inf")))
                self.velocity.append(float(limit.get("velocity", "inf")))
            self.joints.append(item)
        self.lower = np.asarray(self.lower)
        self.upper = np.asarray(self.upper)
        self.velocity = np.asarray(self.velocity)
        links = {link.get("name") for link in xml.findall("link")}
        children = {joint["child"] for joint in self.joints}
        roots = links - children
        if len(roots) != 1:
            raise ValueError(f"URDF needs one root link, found {roots}")
        self.root_link = roots.pop()
        # URDF order is not topological (torch mounts occur after body joints).
        pending, ordered, known = list(self.joints), [], {self.root_link}
        while pending:
            ready = [joint for joint in pending if joint["parent"] in known]
            if not ready:
                raise ValueError("Disconnected or cyclic URDF joint graph")
            for joint in ready:
                ordered.append(joint)
                known.add(joint["child"])
                pending.remove(joint)
        self.joints = ordered
        self.visuals = []
        for link in xml.findall("link"):
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    continue
                path = Path(mesh.get("filename"))
                if not path.is_absolute():
                    path = self.urdf.parent / path
                self.visuals.append(dict(link=link.get("name"), path=path,
                                         origin=_origin(visual.find("origin")),
                                         scale=np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")))

    def frames(self, q, base=(0., 0., 0.)):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.names),) or not np.all(np.isfinite(q)):
            raise ValueError(f"Expected {len(self.names)} finite joint positions")
        start = np.eye(4)
        start[:3, 3] = base
        frames = {self.root_link: start}
        for joint in self.joints:
            transform = joint["origin"]
            if joint["index"] is not None:
                rotation = np.eye(4)
                rotation[:3, :3] = _rotation(joint["axis"], q[joint["index"]])
                transform = transform @ rotation
            frames[joint["child"]] = frames[joint["parent"]] @ transform
        return frames


@dataclass
class MotionState:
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

    def __getitem__(self, key):
        return getattr(self, key)


class WeldTrajectory:
    """One existing reference, with no looping, speedup or joint overshoot.

    ``sample(t, offset)`` accepts seconds in the saved process clock.  Offset
    moves the complete cell.  The saved base_position additionally moves only
    the robot.  Optional measured ``joint_positions`` can gate effects against
    an actual simulator state instead of the reference.
    """

    def __init__(self, part_id, model=None, root=ROOT):
        self.root = Path(root)
        self.part_id = part_id
        self.folder = self.root / "parts" / part_id
        self.model = model or RobotModel()
        version2 = self.folder / "trajectory_v2.npz"
        self.path = version2 if version2.exists() else self.folder / "trajectory.npz"
        with np.load(self.path, allow_pickle=False) as data:
            self.data = {key: data[key] for key in data.files}
        self.metadata = json.loads((self.folder / "part.json").read_text())
        self.process = self.metadata["process_card"]
        self.time = self.data["time"]
        self.duration = float(self.time[-1])
        self.weld_start, self.weld_end = (float(self.data[key])
                                          for key in ["weld_start", "weld_end"])
        self.base_position = self.data["base_position"]
        self.metal, self.outward = self.data["metal"], self.data["outward"]
        self.arc_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.metal, axis=0), axis=1))]
        self.length = float(self.arc_length[-1])
        self.quaternions = np.asarray([_quat(matrix) for matrix in self.data["rotation"]])
        if (not np.all(np.diff(self.time) > 0)
                or not 0 <= self.weld_start < self.weld_end <= self.duration
                or self.data["q"].shape != (len(self.time), len(self.model.names))):
            raise ValueError(f"Invalid program structure: {part_id}")

    def sample(self, t, offset=(0., 0., 0.), joint_positions=None):
        clock = float(np.clip(t, self.time[0], self.duration))
        k = int(np.clip(np.searchsorted(self.time, clock, side="right") - 1,
                        0, len(self.time) - 2))
        interval = self.time[k+1] - self.time[k]
        amount = float(np.clip((clock - self.time[k]) / interval, 0, 1))
        qref = self.data["q"][k] * (1-amount) + self.data["q"][k+1] * amount
        q = qref if joint_positions is None else np.asarray(joint_positions, dtype=float)
        offset = np.asarray(offset, dtype=float)
        frames = self.model.frames(q, self.base_position + offset)
        tcp_frame = frames["welding_tcp"]
        tcp = tcp_frame[:3, 3]
        wire_axis = tcp_frame[:3, 2]
        nozzle = frames["torch_wire"][:3, 3]
        target = (self.data["tcp"][k] * (1-amount)
                  + self.data["tcp"][k+1] * amount + offset)
        desired_rotation = _slerp_matrix(self.quaternions[k], self.quaternions[k+1], amount)
        position_error = float(np.linalg.norm(tcp-target))
        orientation_error = float(np.arccos(np.clip(
            (np.trace(desired_rotation.T @ tcp_frame[:3, :3]) - 1) / 2, -1, 1)))
        progress = float(np.clip((clock-self.weld_start) / (self.weld_end-self.weld_start), 0, 1))
        distance = progress * self.length
        j = int(np.clip(np.searchsorted(self.arc_length, distance, side="right") - 1,
                        0, len(self.metal) - 2))
        u = float(np.clip((distance - self.arc_length[j])
                          / max(self.arc_length[j+1] - self.arc_length[j], 1e-12), 0, 1))
        contact = self.metal[j] * (1-u) + self.metal[j+1] * u + offset
        outward = _unit(self.outward[j] * (1-u) + self.outward[j+1] * u)
        tangent = _unit(self.metal[j+1] - self.metal[j])
        gap = float(np.linalg.norm(tcp-contact))
        alignment = float(np.degrees(np.arccos(np.clip(np.dot(wire_axis, _unit(contact-tcp)), -1, 1))))
        if t < 0:
            phase = "waiting"
        elif t < self.weld_start:
            phase = "approach"
        elif t < self.weld_end:
            phase = "welding"
        elif t < self.duration:
            phase = "retreat"
        else:
            phase = "finished"
        limits_ok = bool(np.all(q >= self.model.lower-1e-8)
                         and np.all(q <= self.model.upper+1e-8))
        emitting = (phase == "welding" and limits_ok and position_error <= .003
                    and orientation_error <= np.radians(4)
                    and .0005 <= gap <= .012 and alignment <= 20)
        qdot = (self.data["q"][k+1] - self.data["q"][k]) / interval
        # Spatial Jacobian computes actual wire-tip speed, rather than inferring
        # it from a camera or inventing constant-speed effects at the seam.
        velocity = np.zeros(3)
        for joint in self.model.joints:
            index = joint["index"]
            if index is None:
                continue
            joint_frame = frames[joint["parent"]] @ joint["origin"]
            axis = joint_frame[:3, :3] @ joint["axis"]
            velocity += np.cross(axis, tcp-joint_frame[:3, 3]) * qdot[index]
        speed = float(np.linalg.norm(velocity)) if 0 <= t < self.duration else 0.
        surface_speed = self.length / (self.weld_end-self.weld_start) if phase == "welding" else 0.
        return MotionState(q, frames, tcp, tcp.copy(), nozzle, wire_axis, contact,
                           outward, tangent, phase, progress, bool(emitting), gap,
                           position_error, orientation_error, speed, alignment, clock,
                           surface_speed)


def audit_trajectory(trajectory, samples=160, collision_check=False):
    """Check knots, interpolation midpoints and uniform time samples."""
    d, model = trajectory.data, trajectory.model
    times = np.unique(np.r_[trajectory.time,
                            (trajectory.time[1:]+trajectory.time[:-1])/2,
                            np.linspace(0, trajectory.duration, samples),
                            trajectory.weld_start, np.nextafter(trajectory.weld_end, 0)])
    states = [trajectory.sample(t) for t in times]
    welding = [state for state in states if state.phase == "welding"]
    q = np.asarray([state.q for state in states])
    qdot = np.diff(d["q"], axis=0) / np.diff(d["time"])[:, None]
    speed = [state.travel_speed_m_s for state in welding]
    plan = trajectory.folder / "planning_v2.json"
    if not plan.exists():
        plan = trajectory.folder / "part.json"
    planning = json.loads(plan.read_text()).get("planning", {})
    result = dict(
        part=trajectory.part_id, trajectory=str(trajectory.path.relative_to(trajectory.root)),
        duration_s=trajectory.duration, weld_duration_s=trajectory.weld_end-trajectory.weld_start,
        sampled_states=len(states),
        joint_limit_violations=int(np.any((q < model.lower-1e-8) | (q > model.upper+1e-8), axis=1).sum()),
        velocity_limit_violations=int(np.any(abs(qdot) > model.velocity+1e-8, axis=1).sum()),
        max_joint_speed_rad_s=np.max(abs(qdot), axis=0).tolist(),
        max_position_error_mm=max(state.position_error_m for state in states)*1000,
        max_orientation_error_deg=np.degrees(max(state.orientation_error_rad for state in states)),
        weld_gap_mm=[min(state.gap_m for state in welding)*1000,
                     max(state.gap_m for state in welding)*1000],
        arc_axis_alignment_max_deg=max(state.arc_alignment_deg for state in welding),
        arc_gating_rejected_weld_states=sum(not state.emitting for state in welding),
        wire_tip_speed_mm_s=[min(speed)*1000, max(speed)*1000],
        surface_travel_speed_mm_s=trajectory.length/(trajectory.weld_end-trajectory.weld_start)*1000,
        process_card_speed_mm_s=trajectory.process["simulation_travel_speed_m_s"]*1000,
        reference_work_angle_deg=trajectory.process.get("work_angle_reference_deg"),
        reference_travel_angle_deg=trajectory.process.get("travel_angle_reference_deg"),
        implemented_orientation=trajectory.process.get("implemented_orientation"),
        preserved_planning_scope=planning.get("collision_geometry"),
        continuous_collision_proof=False,
    )
    if collision_check:
        import mplib
        from mplib.collision_detection import fcl
        base = trajectory.base_position
        pose = np.eye(4)
        pose[:3, 3] = -base
        mesh = fcl.load_mesh_as_BVH(str(trajectory.folder / "assembly.ply"), np.ones(3))
        objects = [fcl.FCLObject("workpiece", mplib.Pose(pose),
                                [fcl.CollisionObject(mesh)], [mplib.Pose()])]
        pose = np.eye(4)
        pose[:3, 3] = np.array([0, 0, -.045]) - base
        objects.append(fcl.FCLObject("table", mplib.Pose(pose),
                                    [fcl.CollisionObject(fcl.Box(1.8, 1.6, .09))], [mplib.Pose()]))
        planner = mplib.Planner(
            urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),
            srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),
            move_group="welding_tcp", objects=objects)
        failures = []
        for t, state in zip(times, states):
            contacts = (planner.check_for_self_collision(state.q)
                        + planner.check_for_env_collision(state.q))
            if contacts:
                failures.append(dict(time_s=float(t),
                                     pairs=[(c.link_name1, c.link_name2) for c in contacts]))
        result.update(collision_checked_states=len(times), colliding_states=len(failures),
                      collisions=failures)
    return result


def audit_factory_obstacles(proxy_path, output=None, samples=160):
    """Check reference sweeps against proxies exported from the actual set.

    Boxes enclose the pre-bevel cube and cylinders enclose the circular mesh.
    Every sample checks every cell's gear, including neighbouring workstations.
    The proxy file records the factory source hash so stale geometry is rejected.
    This test deliberately includes the table, legs and all new fixed equipment;
    flexible hoses/dress pack and cosmetic particle geometry are outside scope.
    """
    import hashlib
    import mplib
    from mplib.collision_detection import fcl
    proxy_path = Path(proxy_path)
    scene = json.loads(proxy_path.read_text())
    actual_hash = hashlib.sha256((ROOT / scene["source"]).read_bytes()).hexdigest()
    if scene["source_sha256"] != actual_hash:
        raise ValueError("Factory source changed after proxy export; export current geometry again")
    catalog = json.loads((ROOT / "catalog.json").read_text())
    ids = ["tee_joint_03", "pipe_flange_03", "butt_coupon_03", "lap_joint_03",
           "corner_bracket_03", "u_channel_03", "cross_stiffener_03",
           "stiffened_panel_03", "box_corner_03", "grid_frame_03"]
    ids += [row["id"] for row in catalog if row["id"] not in ids]
    ids = ids[:scene["cells"]]
    offsets = np.asarray(scene["offsets"])
    shapes = []
    for item in scene["proxies"]:
        shape = fcl.Box(*item["size"]) if item["type"] == "box" else fcl.Cylinder(item["radius"], item["length"])
        shapes.append((item, shape))
    model, results = RobotModel(), []
    for cell, (part, offset) in enumerate(zip(ids, offsets)):
        trajectory = WeldTrajectory(part, model=model)
        base = trajectory.base_position + offset
        objects = []
        for item, shape in shapes:
            pose = np.array(item["transform"])
            pose[:3, 3] -= base
            objects.append(fcl.FCLObject(item["name"], mplib.Pose(pose),
                                         [fcl.CollisionObject(shape)], [mplib.Pose()]))
        planner = mplib.Planner(
            urdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch_planner.urdf'),
            srdf=str(WELDING_CELL_ROOT / 'robot/iimt5_torch.srdf'),
            move_group="welding_tcp", objects=objects)
        times = np.unique(np.r_[trajectory.time,
                                (trajectory.time[1:]+trajectory.time[:-1])/2,
                                np.linspace(0, trajectory.duration, samples)])
        collisions = []
        support_contact_states = 0
        intended_support = f"Cell {cell:02} robot mounting spacer"
        for t in times:
            state = trajectory.sample(float(t))
            raw_contacts = planner.check_for_env_collision(state.q)
            # The resolved robot base is mounted 18 mm above the table. Its
            # own 18 mm spacer terminates at exactly that fixed base plane;
            # only this deliberate support face may touch base_link. Keep all
            # other links, bolts, other-cell plates and all gear collisionable.
            support = [contact for contact in raw_contacts
                       if {contact.link_name1, contact.link_name2}
                       == {"base_link", intended_support}]
            support_contact_states += bool(support)
            contacts = [contact for contact in raw_contacts if contact not in support]
            if contacts:
                collisions.append(dict(time_s=float(t), phase=state.phase,
                                       pairs=[(c.link_name1, c.link_name2) for c in contacts]))
        results.append(dict(cell=cell, part=part, checked_states=len(times),
                            colliding_states=len(collisions), collisions=collisions,
                            allowed_support_contact_states=support_contact_states))
        print("FACTORY_SWEEP", cell, part, "samples", len(times), "collisions", len(collisions), flush=True)
    report = dict(scope=scene["proxy_scope"], factory_source_sha256=actual_hash,
                  proxies=len(shapes), checked_cells=len(ids),
                  checked_states=sum(r["checked_states"] for r in results),
                  colliding_states=sum(r["colliding_states"] for r in results),
                  allowed_intentional_support_contact_states=sum(r["allowed_support_contact_states"] for r in results),
                  allowed_contact_rule="Only base_link against the same cell's 18 mm robot mounting spacer top face at z=0.018 m; every other link and bolt remains checked",
                  robot_collision_geometry="original full URDF CAD collision meshes, conservative wire radius 0.8 mm",
                  neighbouring_cells_checked=True, continuous_collision_proof=False,
                  limitations="Discrete reference samples; flexible hoses, moving dress pack and decorative text are excluded. No dynamics or continuous collision claim.",
                  results=results)
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    return report


def export_factory_obstacles(path, offsets):
    """Run inside Blender after building the factory and optional T fixture.

    Only factory solid meshes are exported; this function never imports bpy
    during normal motion-module use.  Record the factory source hash alongside
    the geometry, making the subsequent standalone FCL audit reproducible.
    """
    import hashlib
    import bpy
    bpy.context.view_layer.update()
    ignored = ("fixture hole", "number plate", "number", "source front",
               "source display", "cooling slit")
    proxies = []
    for obj in bpy.context.scene.objects:
        if (obj.type != "MESH"
                or not (obj.name.startswith("Cell ") or obj.name.startswith("Tee fixture"))
                or any(word in obj.name for word in ignored)
                or not (obj.data.name.startswith("FactoryUnitCube")
                        or obj.data.name.startswith("FactoryCylinder"))):
            continue
        bounds = np.asarray(obj.bound_box)
        low, high = bounds.min(0), bounds.max(0)
        center = (low+high)/2
        matrix = np.asarray(obj.matrix_world)
        scale = np.linalg.norm(matrix[:3, :3], axis=0)
        pose = np.eye(4)
        pose[:3, :3] = matrix[:3, :3] / scale
        pose[:3, 3] = (matrix @ np.r_[center, 1])[:3]
        dimensions = (high-low)*scale
        item = dict(name=obj.name,
                    cell=int(obj.name[5:7]) if obj.name.startswith("Cell ") else 0,
                    transform=pose.tolist())
        if obj.data.name.startswith("FactoryCylinder"):
            vertices = np.asarray([v.co[:] for v in obj.data.vertices])
            radius = float(np.linalg.norm(vertices[:, :2], axis=1).max())*max(scale[:2])
            item.update(type="cylinder", radius=radius, length=float(dimensions[2]))
        else:
            item.update(type="box", size=dimensions.tolist())
        proxies.append(item)
    report = dict(
        source="showcase_factory.py",
        source_sha256=hashlib.sha256((ROOT / "showcase_factory.py").read_bytes()).hexdigest(),
        cells=len(offsets), offsets=np.asarray(offsets).tolist(),
        proxy_scope="All solid per-cell meshes and optional Tee fixture meshes; excludes floor-hole decals, printed labels and redundant source-face details. Cylinders use enclosing circles; cubes use oriented pre-bevel bounds. Flexible cables are excluded.",
        proxies=proxies)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--export-factory", action="store_true",
                        help="Run inside Blender to build/export the final factory and T fixture proxies")
    parser.add_argument("--cells", type=int, default=12)
    parser.add_argument("--parts", nargs="*", help="Default: all catalog entries")
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--collision-check", action="store_true")
    parser.add_argument("--factory-obstacles", type=Path,
                        help="Audit current Blender factory proxies instead of original workpiece/table")
    parser.add_argument("--output", type=Path, default=ROOT / "visuals/v4/motion_audit.json")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if args.export_factory:
        if not 1 <= args.cells <= 40:
            parser.error("--cells must be 1..40")
        import bpy
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from showcase_factory import build_factory, build_tee_fixture
        bpy.ops.wm.read_factory_settings(use_empty=True)
        columns = min(4 if args.cells <= 16 else 8, args.cells)
        offsets = np.asarray([[(i % columns)*3.2, (i // columns)*3.6, 0.]
                              for i in range(args.cells)])
        factory = build_factory(offsets, floor_z=-.82, quality="final")
        build_tee_fixture(offsets[0], materials=factory["materials"])
        report = export_factory_obstacles(args.output, offsets)
        print("FACTORY_PROXIES_EXPORTED", len(report["proxies"]), args.output, flush=True)
        return
    if not args.validate:
        parser.print_help()
        return
    if args.factory_obstacles:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = audit_factory_obstacles(args.factory_obstacles, args.output, args.samples)
        raise SystemExit(1 if report["colliding_states"] else 0)
    model = RobotModel()
    ids = args.parts or [row["id"] for row in json.loads((ROOT / "catalog.json").read_text())]
    results = []
    for part in ids:
        result = audit_trajectory(WeldTrajectory(part, model=model), args.samples, args.collision_check)
        results.append(result)
        print("MOTION_AUDIT", part, "error_mm", round(result["max_position_error_mm"], 5),
              "rejected_arc_states", result["arc_gating_rejected_weld_states"],
              "collisions", result.get("colliding_states", "not checked"), flush=True)
    report = dict(
        mode="deterministic reference replay, no training or dynamics claims",
        tool="resolved URDF welding_tcp: CAD nozzle + 15 mm wire, flange adapter +4 mm Z",
        limitations=["CAD TCP requires physical calibration",
                     "GMAW process cards are simulation references, not qualified WPS",
                     "existing torch angles are preserved; 10-degree travel tilt is not applied to every fillet",
                     "discrete collision samples do not prove continuous clearance",
                     "collision checks cover original robot/workpiece/table, not new decorative factory assets"],
        parts=len(results), checked_states=sum(r["sampled_states"] for r in results),
        joint_limit_violations=sum(r["joint_limit_violations"] for r in results),
        velocity_limit_violations=sum(r["velocity_limit_violations"] for r in results),
        rejected_arc_states=sum(r["arc_gating_rejected_weld_states"] for r in results),
        max_position_error_mm=max(r["max_position_error_mm"] for r in results),
        max_orientation_error_deg=max(r["max_orientation_error_deg"] for r in results),
        collisions_checked=bool(args.collision_check),
        colliding_states=sum(r.get("colliding_states", 0) for r in results) if args.collision_check else None,
        results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print("MOTION_AUDIT_COMPLETE", args.output, flush=True)
    if report["joint_limit_violations"] or report["velocity_limit_violations"] or report["rejected_arc_states"] or report["colliding_states"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
