"""CAD, fixture and exact displayed cable checks for the v5 complete jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from showcase_motion_v5 import (ROOT, PARTS, WeldTrajectoryV5, dresspack_points,dresspack_attachment,
                               _planner, _set_part_pose, _unit, _rotation)


def _axis_rotation(axis):
    axis=_unit(axis)
    cross=np.cross([0.,0.,1.],axis)
    angle=np.arccos(np.clip(axis[2],-1.,1.))
    return _rotation(cross if np.linalg.norm(cross)>1e-8 else [1.,0.,0.],angle)


def _conservative_straight_runs(points, tolerance=1e-6):
    """RDP centreline reduction; caller inflates radius by the tolerance."""
    points=np.asarray(points)
    if len(points)<=2:return points
    a,b=points[0],points[-1];line=b-a;denom=float(np.dot(line,line))
    u=np.clip((points-a)@line/max(denom,1e-20),0.,1.)
    distance=np.linalg.norm(points-(a+u[:,None]*line),axis=1)
    index=int(np.argmax(distance))
    if distance[index]<=tolerance:return points[[0,-1]]
    return np.vstack([_conservative_straight_runs(points[:index+1],tolerance)[:-1],
                      _conservative_straight_runs(points[index:],tolerance)])


def capsule_object(name, points, radius, origin=(0.,0.,0.), trim_end=0., straight_runs=False):
    import mplib
    from mplib.collision_detection import fcl
    points=np.asarray(points,dtype=float).copy()-origin
    if straight_runs:
        points=_conservative_straight_runs(points)
        radius+=1e-6  # encloses every original displayed segment, including float32 sampling noise
    if trim_end:
        remain=float(trim_end)
        while len(points)>1 and remain>0:
            distance=float(np.linalg.norm(points[-1]-points[-2]))
            if distance<=remain:
                points=points[:-1];remain-=distance
            else:
                points[-1]=points[-2]+(points[-1]-points[-2])*(1-remain/distance)
                remain=0.
    shapes,poses=[],[]
    for a,b in zip(points[:-1],points[1:]):
        length=float(np.linalg.norm(b-a))
        if length<1e-8:continue
        pose=np.eye(4);pose[:3,:3]=_axis_rotation(b-a);pose[:3,3]=(a+b)/2
        shapes.append(fcl.CollisionObject(fcl.Capsule(radius,length)))
        poses.append(mplib.Pose(pose))
    return fcl.FCLObject(name,mplib.Pose(),shapes,poses)


def proxy_object(proxy, origin=(0.,0.,0.), transform=None):
    import mplib
    from mplib.collision_detection import fcl
    pose=np.eye(4);pose[:3,3]=proxy["center"]
    if proxy["shape"]=="box":
        pose[:3,:3]=proxy.get("rotation",np.eye(3))
        geometry=fcl.Box(*proxy["size"])
    else:
        pose[:3,:3]=_axis_rotation(proxy.get("axis",[0,0,1]))
        geometry=fcl.Cylinder(proxy["radius"],proxy["height"])
    if transform is not None:pose=transform@pose
    pose[:3,3]-=origin
    return fcl.FCLObject(proxy["name"],mplib.Pose(pose),[fcl.CollisionObject(geometry)],[mplib.Pose()])


def proxy_bounds(proxy, transform=None):
    center=np.asarray(proxy["center"],dtype=float)
    rotation=np.asarray(proxy.get("rotation",np.eye(3)))
    if proxy["shape"]=="cylinder":rotation=_axis_rotation(proxy.get("axis",[0,0,1]))
    if transform is not None:
        center=(transform@np.r_[center,1.])[:3];rotation=transform[:3,:3]@rotation
    if proxy["shape"]=="box":
        half=np.abs(rotation)@(np.asarray(proxy["size"])*.5)
    else:
        axis=rotation[:,2]
        half=proxy["radius"]*np.sqrt(np.maximum(0.,1-axis*axis))+proxy["height"]*.5*np.abs(axis)
    return center-half,center+half


def guide_object(guide,origin=(0.,0.,0.)):
    segments=np.asarray(guide["segments"])
    points=np.vstack([segments[:,0,:],segments[-1,1,:]])
    # Radius inflation bounds the circular centreline's deviation from its
    # sampled chord: actual hollow torus is enclosed without filling its hole.
    error=guide["major_radius_m"]*(1-np.cos(np.pi/len(segments)))
    return capsule_object(guide["name"],points,guide["wire_radius_m"]+error,origin=origin)


def _cable_environment(tr):
    out=ROOT/"visuals/v5"
    if not (out/"workholding_proxies.json").exists():return [],[],None,None,None
    fixed=json.loads((out/"station_static_proxies.json").read_text())
    fixtures=json.loads((out/"workholding_proxies.json").read_text())["fixtures"]
    own=next(f for f in fixtures if f["part_id"]==tr.part_id)
    cell=fixtures.index(own)
    offset=np.asarray(own["offset"]);base=tr.base_position+offset
    proxies=fixed["objects"]+[p for f in fixtures for p in f["static_proxies"]]
    records=[]
    for proxy in proxies:
        lo,hi=proxy_bounds(proxy)
        records.append((proxy["name"],proxy_object(proxy,origin=base),lo-offset,hi-offset))
    own_feed=None
    for cable in json.loads((out/"static_cables.json").read_text())["cables"]:
        points=np.asarray(cable["points"]);radius=cable["radius_m"]
        connected=cable["name"]==f"V5 Cell {cell:02} welding source feed"
        if connected:own_feed=cable
        records.append((cable["name"],capsule_object(cable["name"],points,radius,origin=base,straight_runs=True,trim_end=.025 if connected else 0.),
                        points.min(0)-radius-offset,points.max(0)+radius-offset))
    own_guide=None
    for guide in json.loads((out/"cable_guides.json").read_text())["guides"]:
        segments=np.asarray(guide["segments"]).reshape(-1,3)
        radius=guide["wire_radius_m"]+guide["major_radius_m"]*(1-np.cos(np.pi/len(guide["segments"])))
        records.append((guide["name"],guide_object(guide,origin=base),segments.min(0)-radius-offset,segments.max(0)+radius-offset))
        if guide["cell"]==cell:own_guide=guide
    return records,own.get("rotating_proxies",[]),fixed["source_sha256"],own_feed,own_guide


def audit_dresspack(part_id, dt=.1, factory=None):
    import mplib
    from mplib.collision_detection import fcl
    tr=WeldTrajectoryV5(part_id);planner,mesh=_planner(tr.metadata,tr.base_position)
    environment,rotating_proxies,factory_hash,own_feed,own_guide=_cable_environment(tr)
    env_low=np.asarray([r[2] for r in environment]);env_high=np.asarray([r[3] for r in environment])
    times=np.unique(np.r_[np.arange(0,tr.duration,dt),tr.duration,
                          list(tr.schedule[k] for k in ["ignition_start_s","weld_start_s","weld_end_s","arc_end_s","retreat_start_s"])])
    failures=[];minfloor=float("inf");minbend=float("inf")
    if own_feed is not None:
        fixture=next(f for f in json.loads((ROOT/"visuals/v5/workholding_proxies.json").read_text())["fixtures"] if f["part_id"]==part_id)
        offset=np.asarray(fixture["offset"])
        first=dresspack_points(tr.sample(0.))+offset
        endpoint_error=float(np.linalg.norm(np.asarray(own_feed["points"])[-1]-first[0]))
        tangent_cos=float(np.dot(_unit(np.asarray(own_feed["points"])[-1]-np.asarray(own_feed["points"])[-2]),_unit(first[1]-first[0])))
        if endpoint_error>2e-6 or tangent_cos<.999 or abs(own_feed["radius_m"]-.009)>1e-8:
            raise ValueError(f"Broken source-feed/dresspack joint: {part_id}: {endpoint_error}, {tangent_cos}")
    else:endpoint_error=tangent_cos=None
    envelope_low=np.full(3,np.inf);envelope_high=np.full(3,-np.inf)
    for t in times:
        st=tr.sample(float(t));points=dresspack_points(st)
        minfloor=min(minfloor,float(points[:,2].min()+.82-.009))
        cable=capsule_object("v5 dynamic dresspack",points,.009,origin=tr.base_position)
        cable_free=capsule_object("v5 dynamic free dresspack",points,.009,origin=tr.base_position,trim_end=.025)
        if tr.positioner:_set_part_pose(planner,mesh,tr.metadata,tr.base_position,st.positioner_angle)
        links=[]
        for name in planner.planning_world.get_object_names():
            if fcl.collide(cable,planner.planning_world.get_object(name)).is_collision():links.append(name)
        planner.robot.set_qpos(st.q,True)
        for c in planner.robot.get_fcl_model().check_collision_with(cable_free):
            links.append(c.link_name1 if c.link_name1!="v5 dynamic free dresspack" else c.link_name2)
        low,high=points.min(0)-.009,points.max(0)+.009
        envelope_low=np.minimum(envelope_low,low);envelope_high=np.maximum(envelope_high,high)
        if environment:
            candidates=np.flatnonzero(np.all(env_high>=low,axis=1)&np.all(env_low<=high,axis=1))
            for index in candidates:
                name,obj,_,_=environment[index]
                if fcl.collide(cable,obj).is_collision():links.append(name)
        for proxy in rotating_proxies:
            lo,hi=proxy_bounds(proxy,st.part_transform)
            if np.all(hi>=low) and np.all(lo<=high):
                obj=proxy_object(proxy,origin=tr.base_position,transform=st.part_transform)
                if fcl.collide(cable,obj).is_collision():links.append(proxy["name"])
        port,normal,connector=dresspack_attachment(st)
        if connector["kind"]=="robotic adapter side service connector":
            frame=st.frames[connector["frame"]]
            ends=np.asarray([(frame@np.r_[connector[key],1.])[:3] for key in ("start_local_m","end_local_m")])
            service=capsule_object("v5 physical service coupler",ends,connector["radius_m"],origin=tr.base_position)
            for name in planner.planning_world.get_object_names():
                if fcl.collide(service,planner.planning_world.get_object(name)).is_collision():links.append("service/"+name)
            for c in planner.robot.get_fcl_model().check_collision_with(service):
                robot_link=c.link_name1 if c.link_name1!="v5 physical service coupler" else c.link_name2
                if robot_link not in ("wrist_3_link","torch_adapter","torch_body"):
                    links.append("service/"+robot_link)
        if links:failures.append(dict(time_s=float(t),phase=st.phase,objects=sorted(set(links))))
        a,b=np.diff(points,axis=0)[:-1],np.diff(points,axis=0)[1:]
        denom=np.linalg.norm(np.cross(a,b),axis=1)*2
        radii=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1)/np.maximum(denom,1e-12)
        minbend=min(minbend,float(radii.min()))
    report=dict(part=part_id,checked_states=len(times),radius_m=.009,displayed_polyline_samples=len(points),
                colliding_states=len(failures),collisions=failures,minimum_floor_clearance_m=minfloor,
                minimum_sampled_bend_radius_m=minbend,
                intentional_contact="Only final 25 mm at the specified upper torch CAD port is omitted from cable/robot contact queries; full cable remains checked against table/workpiece/positioner",
                scope="exact displayed circular-filleted96-point POLY segments as radius9mm FCL capsules; full robot/torch CAD, actual rotating assembly and workholding, all fixed station/fixture proxies and static cables, table, positioner and floor; discrete time samples",
                service_connector=connector,
                factory_source_sha256=factory_hash,
                source_feed_endpoint_error_m=endpoint_error,source_feed_tangent_cos=tangent_cos,
                source_feed_joint_rule="Only final25mm of own same-radius source feed omitted from inter-cable overlap test; exact displayed endpoint and tangent continuity explicitly checked",
                guide_ring_hole_model="32 centreline capsules inflated by circle/chord error; torus hole remains open",
                swept_cable_bounds_cell_m=[envelope_low.tolist(),envelope_high.tolist()],
                source_sha256=hashlib.sha256((ROOT/"showcase_motion_v5.py").read_bytes()).hexdigest(),
                trajectory_sha256=hashlib.sha256(tr.path.read_bytes()).hexdigest())
    print("V5_DRESSPACK",part_id,len(times),"collisions",len(failures),"minbend_mm",round(minbend*1000,2),flush=True)
    return report


def audit_factory(part_id, fixture, static, cables, dt=.05):
    import mplib
    from mplib.collision_detection import fcl
    tr=WeldTrajectoryV5(part_id);offset=np.asarray(fixture["offset"]);base=tr.base_position+offset
    planner,mesh=_planner(tr.metadata,tr.base_position)
    # Build all neighbours' fixed equipment in this robot's base frame.
    objects=[proxy_object(p,origin=base) for p in static]
    objects += [capsule_object(c["name"],c["points"],c["radius_m"],origin=base,straight_runs=True) for c in cables]
    guides=json.loads((ROOT/"visuals/v5/cable_guides.json").read_text())["guides"]
    objects += [guide_object(g,origin=base) for g in guides]
    # Original local workpiece/table are retained; all additional gear is world-offset aware.
    for obj in objects:planner.planning_world.add_object(obj)
    rotate=fixture.get("rotating_proxies",[])
    times=np.unique(np.r_[np.arange(0,tr.duration,dt),tr.duration,tr.time,
                          (tr.time[:-1]+tr.time[1:])*.5])
    collisions=[];supports=0
    # Fixture record order is exactly the renderer's catalog-interleaved cell order.
    cell=next(i for i,c in enumerate(json.loads((ROOT/"visuals/v5/workholding_proxies.json").read_text())["fixtures"]) if c["part_id"]==part_id)
    support_name=f"V5 Cell {cell:02} robot mounting spacer"
    for t in times:
        st=tr.sample(float(t))
        if tr.positioner:_set_part_pose(planner,mesh,tr.metadata,tr.base_position,st.positioner_angle)
        for p in rotate:
            if planner.planning_world.has_object(p["name"]):planner.planning_world.remove_object(p["name"])
            # State without offset maps part->cell; combine offset separately.
            transform=st.part_transform.copy();transform[:3,3]+=offset
            planner.planning_world.add_object(proxy_object(p,origin=base,transform=transform))
        raw=planner.check_for_env_collision(st.q)
        allowed=[c for c in raw if {c.link_name1,c.link_name2}=={"base_link",support_name}]
        supports+=bool(allowed)
        bad=[c for c in raw if c not in allowed]
        if bad:collisions.append(dict(time_s=float(t),phase=st.phase,pairs=[(c.link_name1,c.link_name2) for c in bad]))
    print("V5_FACTORY",part_id,len(times),"collisions",len(collisions),flush=True)
    return dict(part=part_id,checked_states=len(times),colliding_states=len(collisions),collisions=collisions,
                allowed_support_contact_states=supports,static_mesh_proxies=len(static),static_cables=len(cables),
                rotating_fixture_proxies=len(rotate),continuous_collision_proof=False,
                trajectory_sha256=hashlib.sha256(tr.path.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256((ROOT/"showcase_motion_v5.py").read_bytes()).hexdigest(),
                audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                factory_source_sha256=hashlib.sha256((ROOT/"showcase_factory_v5.py").read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dresspack",action="store_true")
    parser.add_argument("--factory",action="store_true")
    parser.add_argument("--parts",nargs="*")
    parser.add_argument("--dt",type=float,default=.05)
    args=parser.parse_args()
    ids=args.parts or [r["id"] for r in json.loads((PARTS/"catalog.json").read_text())]
    out=ROOT/"visuals/v5";out.mkdir(parents=True,exist_ok=True)
    if args.dresspack:
        results=[audit_dresspack(i,args.dt) for i in ids]
        report=dict(jobs=len(results),checked_states=sum(r["checked_states"] for r in results),
                    colliding_states=sum(r["colliding_states"] for r in results),results=results)
        (out/"dresspack_audit_v5.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        if report["colliding_states"]:raise SystemExit(1)
    if args.factory:
        fixed=json.loads((out/"station_static_proxies.json").read_text())
        fixtures=json.loads((out/"workholding_proxies.json").read_text())["fixtures"]
        cables=json.loads((out/"static_cables.json").read_text())["cables"]
        actual=hashlib.sha256((ROOT/"showcase_factory_v5.py").read_bytes()).hexdigest()
        if fixed["source_sha256"]!=actual or any(f["source_sha256"]!=actual for f in fixtures):
            raise ValueError("Factory geometry/source hash changed: re-export proxies")
        static=fixed["objects"]+[p for f in fixtures for p in f["static_proxies"]]
        results=[audit_factory(i,next(f for f in fixtures if f["part_id"]==i),static,cables,args.dt) for i in ids]
        report=dict(jobs=len(results),checked_states=sum(r["checked_states"] for r in results),
                    colliding_states=sum(r["colliding_states"] for r in results),
                    factory_source_sha256=actual,static_mesh_proxies=len(static),static_cables=len(cables),results=results,
                    input_file_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in
                                       ["station_static_proxies.json","workholding_proxies.json","static_cables.json","cable_guides.json"]},
                    allowed_contact="Own base_link against own18mm mounting-spacer supportface only",
                    scope="all fixed table/station and workholding proxies, full32 displayed static cables as capsules, actual moving pipe fixture jaws; original robot and torch CAD; discrete time samples")
        (out/"factory_sweep_audit_v5.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        if report["colliding_states"]:raise SystemExit(1)


if __name__=="__main__":main()
