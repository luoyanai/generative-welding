"""Actual mounted-scene CAD and displayed-cable checks, including overhead.

All world obstacles are transformed by the complete robot-base inverse. This
is essential for a genuinely ceiling-mounted robot; subtracting translation
alone is incorrect. Input hashes identify every trajectory and exported set.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import showcase_motion_v5 as old
import showcase_motion_v6 as motion
import showcase_v5_audit as common
from showcase_motion import _unit

ROOT=motion.ROOT


def transformed_points(points,transform):
    points=np.asarray(points)
    return (transform@np.c_[points,np.ones(len(points))].T).T[:,:3]


def cable_object(cable,inverse,trim_end=0.):
    return common.capsule_object(cable["name"],transformed_points(cable["points"],inverse),
                                 cable["radius_m"],trim_end=trim_end,straight_runs=True)


def guide_object(guide,inverse):
    segments=np.asarray(guide["segments"])
    points=np.vstack([segments[:,0,:],segments[-1,1,:]])
    extra=guide["major_radius_m"]*(1-np.cos(np.pi/len(segments)))
    return common.capsule_object(guide["name"],transformed_points(points,inverse),guide["wire_radius_m"]+extra)


def _base_transform(trajectory,offset):
    if hasattr(trajectory,"robot_base_transform"):
        result=trajectory.robot_base_transform.copy();result[:3,3]+=offset;return result
    result=np.eye(4);result[:3,3]=trajectory.base_position+offset;return result


def _near_bounds(lo,hi,base,radius=2.5):
    delta=np.maximum(np.maximum(lo-base,base-hi),0.)
    return float(np.dot(delta,delta))<=radius*radius


def _all_inputs():
    out=ROOT/"visuals/v5"
    names=["station_static_proxies.json","workholding_proxies.json","static_cables.json","cable_guides.json"]
    data={name:json.loads((out/name).read_text()) for name in names}
    hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names}
    return data,hashes


def audit_job(part_id,inputs,dt=1/24,sample_times=None,measure_top_clearance=False):
    import mplib
    from mplib.collision_detection import fcl
    fixtures=inputs["workholding_proxies.json"]["fixtures"]
    fixture=next(f for f in fixtures if f["part_id"]==part_id)
    cell=fixtures.index(fixture);offset=np.asarray(fixture["offset"])
    tr=motion.WeldTrajectoryV5(part_id);base=_base_transform(tr,offset);inverse=np.linalg.inv(base)
    if part_id in motion.NEW_IDS:
        planner,mesh=motion.collision_planner(tr.metadata,tr.base_position_local)
        part_name="v6 workpiece"
    else:
        planner,mesh=old._planner(tr.metadata,tr.base_position)
        part_name="v5 workpiece"
    # The 2.5m broadphase exceeds the supplied URDF chain+torch bound (<1.8m).
    # Actual displayed cable points are additionally asserted inside it at
    # every tested pose, so omitted far objects cannot touch either geometry.
    static={p["name"]:p for p in inputs["station_static_proxies.json"]["objects"]}
    static.update({p["name"]:p for f in fixtures for p in f["static_proxies"]})
    records=[]
    for proxy in static.values():
        lo,hi=common.proxy_bounds(proxy)
        if _near_bounds(lo,hi,base[:3,3]):
            obj=common.proxy_object(proxy,transform=inverse)
            planner.planning_world.add_object(obj);records.append((proxy["name"],obj,lo,hi,obj))
    cables=inputs["static_cables.json"]["cables"]
    own_feed=next(c for c in cables if c["cell"]==cell and c["kind"]=="welding source feed")
    for cable in cables:
        points=np.asarray(cable["points"]);r=cable["radius_m"]
        lo,hi=points.min(0)-r,points.max(0)+r
        if _near_bounds(lo,hi,base[:3,3]):
            full=cable_object(cable,inverse);planner.planning_world.add_object(full)
            dynamic=cable_object(cable,inverse,trim_end=.025) if cable["name"]==own_feed["name"] else full
            records.append((cable["name"],full,lo,hi,dynamic))
    for guide in inputs["cable_guides.json"]["guides"]:
        points=np.asarray(guide["segments"]).reshape(-1,3);r=guide["wire_radius_m"]+.0002
        lo,hi=points.min(0)-r,points.max(0)+r
        if _near_bounds(lo,hi,base[:3,3]):
            obj=guide_object(guide,inverse);planner.planning_world.add_object(obj);records.append((guide["name"],obj,lo,hi,obj))
    # Include an actual world floor under the inverted or upright station.
    floor=dict(name="actual world floor",shape="box",center=(offset+[0,0,-.87]).tolist(),size=[5.,5.,.1])
    floor_obj=common.proxy_object(floor,transform=inverse);planner.planning_world.add_object(floor_obj)
    records.append((floor["name"],floor_obj,offset+[-2.5,-2.5,-.92],offset+[2.5,2.5,-.82],floor_obj))
    low=np.asarray([r[2] for r in records]);high=np.asarray([r[3] for r in records])
    allowed_mounts=set(fixture.get("robot_mount_contact_names",[]))|{f"V5 Cell {cell:02} robot mounting spacer"}
    first=motion.dresspack_points(tr.sample(0.,offset=offset));feed_points=np.asarray(own_feed["points"])
    joint_error=float(np.linalg.norm(feed_points[-1]-first[0]));joint_tangent=float(np.dot(_unit(feed_points[-1]-feed_points[-2]),_unit(first[1]-first[0])))
    if joint_error>2e-6 or joint_tangent<.999 or abs(own_feed["radius_m"]-.009)>1e-8:
        raise ValueError(f"Source feed continuity failed {part_id}: {joint_error}, {joint_tangent}")
    schedule=tr.schedule
    times=np.unique(np.r_[np.arange(0,tr.duration,dt) if sample_times is None else np.asarray(sample_times),tr.duration,
                          [schedule[k] for k in ("ignition_start_s","weld_start_s","weld_end_s","arc_end_s","retreat_start_s")]])
    factory_fail=[];self_fail=[];cable_fail=[];coupler_fail=[];supports=0;minbend=float("inf");maxradius=0.
    top_objects=[r for r in records if any(key in r[0] for key in (
        "elevated fixture", "robot mounting", "fixture internal structural web",
        "native flange", "adapter to beam", "portal transverse crossbeam", "portal longitudinal tie beam"))]
    nearest_top=None
    envelope_lo=np.full(3,np.inf);envelope_hi=np.full(3,-np.inf)
    for t in times:
        st=tr.sample(float(t),offset=offset)
        # Update the actual rotating/inverted part in the robot's own frame.
        relative=inverse@st.part_transform
        planner.planning_world.remove_object(part_name)
        workpiece=fcl.FCLObject(part_name,mplib.Pose(relative),[fcl.CollisionObject(mesh)],[mplib.Pose()])
        planner.planning_world.add_object(workpiece)
        rotating=[]
        for proxy in fixture.get("rotating_proxies",[]):
            if planner.planning_world.has_object(proxy["name"]):planner.planning_world.remove_object(proxy["name"])
            obj=common.proxy_object(proxy,transform=inverse@st.part_transform)
            planner.planning_world.add_object(obj);rotating.append((proxy,obj))
        raw=planner.check_for_env_collision(st.q)
        self_bad=planner.check_for_self_collision(st.q)
        if self_bad:self_fail.append(dict(time_s=float(t),pairs=[(c.link_name1,c.link_name2) for c in self_bad]))
        bad=[]
        for c in raw:
            pair={c.link_name1,c.link_name2}
            if "base_link" in pair and any(name in pair for name in allowed_mounts):supports+=1
            else:bad.append((c.link_name1,c.link_name2))
        if bad:factory_fail.append(dict(time_s=float(t),phase=st.phase,pairs=bad))
        points=motion.dresspack_points(st)
        maxradius=max(maxradius,float(np.linalg.norm(points-base[:3,3],axis=1).max())+.009)
        if maxradius>2.5:raise ValueError("Cable exceeds validated broadphase bound")
        cable=common.capsule_object("actual displayed dresspack",transformed_points(points,inverse),.009)
        free=common.capsule_object("free dresspack",transformed_points(points,inverse),.009,trim_end=.025)
        planner.robot.set_qpos(st.q,True)
        if measure_top_clearance:
            for link in planner.robot.get_fcl_model().get_collision_objects():
                if link.name=="base_link":continue
                for name,obj,*_ in top_objects:
                    distance=fcl.distance(link,obj)
                    value=float(distance.min_distance)
                    if nearest_top is None or value<nearest_top["distance_m"]:
                        nearest_top=dict(distance_m=value,time_s=float(t),phase=st.phase,
                                         robot_link=link.name,obstacle=name,
                                         nearest_points_robot_base_frame=np.asarray(distance.nearest_points).tolist())
        hits=[c.link_name1 if c.link_name1!="free dresspack" else c.link_name2 for c in planner.robot.get_fcl_model().check_collision_with(free)]
        aabb_lo,aabb_hi=points.min(0)-.009,points.max(0)+.009
        envelope_lo=np.minimum(envelope_lo,aabb_lo);envelope_hi=np.maximum(envelope_hi,aabb_hi)
        candidates=np.flatnonzero(np.all(high>=aabb_lo,axis=1)&np.all(low<=aabb_hi,axis=1))
        for i in candidates:
            if fcl.collide(cable,records[i][4]).is_collision():hits.append(records[i][0])
        if fcl.collide(cable,workpiece).is_collision():hits.append("actual workpiece")
        for proxy,obj in rotating:
            if fcl.collide(cable,obj).is_collision():hits.append(proxy["name"])
        if hits:cable_fail.append(dict(time_s=float(t),phase=st.phase,objects=sorted(set(hits))))
        _,_,connector=motion.dresspack_attachment(st)
        if connector["kind"]=="robotic adapter side service connector":
            frame=st.frames[connector["frame"]]
            ends=np.asarray([(frame@np.r_[connector[k],1.])[:3] for k in ("start_local_m","end_local_m")])
            service=common.capsule_object("physical service coupler",transformed_points(ends,inverse),connector["radius_m"])
            bad_links=[]
            for c in planner.robot.get_fcl_model().check_collision_with(service):
                link=c.link_name1 if c.link_name1!="physical service coupler" else c.link_name2
                if link not in ("wrist_3_link","torch_adapter","torch_body"):bad_links.append(link)
            for name in planner.planning_world.get_object_names():
                if fcl.collide(service,planner.planning_world.get_object(name)).is_collision():bad_links.append(name)
            if bad_links:coupler_fail.append(dict(time_s=float(t),objects=sorted(set(bad_links))))
        a,b=np.diff(points,axis=0)[:-1],np.diff(points,axis=0)[1:]
        radius=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1)/np.maximum(2*np.linalg.norm(np.cross(a,b),axis=1),1e-12)
        minbend=min(minbend,float(radius.min()))
    result=dict(part=part_id,cell=cell,checked_states=len(times),factory_collision_states=len(factory_fail),factory_collisions=factory_fail,
                self_collision_states=len(self_fail),self_collisions=self_fail,
                cable_collision_states=len(cable_fail),cable_collisions=cable_fail,service_coupler_collision_states=len(coupler_fail),service_coupler_collisions=coupler_fail,
                intended_base_mount_contacts=supports,minimum_cable_bend_radius_m=minbend,maximum_cable_radius_from_base_m=maxradius,
                cable_swept_bounds_world_m=[envelope_lo.tolist(),envelope_hi.tolist()],source_feed_endpoint_error_m=joint_error,source_feed_tangent_cos=joint_tangent,
                robot_base_transform_world=base.tolist(),gravity_world_m_s2=[0,0,-9.81],gravity_base_m_s2=(base[:3,:3].T@[0,0,-9.81]).tolist(),
                retained_nearby_static_objects=len(records),all_static_proxy_count=len(static),all_static_cables=len(cables),all_ring_guides=len(inputs["cable_guides.json"]["guides"]),
                allowed_mount_names=sorted(allowed_mounts),source_sha256=hashlib.sha256(Path(motion.__file__).read_bytes()).hexdigest(),
                dependency_v5_source_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                trajectory_sha256=hashlib.sha256(tr.path.read_bytes()).hexdigest(),geometry_sha256=hashlib.sha256((tr.folder/"geometry.npz").read_bytes()).hexdigest(),
                continuous_collision_proof=False)
    if measure_top_clearance:
        result["moving_robot_to_top_structure_minimum_clearance"]=nearest_top
    print("V6_ACTUAL_SCENE",part_id,len(times),"robot",len(factory_fail),"cable",len(cable_fail),"coupler",len(coupler_fail),"bend_mm",round(minbend*1000,2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--parts",nargs="*");p.add_argument("--dt",type=float,default=1/24)
    p.add_argument("--output",type=Path,default=ROOT/"visuals/v5/actual_scene_audit_v6.json");args=p.parse_args()
    inputs,hashes=_all_inputs();fixtures=inputs["workholding_proxies.json"]["fixtures"]
    actual_hash=hashlib.sha256((ROOT/"showcase_factory_v5.py").read_bytes()).hexdigest()
    if inputs["station_static_proxies.json"]["source_sha256"]!=actual_hash or any(f["source_sha256"]!=actual_hash for f in fixtures):
        raise ValueError("Factory source changed after proxy export")
    ids=args.parts or [f["part_id"] for f in fixtures]
    results=[audit_job(ident,inputs,args.dt) for ident in ids]
    pair_overlaps=[]
    for i,a in enumerate(results):
        for b in results[i+1:]:
            alo,ahi=np.asarray(a["cable_swept_bounds_world_m"]);blo,bhi=np.asarray(b["cable_swept_bounds_world_m"])
            if np.all(ahi>=blo) and np.all(bhi>=alo):pair_overlaps.append([a["part"],b["part"]])
    report=dict(jobs=len(results),checked_states=sum(r["checked_states"] for r in results),
                factory_collision_states=sum(r["factory_collision_states"] for r in results),cable_collision_states=sum(r["cable_collision_states"] for r in results),
                self_collision_states=sum(r["self_collision_states"] for r in results),
                service_coupler_collision_states=sum(r["service_coupler_collision_states"] for r in results),
                interstation_cable_swept_aabb_overlaps=pair_overlaps,factory_source_sha256=actual_hash,input_file_sha256=hashes,results=results,
                scope="actual full robot-base transforms; original robot/torch CAD; all exported station, portal, clamp and rotating workholding geometry; displayed static/dynamic cables and actual hollow rings",
                allowed_contacts="only own base_link fasteners/spacer; final25mm of torch cable for its fixed attachment; final25mm of own continuous same-radius source feed with explicit endpoint+tangent checks; coupler mating only at wrist3/adapter/torch body",
                limitations="discrete time checks, conservative primitives, no continuous collision proof; inverted mount is geometric study, not manufacturer approval, gantry FEA or verified gravity compensation")
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    if report["factory_collision_states"] or report["self_collision_states"] or report["cable_collision_states"] or report["service_coupler_collision_states"] or pair_overlaps:raise SystemExit(1)


if __name__=="__main__":main()
