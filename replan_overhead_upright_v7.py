"""Rebuild the suspended-robot job with a normally upright tall workpiece.

Only the robot is inverted.  Two actual upper T-joint plates remain upright at
z=1.05m above the table and stand on a separate conductive box-column fixture.
The parent-metal thermal ROI stays local to the upper joint.  The floor portal,
column holder, clamps and all dress cables are audited again in the full scene.
"""
from __future__ import annotations
from project_paths import WELDING_CELL_ROOT
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

B=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
import showcase_motion_v5 as old
import showcase_motion_v6 as motion
from showcase_motion import RobotModel,_unit,_rotation

JOB='overhead_v5'


def factory_environment(planner,metadata,base):
    """Actual portal, mounting fasteners, holders, cords and hollow guides."""
    import showcase_v6_audit as scene
    import showcase_v5_audit as common
    inputs,_=scene._all_inputs()
    factory_sha=hashlib.sha256((B/'showcase_factory_v5.py').read_bytes()).hexdigest()
    fixture=next(f for f in inputs['workholding_proxies.json']['fixtures'] if f['part_id']==JOB)
    if fixture['source_sha256']!=factory_sha or inputs['station_static_proxies.json']['source_sha256']!=factory_sha:
        raise RuntimeError('Export the current upright high-workpiece factory before planning')
    offset=np.asarray(fixture['offset']);cell=inputs['workholding_proxies.json']['fixtures'].index(fixture)
    robot_base=np.asarray(metadata['cell_transform'],float).copy()
    robot_base[:3,3]=(robot_base@np.r_[base,1.])[:3]+offset
    inverse=np.linalg.inv(robot_base);objects=[]
    static={p['name']:p for p in inputs['station_static_proxies.json']['objects']}
    static.update({p['name']:p for f in inputs['workholding_proxies.json']['fixtures'] for p in f['static_proxies']})
    for proxy in static.values():
        lo,hi=common.proxy_bounds(proxy)
        if scene._near_bounds(lo,hi,robot_base[:3,3]):
            obj=common.proxy_object(proxy,transform=inverse)
            planner.planning_world.add_object(obj);objects.append(obj)
    for cable in inputs['static_cables.json']['cables']:
        points=np.asarray(cable['points']);r=cable['radius_m']
        if scene._near_bounds(points.min(0)-r,points.max(0)+r,robot_base[:3,3]):
            obj=scene.cable_object(cable,inverse);planner.planning_world.add_object(obj)
            objects.append(scene.cable_object(cable,inverse,trim_end=.025)
                           if cable['cell']==cell and cable['kind']=='welding source feed' else obj)
    for guide in inputs['cable_guides.json']['guides']:
        points=np.asarray(guide['segments']).reshape(-1,3);r=guide['wire_radius_m']+.0002
        if scene._near_bounds(points.min(0)-r,points.max(0)+r,robot_base[:3,3]):
            obj=scene.guide_object(guide,inverse);planner.planning_world.add_object(obj);objects.append(obj)
    floor=dict(name='actual world floor q planner',shape='box',center=(offset+[0,0,-.87]).tolist(),size=[5.,5.,.1])
    obj=common.proxy_object(floor,transform=inverse);planner.planning_world.add_object(obj);objects.append(obj)
    objects.append(planner.planning_world.get_object('v6 workpiece'))
    return dict(allowed_mount_names=fixture.get('robot_mount_contact_names',[]),cable_obstacles=objects,
                factory_source_sha256=factory_sha)


def generate():
    import trimesh
    folder=old.PARTS/JOB
    meta=deepcopy(json.loads((old.PARTS/'tee_full_v5'/'part.json').read_text()))
    for key in ('planning','dresspack_connector','positioner','weave'):
        meta.pop(key,None)
    cell=np.eye(4);cell[:3,:3]=np.diag([-1.,1.,-1.]);cell[:3,3]=[0,0,1.6]
    part=np.eye(4);part[:3,3]=[0,0,1.05]
    length=.04;t=.003;speed=.006
    meta.update(id=JOB,variant=0,family='tee_full_v5',source='v7 suspended robot, normally upright high T joint',
        job_mode='overhead',label_zh='倒装机械臂／立式高件完整角焊',
        cell_transform=cell.tolist(),part_cell_transform=part.tolist(),part_translation_m=[0,0,0],
        gravity_world_m_s2=[0,0,-9.81],gravity_robot_base_m_s2=[0,0,9.81],
        physical_mount='only robot inverted: rigid bolted floor portal, suspended base z1.582; workpiece upright on table-supported conductive box column',
        mounting_scope='geometric engineering study, not IIMT manufacturer approval, load rating, gantry FEA or gravity compensation validation',
        workpiece_placement='upright normal+Z; upper T plates at world z1.05, carried by a table-standing column with clamped base; not suspended from portal',
        seam_definition=dict(kind='line',start=[0,-length/2,t],end=[0,length/2,t],outward=[2**-.5,0,2**-.5]),
        seam_length_m=length,components=2,component_names=['upper horizontal landing plate','upright upper stiffener web'],
        closed_components=True,seam_scope='complete 40mm physical positive-X fillet from one free end of the upright web to the other',
        planning_support_boxes=[dict(name='high workpiece conductive box column',center=[-.09,0,.531],size=[.08,.12,1.038]),
                                dict(name='high workpiece bolted standing foot',center=[-.09,0,.006],size=[.26,.24,.012])],
        holding_contract=dict(part_cell_transform=part.tolist(),column_bounds_min=[-.13,-.06,.012],column_bounds_max=[-.05,.06,1.05],
                              base_foot_bounds_min=[-.22,-.12,0],base_foot_bounds_max=[.04,.12,.012],
                              keep_clear='positive X approach side; clamps and return contact on negative-X rear side; two actual upper plates supported, not hanging'),
        operation_semantics='suspended robot mounting; upright high horizontal T fillet, NOT overhead/4G welding position')
    meta['termination_control']=dict(deceleration_end_power_fraction=.35,deceleration_end_wfs_fraction=.4,
        rationale='coordinate end-of-travel deceleration with heat and wire ramp-down; continuous crater termination, no stationary full-power tail')
    from showcase_process_controls_v7 import proposal
    meta['process_control_v7']=proposal(JOB)
    card=meta['process_card']
    card.update(wire_diameter_mm=.9,wfs_m_min=5.0,reference_wfs_m_min=5.0,current_A_approx=135,reference_current_A=135,
        voltage_V=22,travel_m_min=.36,simulation_travel_speed_m_s=speed,
        process='Pulsed MAG / GMAW-P',transfer_mode='pulsed',
        process_scope='prescribed pulsed MAG cycle; generic135A22V operating point, not a qualified WPS',
        source_url='https://ch-delivery.lincolnelectric.com/api/public/content/3966f03d7d874608a20d73baf0795626?v=f6ebcd4e',
        source_printed_page=67,pulse_peak_current_A=290,pulse_base_current_A=55,
        pulse_duty_fraction=(135-55)/(290-55),
        pulse_scope='illustrative single-wire pulsed MAG preset; hardware synergic line and WPS require qualification',
        shielding_gas='92% Ar / 8% CO2',welding_position='upright horizontal upper T fillet, normal positive-X/+Z',
        overhead=False,robot_suspended=True,physical_plate_thickness_m=t,thickness_m=t,
        thermal_effective_thickness_m=.0045,thermal_branch_factor=1.5,
        thermal_geometry_model='V7 actual 3D mother CAD, physical3mm; legacy unfolded fallback branch factor1.5; no3D CFD',
        overhead_scope='robot mounting is inverted; workpiece and welding position are upright; unqualified generic MAG process')
    card['termination_scope']='last0.3s travel deceleration ramps power1→.35 and WFS1→.4; crater continuously ramps both to0 with final50ms burnback'
    card['transfer_frequency_Hz']=150.
    duration=length/speed+.3
    meta['schedule'].update(ignition_start_s=2.2,weld_start_s=2.35,weld_end_s=2.35+duration,
        arc_end_s=2.65+duration,retreat_start_s=3.15+duration,duration_s=5.15+duration)
    card.update(ignition_start_s=2.2,weld_start_s=2.35,weld_end_s=2.35+duration,arc_end_s=2.65+duration,weld_duration_s=duration)
    from showcase_process_controls_v7 import apply_selected_fillet_process
    meta=apply_selected_fillet_process(meta)
    pieces=[]
    for name,size,centre in [('upper horizontal landing plate',[.18,length,t],[-.03,0,t/2]),
                             ('upright upper stiffener web',[t,length,.06],[-t/2,0,t+.03])]:
        mesh=trimesh.creation.box(size);mesh.apply_translation(centre);pieces.append((name,mesh))
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'geometry.npz',**{key:value for i,(_,mesh) in enumerate(pieces)
        for key,value in [(f'v{i}',mesh.vertices.astype(np.float32)),(f'f{i}',mesh.faces.astype(np.int32))]})
    combined=trimesh.util.concatenate([m for _,m in pieces])
    combined.export(folder/'assembly.ply',encoding='ascii');combined.export(folder/'assembly.stl')
    fractions=np.linspace(0,1,101);path=[old._path_at(meta,float(u)) for u in fractions]
    np.savez_compressed(folder/'seam.npz',points=np.array([p[0] for p in path]),outward=np.array([p[1] for p in path]),s=fractions*length)
    (folder/'part.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    catalog=old.PARTS/'catalog_v6.json'
    rows=json.loads(catalog.read_text());rows=[meta if row['id']==JOB else row for row in rows]
    catalog.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
    return meta


def reachability_report():
    """Continuous-tool-roll lower bound, independent of numerical IK failure.

    The desired TCP pose defines a circle of possible wrist-centre locations
    under all torch roll angles. Distance from the shoulder to that circle
    has a closed form.  If its minimum exceeds the complete revolute-chain
    translation-length sum, this configured tabletop base is unreachable.
    """
    meta=json.loads((old.PARTS/JOB/'part.json').read_text())
    model=RobotModel();tool=np.asarray(json.loads((WELDING_CELL_ROOT / 'robot/tool_report.json').read_text())['flange_to_tcp'])
    inverse_tool=np.linalg.inv(tool);r=inverse_tool[:3,3]
    revolute=[j for j in model.joints if j['index'] is not None]
    arm_bound=float(sum(np.linalg.norm(j['origin'][:3,3]) for j in revolute[1:]))
    base=np.array([-.5,0,.018]);shoulder=base+revolute[0]['origin'][:3,3]
    samples=[]
    for work in np.linspace(35,55,9):
        normal=np.array([np.cos(np.deg2rad(work)),0,np.sin(np.deg2rad(work))])
        for travel in np.linspace(5,15,5):
            tangent=np.array([0.,1.,0.]);away=_unit(normal*np.cos(np.deg2rad(travel))-tangent*np.sin(np.deg2rad(travel)))
            z=-away;x=_unit(tangent-z*np.dot(tangent,z));y=np.cross(z,x);R=np.stack([x,y,z],axis=1)
            for along in np.linspace(-.02,.02,9):
                p=np.array([0.,along,1.053])+away*.003
                centre=p+z*r[2];d=centre-shoulder;axial=float(d@z)
                radial=float(np.linalg.norm(d-z*axial));circle_radius=float(np.linalg.norm(r[:2]))
                lower=float(np.hypot(axial,radial-circle_radius))
                samples.append(dict(work_angle_deg=float(work),travel_angle_deg=float(travel),seam_y_m=float(along),
                                    all_roll_wrist_distance_lower_bound_m=lower))
    minimum=min(s['all_roll_wrist_distance_lower_bound_m'] for s in samples)
    # Distance to a fixed roll circle is 1-Lipschitz in seam translation.
    # Subtract half the 5mm sample spacing to cover every point of the seam,
    # rather than claiming continuous coverage from a finite endpoint grid.
    continuous_seam_lower=minimum-.0025
    unreachable=continuous_seam_lower>arm_bound
    report=dict(job=JOB,comparison_base_position_m=base.tolist(),comparison_base_orientation=np.eye(3).tolist(),
        suspended_base_position_m=[.5,0,1.582],upright_part_cell_transform=meta['part_cell_transform'],
        work_angle_range_deg=[35,55],travel_angle_range_deg=[5,15],torch_roll='all real angles via analytic circle-distance minimum',
        tested_orientation_grid_count=len(samples),shoulder_to_wrist_chain_upper_bound_m=arm_bound,
        minimum_required_shoulder_to_wrist_distance_m=minimum,continuous_seam_conservative_distance_lower_bound_m=continuous_seam_lower,
        continuous_seam_covering_correction_m=.0025,unreachable_margin_m=continuous_seam_lower-arm_bound,
        configured_tabletop_base_provably_outside_conservative_reach_bound=unreachable,
        scope='configured existing tabletop base, stated work/travel angle samples (including exact production45/10deg), every torch roll and complete continuous physical seam via Lipschitz cover; does not claim every relocated/elevated upright base is impossible',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),urdf_sha256=hashlib.sha256(model.urdf.read_bytes()).hexdigest(),
        samples=samples)
    output=B/'visuals/v5/overhead_upright_reachability_v7.json';output.write_text(json.dumps(report,indent=2)+'\n')
    if not unreachable:raise RuntimeError('Configured tabletop base not excluded by analytic reach bound')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--generate-only',action='store_true');p.add_argument('--audit-only',action='store_true')
    p.add_argument('--q-only',action='store_true',help='Replan posture against exported real factory, preserving every thermal input')
    args=p.parse_args()
    if not args.audit_only and not args.q_only:generate()
    if not args.generate_only:
        if not args.audit_only:motion.plan_one(JOB,environment_builder=factory_environment,preserve_source_schedule=args.q_only)
        result=motion.audit_one(JOB)
        if result['colliding_states'] or result['rejected_arc_states']:raise SystemExit(1)
        reachability_report()
        catalog=old.PARTS/'catalog_v6.json'
        metadata=json.loads((old.PARTS/JOB/'part.json').read_text())
        rows=json.loads(catalog.read_text())
        catalog.write_text(json.dumps([metadata if row['id']==JOB else row for row in rows],indent=2,ensure_ascii=False)+'\n')
    print('UPRIGHT_HIGH_T_JOB_READY',JOB,flush=True)


if __name__=='__main__':main()
