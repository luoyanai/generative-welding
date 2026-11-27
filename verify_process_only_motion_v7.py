"""Exact pose evidence across changes to heat/wire controls only.

Snapshot BEFORE active metadata/source changes, verify AFTER. Permits only the
two duplicated source-power/source-WFS arrays in trajectory.npz to change.
Checks all other arrays, pose-critical metadata and every exact film-clock FK
transform/contact/part pose. It does not repeat expensive unchanged collisions.
"""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
from showcase_motion_v6 import WeldTrajectoryV5,NEW_IDS


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array):
    a=np.ascontiguousarray(array)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()


def critical(metadata):
    keys=['id','family','cell_transform','part_cell_transform','part_translation_m','seam_definition',
          'seam_length_m','positioner','schedule','weave']
    result={key:metadata.get(key) for key in keys}
    result['process_pose_fields']={key:metadata['process_card'].get(key) for key in
        ['simulation_travel_speed_m_s','travel_angle_applied_deg','sim_tcp_standoff_mm']}
    return result


def state_signature(tr,times,offset):
    h=hashlib.sha256()
    for time in times:
        st=tr.sample(float(time),offset=offset)
        arrays=[st.q,st.part_transform,st.contact,st.outward,st.tangent,st.wire_tip,st.nozzle]
        arrays.extend(st.frames[name] for name in sorted(st.frames))
        for a in arrays:h.update(np.asarray(a,np.float64).tobytes())
    return h.hexdigest()


def capture():
    out=B/'visuals/v5';mapping=out/'actual_scene_audit_v7_final.frame_map.npz';data=np.load(mapping)
    fixtures=json.loads((out/'workholding_proxies.json').read_text())['fixtures'];results=[]
    for ident in NEW_IDS:
        cell=next(i for i,f in enumerate(fixtures) if f['part_id']==ident);tr=WeldTrajectoryV5(ident)
        times=data['cell_%02d_pose_time_s'%cell]
        with np.load(tr.folder/'trajectory.npz') as z:
            hashes={key:array_sha(z[key]) for key in z.files if key not in ('source_power_fraction','source_wfs_fraction')}
        results.append(dict(part=ident,cell=cell,trajectory_noncontrol_array_sha256=hashes,
            pose_critical_metadata=critical(tr.metadata),geometry_sha256=sha(tr.folder/'geometry.npz'),
            exact_film_pose_clocks=len(times),pose_clock_sha256=array_sha(times),
            rendered_FK_part_contact_sha256=state_signature(tr,times,fixtures[cell]['offset'])))
    return dict(frame_mapping_sha256=sha(mapping),results=results,
                allowed_changed_trajectory_arrays=['source_power_fraction','source_wfs_fraction'])


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--snapshot',type=Path);g.add_argument('--verify',type=Path)
    p.add_argument('--output',type=Path,default=B/'visuals/v5/process_only_motion_equivalence_v7.json')
    a=p.parse_args();current=capture()
    if a.snapshot:
        a.snapshot.parent.mkdir(parents=True,exist_ok=True);a.snapshot.write_text(json.dumps(current,indent=2)+'\n')
        print('PROCESS_MOTION_SNAPSHOT',a.snapshot,flush=True);return
    before=json.loads(a.verify.read_text());same=before==current
    report=dict(all_motion_geometry_clocks_bit_identical=same,snapshot_file=str(a.verify),snapshot_sha256=sha(a.verify),
        current=current,source_sha256=sha(Path(__file__)),
        current_input_sha256={ident:{name:sha(B/'parts_v5'/ident/name) for name in
            ('trajectory.npz','part.json','geometry.npz','seam.npz','source_schedule.npz')} for ident in NEW_IDS},
        selected_process_registry_sha256=sha(B/'parts_v5/selected_fillet_processes_v7.json') if (B/'parts_v5/selected_fillet_processes_v7.json').exists() else None,
        scope='All5hero q/time and other non-source arrays, geometry, pose-critical metadata, and actual film-clock rendered FK/part/contact transforms unchanged; energy/wire controls may change without invalidating mechanical collision evidence')
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('PROCESS_ONLY_MOTION_EQUIVALENCE',same,a.output,flush=True)
    if not same:raise SystemExit(1)


if __name__=='__main__':main()
