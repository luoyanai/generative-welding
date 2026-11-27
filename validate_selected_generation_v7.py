"""Regenerate only CAD/metadata in isolation; compare selected published inputs.

No IK, active geometry, trajectories or thermal caches are written.  This checks
that both the generic job generator and dedicated upright-high generator retain
the explicitly selected cards, controls, actual CAD and physical clocks.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,shutil,sys
import numpy as np
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
import showcase_motion_v5 as old
import showcase_motion_v6 as current
from verify_process_only_motion_v7 import array_sha,critical

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original=current.PARTS
    before={part:{name:sha(original/part/name) for name in ('part.json','geometry.npz','seam.npz','trajectory.npz','source_schedule.npz')}
            for part in current.NEW_IDS}
    results=[]
    with TemporaryDirectory(prefix='weld-selected-generation-',dir='/tmp') as temporary:
        isolated=Path(temporary)
        # Read-only templates need metadata only. Generated CAD stays isolated.
        for metadata in original.glob('*/part.json'):
            target=isolated/metadata.parent.name;target.mkdir();shutil.copy2(metadata,target/metadata.name)
        shutil.copy2(original/'catalog_v6.json',isolated/'catalog_v6.json')
        old.PARTS=isolated;current.PARTS=isolated
        try:generated=current.generate_new_jobs()
        finally:old.PARTS=original;current.PARTS=original
        for metadata in generated:
            part=metadata['id'];published=json.loads((original/part/'part.json').read_text())
            require=dict(pose_critical_metadata_identical=critical(metadata)==critical(published),
                         process_card_identical=metadata['process_card']==published['process_card'],
                         process_controls_identical=metadata['process_control_v7']==published['process_control_v7'])
            arrays={}
            for name in ('geometry.npz','seam.npz'):
                with np.load(original/part/name) as a,np.load(isolated/part/name) as b:
                    same=set(a.files)==set(b.files) and all(np.array_equal(a[key],b[key]) for key in a.files)
                arrays[name]=same
            schedule=np.load(original/part/'source_schedule.npz')
            states=[current.program_state(metadata,float(time)) for time in schedule['time_s']]
            require.update(arrays)
            require.update({key+'_identical':np.array_equal(schedule[key],[state[key] for state in states])
                            for key in ('progress','power_fraction','wfs_fraction')})
            results.append(dict(part=part,passed=all(require.values()),checks=require))
    untouched=all(sha(original/part/name)==digest for part,files in before.items() for name,digest in files.items())
    output=B/'visuals/v5/selected_generation_equivalence_v7.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(passed=untouched and all(row['passed'] for row in results),
        no_active_input_mutation=untouched,results=results,
        source_sha256={name:sha(B/name) for name in ('showcase_motion_v6.py','replan_overhead_upright_v7.py','showcase_process_controls_v7.py')},
        selected_registry_sha256=sha(original/'selected_fillet_processes_v7.json'))
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('SELECTED_GENERATION_EQUIVALENCE',report['passed'],output,flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
