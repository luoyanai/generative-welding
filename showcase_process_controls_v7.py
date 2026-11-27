"""Reviewable speed-linked heat/wire envelopes; default preview is read-only.

Preview: venv/bin/python generative_welding/showcase_process_controls_v7.py
The caller must use the SAME envelope for the displayed motion state and the
thermal source schedule. All pose/progress/phase clocks remain unchanged.
Publishing requires the explicit --activate option and creates input backups.
"""
from copy import deepcopy
from pathlib import Path
import argparse,hashlib,json,sys
from datetime import datetime,timezone
import shutil
import numpy as np

B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
from showcase_motion_v5 import ease
from thermal_process_v5 import MAGProcess

SELECTED_FILLET_PRESETS=B/'parts_v5'/'selected_fillet_processes_v7.json'


def apply_selected_fillet_process(metadata,presets=None):
    """Generation-only overlay of the explicitly published numerical recipes.

    Kinematics, workpiece geometry, weaving, speed and phase clocks are supplied
    by the generator. This registry stores selected process inputs, not poses.
    Runtime trajectories still load their own immutable part.json as before.
    """
    if presets is None:
        if not SELECTED_FILLET_PRESETS.exists():return metadata
        rows=json.loads(SELECTED_FILLET_PRESETS.read_text())['presets']
    else:rows=presets
    if metadata['id'] not in rows:return metadata
    selected=rows[metadata['id']]
    generated=metadata['process_card']
    preserve=['simulation_travel_speed_m_s','travel_m_min','sim_tcp_standoff_mm','travel_angle_applied_deg',
              'ignition_start_s','weld_start_s','weld_end_s','arc_end_s','weld_duration_s']
    card=deepcopy(selected['process_card'])
    card.update({key:generated[key] for key in preserve if key in generated})
    metadata['process_card']=card
    metadata['process_control_v7']=deepcopy(selected['process_control_v7'])
    if 'termination_control' in metadata:
        metadata['termination_control'].update(
            deceleration_end_power_fraction=metadata['process_control_v7']['end_power_floor'],
            deceleration_end_wfs_fraction=metadata['process_control_v7']['end_feed_floor'])
    return metadata


def proposal(part_id):
    """Candidate controls, requiring a new heat/fusion validation before use."""
    return dict(version=1,end_feed_floor=.02,end_power_floor=.45 if part_id in ('curved_short_v5','pipe_small_v5') else .20,end_power_speed_exponent=.65,
        acceleration_feed_follow=part_id=='butt_short_v5',acceleration_feed_floor=.10,
        ignition_feed_start=.25,ignition_feed_end=.10,
        ignition_power_start=1.0 if part_id in ('curved_short_v5','pipe_small_v5') else None,
        scope='prescribed programmable process envelope; not a qualified hardware synergic line or WPS')


def selected_butt_card(card):
    """The explicitly selected butt_pulse_3p2 numerical operating point."""
    result=deepcopy(card)
    result.update(wire_diameter_mm=.9,wfs_m_min=3.8,reference_wfs_m_min=5.7,reference_current_A=160.,
        current_A_approx=160.*(3.8/5.7)**.70,voltage_V=24.,process='Pulsed MAG / GMAW-P',
        transfer_mode='pulsed',transfer_frequency_Hz=110.,shielding_gas='92% Ar / 8% CO2',
        pulse_peak_current_A=320.,pulse_base_current_A=60.,pulse_duty_fraction=.3461538,
        metal_retention=.98,gaussian_heat_source_sigma_m=[.003,.0032,.001],
        heat_source_scope='Prescribed broad shallow Gaussian footprint; not fitted to a measured arc profile or qualified WPS',
        process_selection_note='Selected butt_pulse_3p2 numerical candidate; actual current is WFS-coupled from160Aat5.7m/min, not an independent160A command',
        pulse_scope='prescribed single-pulse simulation waveform; source reference does not qualify these pulsed settings',
        thermal_geometry_model='V7 actual3D mother CAD, physical3mm; legacy2D fallback thickness3mm; no liquid-flow CFD')
    return result


def fractions(metadata,time,state,config):
    """Return only power and WFS controls; does not change any motion field."""
    p=float(state['power_fraction']);w=float(state['wfs_fraction'])
    schedule=metadata['schedule'];clock=float(state['clock']);phase=state['phase']
    ramp=float(schedule['speed_ramp_s']);nominal=metadata['process_card']['simulation_travel_speed_m_s']
    ratio=float(np.clip(state['surface_speed']/nominal,0,1))
    blend=lambda x:float(np.clip(ease(x),0,1))
    if phase=='ignition':
        u=blend((clock-schedule['ignition_start_s'])/(schedule['weld_start_s']-schedule['ignition_start_s']))
        if config.get('ignition_power_start') is not None:
            start=config['ignition_power_start'];p=start+(1-start)*u
        if config.get('acceleration_feed_follow'):
            w=config['ignition_feed_start']+(config['ignition_feed_end']-config['ignition_feed_start'])*u
    elif phase=='welding':
        if config.get('acceleration_feed_follow') and clock<schedule['weld_start_s']+ramp:
            floor=config['acceleration_feed_floor'];w=floor+(1-floor)*ratio
        if clock>=schedule['weld_end_s']-ramp:
            w=config['end_feed_floor']+(1-config['end_feed_floor'])*ratio
            p=config['end_power_floor']+(1-config['end_power_floor'])*ratio**config['end_power_speed_exponent']
    elif phase=='crater':
        u=blend((clock-schedule['weld_end_s'])/(schedule['arc_end_s']-schedule['weld_end_s']))
        p=config['end_power_floor']*(1-u)
        w=config['end_feed_floor']*(1-u)*float(np.clip((schedule['arc_end_s']-clock)/schedule.get('burnback_duration_s',.05),0,1))
    # Optional explicit current-amplitude hot start.  At prescribed constant V,
    # this same multiplier scales solver VI, displayed current and arc light.
    # It expires before cruise and adds no wire, path or program time.
    hot_duration=float(config.get('hot_start_duration_s',0.))
    if hot_duration>0 and phase in ('ignition','welding'):
        hot_u=(clock-schedule['ignition_start_s'])/hot_duration
        if 0<=hot_u<1:
            p=max(p,1+(float(config.get('hot_start_power_fraction',1.))-1)*(1-blend(hot_u)))
    return float(np.clip(p,0,float(config.get('maximum_power_fraction',1.)))),float(np.clip(w,0,1))


def controlled_state(metadata,time,config):
    from showcase_motion_v6 import program_state
    state=program_state(metadata,time)
    state['power_fraction'],state['wfs_fraction']=fractions(metadata,time,state,config)
    return state


def preview(part_id,output):
    from showcase_motion_v6 import program_state
    folder=B/'parts_v5'/part_id;meta=json.loads((folder/'part.json').read_text());config=proposal(part_id)
    files=['part.json','source_schedule.npz','trajectory.npz','geometry.npz']
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    hashes={name:sha(folder/name) for name in files}
    before=dict(np.load(folder/'source_schedule.npz'));after={key:value.copy() for key,value in before.items()}
    states=[controlled_state(meta,float(t),config) for t in before['time_s']]
    after['power_fraction']=np.array([s['power_fraction'] for s in states]);after['wfs_fraction']=np.array([s['wfs_fraction'] for s in states])
    process=MAGProcess(meta['process_card']);t=before['time_s'];schedule=meta['schedule']
    def volume(profile,lo,hi):
        inside=(t>=lo)&(t<=hi)
        return float(np.trapz(profile[inside],t[inside])*process.volume_rate*1e9)
    comparison={}
    for label,lo,hi in [('ignition',schedule['ignition_start_s'],schedule['weld_start_s']),
                        ('acceleration',schedule['weld_start_s'],schedule['weld_start_s']+schedule['speed_ramp_s']),
                        ('deceleration',schedule['weld_end_s']-schedule['speed_ramp_s'],schedule['weld_end_s']),
                        ('crater',schedule['weld_end_s'],schedule['arc_end_s']),('total',t[0],t[-1])]:
        comparison[label]=dict(current_wire_volume_mm3=volume(before['wfs_fraction'],lo,hi),candidate_wire_volume_mm3=volume(after['wfs_fraction'],lo,hi))
    boundaries=[]
    for at in [schedule['weld_start_s'],schedule['weld_start_s']+schedule['speed_ramp_s'],schedule['weld_end_s'],schedule['arc_end_s']]:
        left=controlled_state(meta,at-1e-8,config);right=controlled_state(meta,at,config)
        boundaries.append(dict(time_s=at,power_jump=right['power_fraction']-left['power_fraction'],wfs_jump=right['wfs_fraction']-left['wfs_fraction']))
    if max(abs(x[k]) for x in boundaries for k in ('power_jump','wfs_jump'))>1e-6:raise RuntimeError('Discontinuous proposed process envelope')
    for key in ('time_s','progress','across_m'):
        if key in before and not np.array_equal(before[key],after[key]):raise RuntimeError('Candidate changed a motion clock/path')
    destination=output/part_id;destination.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination/'source_schedule.npz',**after)
    card=deepcopy(meta);card['process_control_v7']=config
    (destination/'part.json').write_text(json.dumps(card,indent=2,ensure_ascii=False)+'\n')
    report=dict(part=part_id,proposal=config,volume_comparison=comparison,boundary_continuity=boundaries,
        unchanged_active_input_sha256=hashes,active_inputs_not_modified=all(sha(folder/name)==h for name,h in hashes.items()),
        nominal_speed_m_s=process.travel_speed,nominal_current_A=process.current,
        candidate_only=True,requires='full3D heat/phase and endpoint fusion validation; no geometry flattening or unreported mass removal')
    (destination/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PROCESS_CONTROL_PREVIEW',part_id,json.dumps(comparison),flush=True)
    return report


def activate(part_id,config=None):
    """Explicit activation only: metadata + thermal ledger + duplicate arrays.

    Caller must run new thermal validation. No IK, q, time, geometry or source
    progress is changed. Original files are retained in a timestamped backup.
    """
    from showcase_motion_v6 import program_state
    folder=B/'parts_v5'/part_id;meta=json.loads((folder/'part.json').read_text())
    chosen=deepcopy(config if config is not None else proposal(part_id))
    schedule={k:v.copy() for k,v in np.load(folder/'source_schedule.npz').items()}
    trajectory={k:v.copy() for k,v in np.load(folder/'trajectory.npz').items()}
    motion={k:v.copy() for k,v in trajectory.items() if k not in ('source_power_fraction','source_wfs_fraction')}
    meta['process_control_v7']=chosen
    states=[program_state(meta,float(t)) for t in schedule['time_s']]
    if not np.array_equal(schedule['progress'],np.asarray([s['progress'] for s in states])):
        raise RuntimeError('Control activation would change source progress')
    schedule['power_fraction']=np.asarray([s['power_fraction'] for s in states])
    schedule['wfs_fraction']=np.asarray([s['wfs_fraction'] for s in states])
    trajectory['source_power_fraction']=schedule['power_fraction'].copy()
    trajectory['source_wfs_fraction']=schedule['wfs_fraction'].copy()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    backup=B/'visuals/v5/backups'/('process_controls_'+stamp)/part_id;backup.mkdir(parents=True)
    for name in ('part.json','source_schedule.npz','trajectory.npz'):shutil.copy2(folder/name,backup/name)
    (folder/'part.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    np.savez_compressed(folder/'source_schedule.npz',**schedule)
    np.savez_compressed(folder/'trajectory.npz',**trajectory)
    with np.load(folder/'trajectory.npz') as check:
        if any(not np.array_equal(check[k],v) for k,v in motion.items()):raise RuntimeError('A non-source trajectory array changed')
    catalog=B/'parts_v5/catalog_v6.json'
    rows=json.loads(catalog.read_text());catalog.write_text(json.dumps([meta if row['id']==part_id else row for row in rows],indent=2,ensure_ascii=False)+'\n')
    print('PROCESS_CONTROL_ACTIVATED',part_id,'backup',backup,flush=True)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parts',nargs='+',default=['butt_short_v5','tee_weave_v5','curved_short_v5','overhead_v5','pipe_small_v5'])
    p.add_argument('--output',type=Path,default=B/'visuals/v5/process_control_candidates_v7')
    p.add_argument('--activate',action='store_true',help='Explicitly publish only the chosen process envelope; requires new heat validation')
    args=p.parse_args()
    for part in args.parts:
        activate(part) if args.activate else preview(part,args.output)


if __name__=='__main__':main()
