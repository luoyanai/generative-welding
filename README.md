# Generating workpieces and their welding processes

Code for the research project on [Yan Luo's website](https://luoyanai.github.io/#projects).
The repository generates parametric plate assemblies and pipe-to-plate joints
together with seam geometry and simulation process cards. It also contains the
trajectory-planning, policy-training, thermal-model and visualization code used
to study the resulting tasks.

This is engineering-grammar procedural generation, not a learned text-to-3D
model. The Blender film replays reference trajectories; the separate Isaac Sim
entry point runs policy optimization and physical rollouts.

## What is included

| Area | Entry points / data |
| --- | --- |
| Ten workpiece families, dimensions, solid components and primary seams | `generate.py`, `parts/`, `catalog.json` |
| Simulation process cards and attributed reference parameters | `process_cards.csv`, `process_library/` |
| Collision-sampled robot planning | `plan_catalog.py`, `add_grid_fixture.py`, `enrich_catalog.py` |
| USD export and imitation learning plus residual PPO | `export_assets.py`, `prepare_physics_asset.py`, `train_isaac.py`, `control.py` |
| Complete approach / preflow / welding / crater / postflow / retreat programs | `showcase_motion_v5.py`, `showcase_motion_v6.py`, `parts_v5/` |
| Three-dimensional enthalpy, melting, deposition and solidification | `weld_pool_3d.py`, `weld_volume_geometry.py`, `validate_weld_pool_3d.py` |
| Capillary surface approximation and pipe-interface reconstruction | `capillary_fusion_v7.py`, `build_closed_pipe_surface_v8.py` |
| Sixteen-station Blender visualization | `render_training_showcase_v5.py`, `showcase_factory_v5.py` |

The release includes 40 original generated tasks and 22 extended job inputs,
including their compact geometry, seams, reference joint trajectories and
available source schedules. Large thermal caches, training checkpoints, movies,
rendered frames, environment installations and editing intermediates are omitted.
Numerical suffixes are retained because the current code imports earlier model
components; they are not separate installation packages.

## Generate new workpieces

The standalone generator needs Python 3.10 and no simulator, GPU or robot CAD.
From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate.py --seed 20261029 --variants 4 --output candidate_bank
```

This writes 40 assemblies across ten families. Each task contains
`assembly.stl`, `assembly.ply`, `geometry.npz`, `seam.npz` and `part.json`;
the output directory also receives `catalog.json`. The generator checks closed
component meshes and seam proximity. `--variants 20` generates 200 dimensional
variants; it does not create additional topology families. New outputs have not
yet passed robot reachability or collision screening.

Use a separate output directory when exploring candidates. Omitting `--output`
regenerates the checked-in `parts/` and catalog, replacing the supplied inputs.

## Robot planning, USD export and Isaac Sim training

These optional stages use the robot/torch assets and helper modules from
[welding-cell-reconstruction](https://github.com/luoyanai/welding-cell-reconstruction).
Set `WELDING_CELL_ROOT` to the prepared directory containing `robot/`, `demo/`,
`iimt_kinematics.py` and `workcell_visuals.py`. The default assumes both
repositories are siblings and this directory is `welding-cell-reconstruction/welding7`.
Follow that repository's asset preparation instructions first.

```bash
export WELDING_CELL_ROOT=/path/to/welding-cell-reconstruction/welding7
python -m pip install -r requirements-planning.txt
# Replan the repository's parts/ catalog; modifies local task metadata.
python add_grid_fixture.py
python plan_catalog.py --workers 4
python enrich_catalog.py
```

Use the Python environment supplied with **Isaac Sim 4.0** for the following
commands; it must provide `isaacsim`, `omni.isaac.*`, `pxr`, PyTorch, NumPy,
SciPy, Pillow, ImageIO and ImageIO-FFmpeg. Isaac Sim is installed separately and
is not a dependency of the standalone generator.

```bash
python export_assets.py
python prepare_physics_asset.py
python train_isaac.py --bc 32 --ppo 48 --output training_release
# Add --gui for a visible simulation, or --record to record physical rollouts.
python validate_rollouts.py
```

The last command expects `training_release/evaluation_traces.npz` from the
training command. The saved reference tasks use 30 training and 10 held-out
dimensional variants from the same ten families. The policy learns incremental
joint corrections with teacher regularization. Included trajectories are
reference plans, not learned policy weights. No new GPU training result is
claimed by this release.

## Thermal model and numerical checks

The heat model uses prescribed electrical and mass-source schedules, finite
volume heat transfer, an enthalpy / latent-heat phase transition, and fractional
material occupancy on the supplied CAD geometry. It does not solve full liquid
flow, arc plasma, MHD or metallurgical evolution. The visual surface relaxation
is a quasi-static capillary approximation.

```bash
python -m pip install -r requirements-thermal-v7.txt
python validate_weld_pool_3d.py --arch cpu --quick
# Requires an NVIDIA GPU supported by Taichi/CUDA; builds five full caches.
python build_thermal_3d_v7.py
# Or build one short input directly (also requires CUDA).
python weld_pool_3d.py butt_short_v5 --cool 5
python build_closed_pipe_surface_v8.py
python bind_closed_pipe_surface_v8.py
```

The five main jobs are `butt_short_v5`, `tee_weave_v5`, `curved_short_v5`,
`overhead_v5` and `pipe_small_v5`. Their process schedules and geometry are
included. A full cache build is substantially more expensive than the CPU
microcase validation. The older reduced thermal model compiles its included
C++ kernel with `g++` when used.

## Render the training hall

Install Blender 5 and FFmpeg separately. Prepare the robot assets as above;
the base renderer uses NumPy from Blender's Python. Install a Noto CJK font for
Chinese workshop signage. The renderer builds materials procedurally, with an
optional CC0 texture described in `THIRD_PARTY_NOTICES.md`.

```bash
blender --factory-startup -b --python render_training_showcase_v5.py -- \
  --device CPU --time 5 --width 640 --height 360 --samples 8 \
  --output visuals/preview
```

After generating the thermal caches, omit `--time` and add `--require-3d`
for the complete thermally driven film. `--device OPTIX` selects an NVIDIA
rendering backend. Preview rendering without `--require-3d` can use the reduced
thermal fallback and should not be presented as a run of the full 3D solver.

## Scope and provenance

Original local research sources have been preserved in a release copy; sibling
robot paths are now configurable and machine-local photograph paths are removed.
The original project directory is untouched. See `VALIDATION.md` for checks run
on this packaged copy, and `THIRD_PARTY_NOTICES.md` for attribution and licensing.

Process cards are simulation references, not qualified WPSs. The generic steel
parameters, torch TCP inferred from CAD, sampled collision checks and numerical
verification do not constitute experimental validation or continuous collision
proof. The 90-degree pipe sectors in the first catalog are distinct from the
complete positioner-assisted ring programs in `parts_v5/`.
