# Release validation

Checks on the packaged source copy, 2026-11-27, using Python 3.10.12,
NumPy 1.26.4, SciPy 1.14.1, Trimesh 5.1.1 and Taichi 1.7.4:

- All 43 Python modules parse successfully.
- `generate.py --seed 20261127 --variants 1` produced ten assemblies from ten
  distinct families in a separate temporary directory. Every component passed
  the generator's closed-solid test; seam distance checks and all expected
  geometry / metadata outputs passed.
- `validate_selected_generation_v7.py` passed all five extended main jobs.
  Regenerated geometry arrays, selected process cards, process-control metadata
  and source-schedule arrays matched the included inputs, and active inputs were
  unchanged. See [the report](validation/selected_generation_equivalence.json).
- `validate_weld_pool_3d.py --arch cpu --quick` passed **16/16** independent
  numerical checks, including enthalpy inversion, latent heat, pairwise face
  balance, partial-cell heat contact, source mass/energy budgets, melt bridge
  topology, CFL behavior and manufactured diffusion refinement. See
  [the report](validation/physics_cpu_quick.json). The quick mode uses two
  refinement grids.
- `showcase_motion.py --validate` checked **15,980** reference states from all
  40 original tasks, using the source project's robot URDF through
  `WELDING_CELL_ROOT`. Joint limit, velocity limit and arc-gating violations
  were all zero. Maximum interpolated TCP error was **0.02805 mm**. This run
  checked motion consistency, not collisions. See
  [the report](validation/reference_motion.json).

These checks do not establish collision clearance in an arbitrary replacement
scene. Full GPU heat-cache generation, Blender film rendering and Isaac Sim
policy retraining were not rerun for this release. The original research's
historical results are not presented as newly measured release results.
