# Third-party materials and source provenance

This repository is a curated release of Yan Luo's `generative_welding`
research code. No new blanket software license is assigned by this packaging
step. No project license was present in the source directory; contact the author
for reuse terms. This notice does not replace the licenses of dependencies.

- NumPy, SciPy, Trimesh, Pillow, MPlib, PyTorch, Taichi, OpenUSD, Blender and
  NVIDIA Isaac Sim are external dependencies, not vendored here. Obtain them
  under their respective upstream licenses and installation terms.
- Robot geometry, torch geometry and robot-specific helpers are supplied by the
  separate [welding cell reconstruction repository](https://github.com/luoyanai/welding-cell-reconstruction).
  This release does not redistribute robot CAD, original workshop photographs,
  private real-world footage or trained policy weights.
- `generate.py` records four simulation reference settings from the
  [Lincoln Electric Gas Metal Arc Welding Guide](https://ch-delivery.lincolnelectric.com/api/public/content/3966f03d7d874608a20d73baf0795626?v=f6ebcd4e),
  printed page 67, and links to
  [Miller's torch-angle guidance](https://www.millerwelds.com/en-us/resources/knowledge-hub/mig-welding/how-to/mig-welding-tips-and-techniques-for-beginners).
  `process_library/` preserves the original structured numerical references and
  their per-record source attribution (Lincoln Electric, Fronius and TWI).
  Manufacturer manuals and paid standards are not bundled. Their copyrights,
  trademarks and any reuse terms remain with their respective owners.
- Optional Poly Haven textures used in the original visualization are omitted.
  The included renderer supports a procedural-material fallback when the
  optional texture is absent. The original reference is
  [rusty_metal_sheet](https://polyhaven.com/a/rusty_metal_sheet), distributed by
  Poly Haven under CC0.

The included assembly meshes, seam samples and process schedules are generated
research inputs. Reference parameter tables are not qualified welding procedure
specifications, and these programs do not establish real-world weld quality.
