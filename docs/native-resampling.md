# Portable native geometry and normalization

Checked 2026-11-30 UTC. `unibrain_agent/native_resampling.py` contains the two
numeric functions used by the current cohort preparation: `plan_grid` and
`normalize_native`. It depends only on NumPy and the Python standard library.
The retained preparation source SHA256 is
`df02dac60a5724cd50c20d6e9985f4651a0612f27d75fefafcf9f5657753ae7e`.
Existing images, dataset versions and training releases are unchanged.

`plan_grid` uses positive masked native intensity to determine the world-space
foreground bounds. The default brain bounding-box center, 96-cubed output,
2 mm base spacing, 0.05 mm spacing increments and fit behavior match the current
delivery. It enlarges the field of view when necessary rather than dropping
foreground centers. A caller must supply the correct physical affine in mm and
an anatomically aligned mask. Geometry coverage does not establish registration.

`normalize_native` computes the native 1st and 99th percentiles over all voxels,
clips float32 intensities and applies min-max normalization before interpolation.
The new module explicitly rejects nonfinite or non-3D normalization inputs.
Clipping thresholds and the denominator explicitly retain the existing float32
rounding. This prevents NumPy 2 scalar promotion from changing the output to
float64. Verified valid input results match the NumPy 1 preparation code. The model input remains the full-head image;
the mask is used only to plan the output grid.

```python
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from unibrain_agent.native_resampling import normalize_native, plan_grid

geometry = plan_grid(np.where(brain_mask, native_image, 0), source_affine)
normalized, normalization = normalize_native(native_image)
grid = (tuple(geometry['target_shape']), np.array(geometry['target_affine']))
image96 = resample_from_to(nib.Nifti1Image(normalized, source_affine), grid, order=1)
```

Intensity interpolation is linear. Already aligned label images require nearest
neighbor interpolation and their own class vocabulary and validity checks.
The functions perform no tissue remapping, registration, AAL generation, source
selection, fold construction or training approval. The cohort-specific native
builders and transformation assets must still be retained when migrating a
rebuild workflow; this module is not a complete replacement for those builders.

## Verification

The [compatibility record](status/2026-11-30-native-resampling-compatibility.json)
compares the port with the retained source on 64 deterministic synthetic cases,
including rotated, reflected and anisotropic affines and expanded output grids.
It also compares one real aligned HBN reference-image/brain-mask pair. Geometry
dictionaries and normalized arrays were identical. Both real-case resampling
paths produced the same float32 96-cubed intensity array, including the byte hash.
That pair was used only for numerical verification, not to select or approve an
HBN input version. No source image or training gate changed.

The [NumPy compatibility record](status/2026-11-30-native-numpy-compatibility.json)
rechecks the corrected module against the retained preparation source on 64
synthetic cases and the same real pair. Another 24 deterministic cases produce
identical normalized bytes, metadata and geometry under NumPy 1.26.4 and 2.2.6.
The cases include very small and large intensity scales. CI now runs the native
core tests with both versions; this does not certify other dependencies on NumPy 2.

Commit `8180c4f` passed all five [Core checks jobs](https://github.com/soz223/UniBrain-Agent/actions/runs/46336282813):
the two NumPy-specific jobs and complete suites on Linux Python 3.10, Linux
Python 3.12 and Windows Python 3.12. Frontend publication also succeeded.

Six independent unit tests check world-coordinate coverage, refusal to crop a
fixed field of view, the two centering contracts, native intensity clipping and
invalid inputs, and legacy float32 bytes across intensity scales. Whole-cohort and annotation-transform equivalence are outside
this verification scope.
