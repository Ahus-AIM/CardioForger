# Model and limitations

## What is simulated

- **Anatomy.** The default heart is a mesh derived from a CT scan (case 250): four chambers, great vessels,
  coronary arteries and epicardial fat, with 70,062 nodes and 296,034 tetrahedra in the prepared mechanics
  mesh. The whole-model command builds the rest around it (aortic wall, pericardial sac, valves). The named
  reference heart is the *Four-Chamber Human Heart Model* of Gerach et al.
  ([Zenodo 10526554](https://doi.org/10.5281/zenodo.10526554)), remodeled with a thin interatrial septum, an aortic root, a pulmonary
  trunk and rebuilt valve rings (35,039 nodes and 133,414 tetrahedra).
- **Electrophysiology.** Monodomain propagation on a finer mesh with O'Hara-Rudy ventricular and
  Courtemanche atrial cell models, a His-Purkinje cable network and an AV node. A 12-lead ECG is computed
  from the electrical state.
- **Mechanics.** Finite-element muscle with active tension from the cell models, solved implicitly with
  a Newton method and a GPU Krylov solver. Pericardial contact acts on the epicardium.
- **Circulation.** A closed-loop lumped model supplies chamber pressures.
- **Valves.** Four leaflet shell models (aortic, mitral, pulmonary, tricuspid) with contact and chordae.
- **Flow.** A coarse chamber flow runs with the beat. Afterwards a 3D flow is computed on the saved
  motion, with moving walls and leaflets.

The mechanics, circulation and cell-model settings derive from
[CardioMechanics](https://github.com/KIT-IBT/CardioMechanics)
([Gerach et al. 2021](https://doi.org/10.3390/math9111247)). GPU calculations use 32-bit floats where they match a 64-bit reference.

## Limitations

- Not validated for clinical use. A beat started from rest is a transient, and beats are not exactly
  periodic.
- The 3D flow does not act back on the walls or leaflets, and it leaks through closed valves.
- Mitral leaflets can intersect.
- The linear solve of the aortic-wall calibration is fragile at high wall stiffness: a trial point of the
  stiffness ladder may not converge and is then reported as not converged, without effect on the result.
- AV-node parameters and ECG electrode positions are illustrative. The model is not fitted to a patient.
- The two items below were measured on the reference heart only; they have not been measured for the
  default heart.
- 11,200 muscle cells take their starting shape as their resting shape and develop about 12 % less peak
  tension. Whole-heart quantities are usable; strain or tension of single cells or small patches is not.
- Right-ventricular pressure dips to about -8 mmHg, and left and right net output differ by up to about
  7 % in some scenarios.
- Imaging protocols and materials marked illustrative are not scanner calibrations.

## Tests

`uv run pytest` runs on a CPU alone; tests of CUDA code are skipped then. On a machine with one RTX 5090 and `ECHO_VALVE_CUDA_TESTS=1`, the suite gave 8037 passed, 214 skipped and
1 failed (`test_valve_midpoint.py::test_cuda_midpoint_graph_matches_eager_and_preserves_original_tricuspid_inputs`, a difference of 3e-16
between a CUDA graph and eager execution, which is also seen in the code this release was exported from). Of the skips, 180 need reference fixtures that are not
shipped (output of the C++ original and the cell models, enabled by an environment variable that names your own copy), 16 need a second
card, 15 need `pymeshlab`, `tetgen` or `mmgpy`, and 3 depend on a synthetic heart. Without a card, CUDA tests are skipped as well.

On a machine without a display, run the tests as `xvfb-run -a uv run pytest -q`: the viewer tests draw with VTK, which crashes
without one.
