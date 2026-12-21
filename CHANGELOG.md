# CHANGELOG

<!-- version list -->

## v0.1.0 (2026-12-21)

- First public release: GPU whole-heart simulation, the beat record and synthetic CT, MR and ultrasound.
- The default heart is the CT-derived case 250 mesh, run by the whole-model command (preparation, aortic
  wall, pericardial sac, valves, three beats and 3D flow replay). The heart of Gerach et al. (Zenodo
  10526554) is the named reference heart.
- Ships `bootstrap/ct250-mesh` with its licence and attribution statements.
- Heart in the chest: `bootstrap/chest-imaging-s0011` and `fit-recipes-v1` with `cardioforger fit-anatomy`
  place either heart in a CT-derived chest; `scripts/heart_in_chest.py` runs the fit and an ultrasound, CT
  and MR image, `scripts/echo_plane_maps.py` the plane maps and B-mode cine of the echo views.
- Ultrasound: plane renderer with a differentiable fixed view.
- Drifting: shared core (drifting loss, AdamMuon optimizer, wide generator, resumable fit loop) with an
  ultrasound and an MR replay; `scripts/drift_check.py` fits each scanner toward a simulated target with
  known settings; see `docs/drifting.md`.
- Data and environment variables are named `CARDIOFORGER_*`; the command is `cardioforger`.
