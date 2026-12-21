# Lung vessel tree around the default heart

Center lines with radii of the pulmonary arteries and veins, in the CT frame (mm) of
[chest-s0011](../chest-s0011/README.md). The thick vessels are stored; the thin branches are regrown on
unpacking.

| File | Content |
| --- | --- |
| `lung-vessels.npz.xz` | The stored tree (700 nodes, 1.5 m) |
| `manifest.json` | CT grid, attachments to the chest mesh, growth settings and checksums |

```bash
uv run python scripts/lung_vessels.py unpack   # writes data/lung-vessels-s0011
```

This writes `lung-vessels.npz` with `points`, `radius`, `parent`, `cls` (0 artery, 1 vein) and `origin`
(0 chest-mesh tube, 1 extracted from the CT, 2 grown).

## Limits

- Geometry only, static.
- The CT has no artery or vein labels: the class of each vessel is plausible, not the patient's.
- Radii are not validated.
- The first centimeters of each pulmonary vein follow the simulated heart, not the CT.

## Attribution

Derived from the CADS dataset, subset `0037_totalsegmentator` (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Cite CADS (Xu et al., https://github.com/murong-xu/CADS)
and TotalSegmentator (Wasserthal et al., https://doi.org/10.1148/ryai.230024). Changes: vessel
detection and center-line tracking in the lungs, pulmonary-vein paths, radius estimation, artery and
vein assignment, growth of the thin branches.
