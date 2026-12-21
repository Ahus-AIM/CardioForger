# Chest mesh around the default heart

One surface mesh with 106 labels (organs, bones, lungs, muscle, fat and the heart) from a CT of the CADS
dataset (subject s0011), with the default heart placed in it and tube models of the great vessels.

| File | Content |
| --- | --- |
| `chest-mesh.npz.xz` | The packed mesh |
| `manifest.json` | Label names, coordinate frames, CT grid and checksums |

```bash
uv run python scripts/chest_mesh.py unpack     # writes data/chest-s0011, needs data/main-root12
```

This writes `chest-mesh.npz` (vertices in the CT and heart frames, triangles, labels), `vessel_mesh.npz`
and `placement.json`.

## Limits

- Geometry only, static.
- The organs next to the heart were moved to fit the simulated heart.

## Attribution

Derived from the CADS dataset, subset `0037_totalsegmentator` (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Cite CADS (Xu et al.,
https://github.com/murong-xu/CADS) and TotalSegmentator (Wasserthal et al.,
https://doi.org/10.1148/ryai.230024). Changes: organ labels repainted around the simulated heart,
surface extraction, smoothing and simplification, vessel tubes, rigid placement in the heart frame.
The heart surfaces follow the bundled heart model (Zenodo 10526554, CC BY-NC 4.0; see `../licenses`).
