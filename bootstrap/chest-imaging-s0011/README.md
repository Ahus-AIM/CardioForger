# Chest for imaging: s0011

Everything the renderers need to image a simulated heart inside a chest (lungs, ribs, sternum, great
vessels, mediastinal fat) in CT, MR and ultrasound. The pack holds derived arrays and tables only. It
contains no CT image.

| Part | Content |
| --- | --- |
| `payload/asset/` | The chest asset that `cardioforger fit-anatomy` reads: obstacles, vessel graph and bodies, the chest's own heart surfaces, landmarks, class table, probe windows and the ultrasound inputs (rib and sternum points, air-depth lattice) |
| `payload/field/` | The label field of the chest on a 1.5 mm grid |
| `payload/interior/` | Structure of the chest interior for CT and MR |
| `manifest.json` | Version, sha256 of every file, attribution |

```bash
uv run python scripts/chest_inputs.py unpack --chest s0011   # writes data/chest-imaging-s0011 (1.4 GiB, about 10 s)
uv run python scripts/chest_inputs.py verify --chest s0011   # checks every file against the manifest
```

[Imaging](../../docs/imaging.md#heart-in-the-chest) shows how to place a simulated heart in this chest
and render it.

## Limits

- One chest. It is scaled to the simulated heart (0.80 to 1.20), not the heart to the chest.
- Static: no breathing, and the chest does not follow the heart motion beyond the pericardial sac.
- Tissue properties are assumed priors per tissue class, not measurements of this subject.

## Attribution

Derived from the CADS dataset, subset `0037_totalsegmentator` (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). Cite CADS (Xu et al.,
https://github.com/murong-xu/CADS) and TotalSegmentator (Wasserthal et al.,
https://doi.org/10.1148/ryai.230024). Changes: label fields resampled and repainted, vessel graphs and
bodies extracted, rib and sternum point sets and an air-depth lattice derived for ultrasound. The
heart-facing parts follow the reference heart model (Zenodo 10526554, CC BY-NC 4.0; see `../licenses`).
