# Default heart: CT case 250

The finished mesh of the default heart, a four-chamber heart with great vessels, coronary arteries and veins
and a layer of epicardial fat, built from a CT scan. The pack holds the mesh only. It contains no CT image.

| File | Content |
| --- | --- |
| `joint-vessels-v5-cs.npz.xz` | The heart mesh used by the simulation (60,860 nodes, 250,722 tetrahedra) |
| `fat-best.npz.xz` | Epicardial fat (40,629 tetrahedra, 55.6 mL) |
| `trees/*.xz` | Coronary artery and vein trees and their registry |
| `tagged-before-cs-stub.npz.xz` | The heart before its coronary sinus stub was added (kept for the record) |
| `manifest.json` | Version, sha256 of every file, licence and attribution |

```bash
uv run python scripts/ct_inputs.py unpack --pack mesh     # writes data/ct250-mesh (about 1 s)
uv run python scripts/ct_inputs.py verify --pack mesh     # checks every file against the manifest
```

The whole-model command reads `data/ct250-mesh` and checks the sha256 of the heart and the fat against its
configuration. It also needs the reference data (`../package`): the settings, the material and the
reference case that every CT heart uses.

## Licence and attribution

This data is licensed under [CC BY-NC 4.0](../licenses/CC-BY-NC-4.0.txt): you may share and adapt it for
non-commercial purposes with attribution. The software licence (GPL-3.0-only) does not cover these files.

The mesh derives from:

- The ImageCAS CT scan behind case 250 (Zeng et al., Computerized Medical Imaging and Graphics 2023,
  arXiv 2211.01607; CC BY-NC 4.0, https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas).
  No CT image is in this pack.
- The label map of that case from Hansen et al. (STACOM 2025, arXiv 2510.06090;
  https://github.com/Bjonze/Public-Cardiac-CT-Dataset, MIT licence). Its heart chamber labels were produced
  with the `heartchambers_highres` task of TotalSegmentator, which its authors license for non-commercial use
  (https://backend.totalsegmentator.com/license-academic/): do not train segmentation models on the chambers
  of this mesh, and ask the TotalSegmentator authors for a licence before any commercial use.
- Outputs of the openly licensed `total` task of TotalSegmentator (Wasserthal et al., Radiology: Artificial
  Intelligence 2023, https://doi.org/10.1148/ryai.230024; Apache-2.0), used for the vena cava and pulmonary
  vein stubs.

Changes: a tetrahedral four-chamber mesh with great vessels, coronary trees and epicardial fat was built
from the label map.

Please cite these three works when you use the heart. `manifest.json` records the same statements in the
`licence` entry.
