# Bundled data

Input data kept in Git so that a clone runs without further downloads.

| Folder | Content | Unpack with |
| --- | --- | --- |
| [`ct250-mesh/`](ct250-mesh/README.md) | The default heart: a mesh derived from a CT scan (8 MB) | `scripts/ct_inputs.py unpack --pack mesh` |
| `package/` | The reference heart (Gerach et al., [Zenodo 10526554](https://doi.org/10.5281/zenodo.10526554)) and the settings every CT heart needs (73 MB) | `scripts/data_package.py unpack` |
| [`chest-s0011/`](chest-s0011/README.md) | Chest surface mesh around the reference heart | `scripts/chest_mesh.py unpack` |
| [`chest-labels-s0011/`](chest-labels-s0011/README.md) | Chest label volume with great vessels | read in place |
| [`chest-imaging-s0011/`](chest-imaging-s0011/README.md) | The chest for CT, MR and ultrasound of a heart in the chest (90 MB) | `scripts/chest_inputs.py unpack --chest s0011` |
| [`fit-recipes-v1/`](fit-recipes-v1/README.md) | Settings of the chest fit (3 MB) | read in place |
| [`lung-vessels-s0011/`](lung-vessels-s0011/README.md) | Lung vessel tree | `scripts/lung_vessels.py unpack` |
| `licenses/` | License texts and citations | |

## Licences of the data

| Data | Licence |
| --- | --- |
| Reference heart (`package/`) | CC BY-NC 4.0 (Gerach, Schuler, Wachter, Loewe; Zenodo 10526554). Non-commercial use only. |
| Chest packages | Derived from the CADS dataset (CC BY 4.0) and from the reference heart, so both notices apply. |
| Default heart (`ct250-mesh/`) | CC BY-NC 4.0, derived from ImageCAS (CC BY-NC 4.0) and the label maps of Hansen et al. Non-commercial use only, and not for training segmentation models. See its README. |
| Settings and operators inside `package/` | GPL-3.0, derived from CardioMechanics (`licenses/`) |

The chest data is not needed to simulate a heart. `chest-imaging-s0011` and `fit-recipes-v1` are needed to
image a heart in the chest; the other chest packages are geometry only.
