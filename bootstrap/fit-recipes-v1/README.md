# Recipes of the chest fit

Small settings that `cardioforger fit-anatomy` inherits when it places a heart in a chest: the default
scenes for CT/MR and ultrasound, the material table, the texture and partition specifications and the
coronary template of the reference heart. They do not depend on the chest.

| File | Content |
| --- | --- |
| `inherit.json` | The list of files with their sha256, the default scenes and the coronary template |
| `files/` | The recipes, stored once per content as `<sha256 prefix>-<name>` |

The fit reads this folder in place and checks every file against its sha256; nothing is unpacked.
The material table in `files/` is the same file as
`src/cardioforger/imaging/configs/anatomy_materials_default.json`.

## Attribution

The coronary template follows the reference heart model (Zenodo 10526554, CC BY-NC 4.0; see
`../licenses`). The lung vessel manifests derive from CADS (CC BY 4.0); see
[chest-imaging-s0011](../chest-imaging-s0011/README.md).
