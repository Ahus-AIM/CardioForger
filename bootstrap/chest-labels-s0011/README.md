# Chest label volume around the default heart

A label volume of the chest around the default heart: lungs, organs, bones, great vessels and the lung
vessel tree. Every vessel connects to a heart chamber.

| File | Content |
| --- | --- |
| `labels.nii.gz` | Labels, uint16, 320 x 320 x 320 voxels of 0.995 mm, RAS frame in mm |
| `labels.json` | Name and rendered part of each label |
| `manifest.json` | Grid, provenance and checksums |

```python
from cardioforger.anatomy import chest_labels

volume = chest_labels.load(
    "bootstrap/chest-labels-s0011"
)  # labels, origin_mm, spacing_mm, names, parts
```

The `part` of a label is a chest tissue name, `heart` (the simulated heart fills that space),
`left_blood` (aorta and pulmonary veins) or `right_blood` (pulmonary arteries and caval veins).

## Limits

- Geometry only, static: the vessels do not follow the heart motion or breathing.
- Lung vessel radii and the artery or vein class of lung vessels are not validated.
- About 10 % of the thin lung vessels are not connected to their trunk at this voxel size.

## Attribution

Derived from CADS (subset `0037_totalsegmentator`, CC BY 4.0) and TotalSegmentator; see
[chest-s0011](../chest-s0011/README.md). The heart follows the bundled heart model (Zenodo 10526554,
CC BY-NC 4.0).
