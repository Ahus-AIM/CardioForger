# Imaging

The renderers read a saved beat record. They never change the simulation, and all need a GPU.

```bash
uv run cardioforger render-us runs/first/full-beat --native-only --output runs/first-us
```

For `render-us` every option has a default: the heart model is the one the run used (for a whole-model
run its `sac/250/case`), the output goes beside the run, and the seed is 1. `render-ct` and `render-mr`
need the options shown under CT and MR below. `--help` of each command lists the acquisition options. Configuration files are in
`src/cardioforger/imaging/configs/`: tissue roles (`roles_*.json`), materials (`*_materials_*.json`)
and protocols (`us_*.json`, `ct_acquisition_*.json`, `mr_*.json`). Each file states which of its values
are illustrative.

## Heart only or heart in the chest

The renderers image the heart alone or the heart in a chest. `--native-only` is the heart alone, as in
the command above. `--anatomy MODEL.json` is the heart in a chest: lungs, ribs, sternum, great vessels,
pericardium and fat around the simulated heart. Without either option the renderers look for a chest
model beside the run, find none, and render the heart alone with a message.

### Heart in the chest

The chest `s0011` is bundled (`bootstrap/chest-imaging-s0011`, derived from a CT of the CADS dataset; it
holds no CT image). `cardioforger fit-anatomy` places a simulated heart in it: the heart keeps its
size, the chest is scaled (0.80 to 1.20) and posed around it, the coronary arteries are checked against
the heart through the beat, and the result is one `model.json` that serves the three scanners.
`scripts/heart_in_chest.py` runs the fit and one image per scanner, for either heart:

```bash
uv run python scripts/chest_inputs.py unpack --chest s0011   # once: 90 MiB -> 1.4 GiB
uv run python scripts/heart_in_chest.py --heart default --run runs/first --output runs/first-chest
uv run python scripts/heart_in_chest.py --heart karlsruhe --run runs/karlsruhe --output runs/karlsruhe-chest
```

| Output | Content |
| --- | --- |
| `fit/model.json` | The heart in the chest: `--anatomy` of `render-ct` and `render-mr` |
| `us/` | The apical four-chamber view of the [plane renderer](#plane-ultrasound-and-fixed-views): plane maps, the B-mode cine `polar/HEART/a4c.bmode.npz` and its first frame `a4c.png` |
| `ct/` | A cone-beam scan centred on the heart and its reconstruction (a 15 cm field of view) |
| `mr/` | A four-chamber bSSFP cine of 20 phases with inflow, coils and off-resonance (`mr_cine_default.json`) |
| `ct-acquisition.json`, `mr-protocol.json` | The acquisitions used, timed on the imaged beat |
| `summary.json` | Every command that ran, as you would type it, and its seconds |

HEART is `250` for the default heart and `karlsruhe` for the reference heart. The script prints each
command before it runs. CT and MR are ordinary `cardioforger` commands, so copy one and change its options
(`--help` lists them) for another protocol, plane or time. `--views a4c a2c a3c plax` selects echo views,
`--images ct mr` limits the scanners, `--images` alone stops after the fit, and a step whose result exists
is not run again. The imaged beat is the one the flow replay covers: the third of a whole-model run, the
only one of the reference heart's launcher.

The fit refuses a heart whose coronary arteries would run through the heart wall in the chest, and the
renderers refuse a scan that leaves the fitted region (`Scanner query leaves prepared anatomy coverage`):
centre the acquisition on the heart, as the script does for CT.

`cardioforger generate-us-view` renders named echo views with a second ultrasound engine. It needs a fit
that also holds the ultrasound position (`fit-anatomy --positions both`, the default of that command) and
ran for the reference heart only; for the default heart it stops in its myocardial texture model.

Limits: one chest, static (no breathing), with assumed tissue properties per tissue class. See its
[notice](../bootstrap/chest-imaging-s0011/README.md) for the sources and their licences.

## Ultrasound

`render-us` writes:

| File | Content |
| --- | --- |
| `bmode.npz` | `frames` (frame, row, column) in [0, 1], frame times, image extent |
| `envelope.npz` | Envelope before log compression |
| `preview-frame-*.png`, `preview-geometry.png` | Frames and the probe position, when Matplotlib is installed |
| `metadata.json` | Protocol, materials, seeds and input identities |

With `--native-only` the default protocol is `us_phased_array_default.json`: a 2.5 MHz phased array
with a 90 degree sector, 25 frames per second. A run shorter than the protocol's window is rendered
from its first saved steps; `--start-time`, `--end-time` and `--limit` choose the frames.

`--tissue-doppler` and `--blood-doppler` add Doppler acquisitions. Blood Doppler needs the flow fields
of the same run: `--flow <output>/replay`.

The engine is a single-scattering model of a phased array. It is not a validated scanner model. The
first render of a protocol calibrates the depth gain and caches it in
`~/.cache/cardioforger/us-depth-gain`.

## Plane ultrasound and fixed views

A plane ultrasound view is a fixed anatomy plane through the saved beat with its own maps: tissue labels,
motion and the beam geometry of the probe. `cardioforger.components.echo_view_bmode` renders such a view as a
polar B-mode cine. `cardioforger.components.echo_view_differentiable.prepare` renders it once and keeps the
inputs of the display stage, so that later calls with other exposure, noise, gain, depth slope, noise floor,
end depth or tissue strength cost a fraction of a render and can be differentiated. The result is float32
polar grey in [0, 1] on the scanner device, shaped (frames, range, beams). This is the fixed view that
[Drifting](drifting.md) fits.

The plane maps (`views/HEART.json` and `maps/HEART/VIEW.npz` with `parts.json`) are written by
`cardioforger.components.echo_view_anatomy`. They need the heart in the chest with the ultrasound inputs
of that chest (ribs, sternum and the air-depth lattice), which the bundled chest holds.
`scripts/echo_plane_maps.py` makes them, and the B-mode cine of each view, for either heart. It is the
ultrasound step of `scripts/heart_in_chest.py` (its `us/` folder) and runs alone as well:

```bash
uv run python scripts/echo_plane_maps.py --heart karlsruhe --run runs/karlsruhe --output runs/karlsruhe-planes
uv run python scripts/echo_plane_maps.py --heart default --run runs/first --output runs/first-planes --views a4c a2c
```

It fits the heart into the chest (kept in `OUTPUT/scene`, linked as `OUTPUT/fit`), finds the probe position
of each view on the chest wall, paints the maps and renders the cine to
`OUTPUT/polar/HEART/VIEW.bmode.npz`, with the first frame as `OUTPUT/VIEW.png`.

```python
import json
from pathlib import Path

import torch
from cardioforger.components import echo_view_bmode as bm
from cardioforger.components.echo_view_differentiable import prepare

planes, heart, name = Path("runs/first-chest/us"), "250", "a4c"
record = json.loads((planes / "views" / f"{heart}.json").read_text())
folder = planes / "maps" / heart
renderer = bm.Renderer()
renderer.set_acoustics(json.loads((folder / "parts.json").read_text())["parts"])
fixed = prepare(
    renderer,
    heart,
    name,
    record["views"][name],
    bm.load_maps(folder / f"{name}.npz"),
    record["times_s"],
    roles=("myocardium",),
    chunk=4,
)
values = torch.tensor(
    [1.0, 1.0, 0.0, 0.0, 0.12, fixed.polar.end * 0.97],
    device="cuda",
    dtype=torch.float64,
    requires_grad=True,
)
myo, noise, gain, slope, floor, depth = values.unbind()
grey = fixed(
    tissue={"myocardium": myo},
    noise_scale=noise,
    gain_db=gain,
    slope_db_cm=slope,
    floor_level=floor,
    depth_m=depth,
)
grey.square().mean().backward()
print(values.grad)
```

Here `planes` is the output of `scripts/echo_plane_maps.py`, or `us/` of `scripts/heart_in_chest.py`. Each control accepts a scalar or a
zero-dimensional tensor on the scanner device; `fixed()` is the baseline call.

| Control | Meaning | Baseline |
| --- | --- | --- |
| `tissue` | Diffuse RMS multipliers keyed by acoustic role, applied before smoothing and coherent formation | 1 per selected role |
| `noise_scale` | Amplitude multiplier of both seeded complex receiver draws | 1 |
| `gain_db` | Extra gain in dB before display effects | 0 |
| `slope_db_cm` | Additional time gain compensation in dB per cm from the apex, including the dark floor | 0 |
| `floor_level` | Absolute dark-region floor level at base gain, in units of the display range | Configured level, normally 0.12 |
| `depth_m` | Last sample range in metres, above `fixed.polar.start` and at most `fixed.polar.end` | Acquired end |

The radial spacing is `(depth_m - start) / (range_samples - 1)`: end depth changes the sampling of the
finished fan on a fixed grid size, while beam angles, near limit, physical acquisition, attenuation and the
scatterer cloud stay fixed. Depth derivatives are piecewise bilinear. Quantization is outside autograd.

Preparation makes one ordinary coherent render and one isolated signal per selected role. With a fixed path,
mask, phase, source draw and point spread function, the complex received field is linear in the diffuse RMS,
so the replay adds each isolated field times its change in multiplier to the ordinary field; both noise draws
follow the same rule. This keeps interference before magnitude detection. The display then recomputes gain,
aberration, reverberation, near-field fill, noise floor, smoothing and the grey law. Prepare again after
changing geometry, labels, motion, seed, attenuation, impedance or any other fixed setting. A single render
pays the preparation cost; use the ordinary renderer for a one-off export. Unknown roles and roles with zero
RMS are rejected.

## CT and MR

Both need a run that covers the acquisition, for example the three beats of the default heart in
`runs/first/full-beat` (0 to 2.4 s). The bundled protocols start at `start_time_s` of a later beat, so set
it inside the saved beat first:

```bash
C=src/cardioforger/imaging/configs
sed 's/"start_time_s": 0.0/"start_time_s": 1.7/' $C/ct_acquisition_default.json > ct.json
uv run cardioforger render-ct runs/first/full-beat --native-only --spacing-m 0.001 \
  --materials $C/ct_materials_default.json --acquisition ct.json --output runs/first-ct

sed 's/"start_time_s": 20.8/"start_time_s": 1.602/' $C/mr_bssfp_cine_default.json > mr.json
uv run cardioforger render-mr runs/first/full-beat --native-only --spacing-m 0.001 \
  --protocol mr.json --short-axis-fraction 0.5 --output runs/first-mr
```

`render-ct` simulates a cone-beam acquisition and its reconstruction (`projections.npz`,
`reconstruction.npz` in HU). `render-mr` simulates a cine sequence (`cine.npz`, `kspace.npz`).
`--spacing-m` is the voxel size of the tissue raster. Each took about 10 to 20 s on one card for the default heart.
`cardioforger render-imaging` runs several CT, MR and ultrasound jobs from one JSON request
(`imaging_schema_v1.json`).
