# Drifting: fit the scanner to real images

Drifting makes simulated images look like the images of a real scanner population without changing the
simulated anatomy or motion. The simulator renders a fixed heart. A small generator network turns random
numbers into scanner settings (gain, noise, tissue scattering, depth and similar controls), and its weights
are trained until the distribution of the simulated images matches the distribution of real images. Only
the generator learns; the heart, its motion and the renderer are fixed.

You supply two things that are not part of this repository:

- **Real images** of the modality, for example ultrasound clips, with a label for the view of each clip.
  The public EchoXFlow echocardiography dataset can serve for ultrasound.
- **An image encoder**: a frozen network that maps an image or a short clip to a feature vector. The loss
  compares simulated and real images in this feature space. The encoder weights are yours and are not
  distributed here.

## How a fit works

1. **Cached views.** For each view (an ultrasound plane or an MR cine) the simulator renders the saved beat
   once and keeps what does not depend on the scanner settings. For ultrasound that is a `FixedView` of the
   [plane renderer](imaging.md#plane-ultrasound-and-fixed-views): the plane maps, the scatterer cloud and the
   isolated complex echo signal of each tissue role. For MR it is the k-space of the cine per unit proton
   density of each material, the preset k-space and one unit of receiver noise.
2. **Replay.** A scanner setting is applied to the cached view by a differentiable replay: a render of the
   `FixedView` for ultrasound, one einsum, an inverse FFT and a coil sum for MR. Replay costs a fraction of a
   fresh render and gives gradients with respect to every control, so the fit does not re-render the heart.
3. **Generator.** A wide network (a latent code of 16 numbers, optionally followed by conditioning values,
   three hidden layers of 1024 units with SiLU, one output per control) whose last layer starts at zero, so
   the first images use the ordinary scanner settings. The replay maps each output to a physical control
   that is positive and equals the preset at zero.
4. **One global drifting loss.** Every update draws a batch of clips (in the experiments ten distinct views
   with two latent codes each) and computes the features of all of them. One drifting loss compares the whole
   batch of simulated features with the whole bank of real features. The loss is a single value for the
   batch and is not averaged over views. It is a port of the loss of
   [lambertae/drifting](https://github.com/lambertae/drifting) (MIT).
5. **Optimizer.** AdamMuon: Muon for matrices and AdamW for vectors, with a linear warm-up of ten steps. The
   AdamW rate is 0.002 and the Muon rate four times that. It is adapted from
   [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (CC BY-SA 4.0).
6. **Blocks.** The batch is encoded in blocks. The gradient of the loss with respect to all features is
   computed once, then each block is replayed and back-propagated on its own, so the memory is that of one
   block while the gradient equals the one-pass gradient.
7. **Resume.** `fit` writes a checkpoint every `checkpoint_every` steps (network, optimizer and random
   states) and a `trace.jsonl` of loss, gradient norm and step time. Running it again with the same folder
   continues from the last checkpoint.

What a fit does not do: it does not change the anatomy, the motion or the image formation model, and it does
not prove that the images are realistic. Check held-out features, structure and motion, never the training
loss alone. Fit only on training data and keep validation and test recordings out of it.

Scaling that depends on the images being generated (per-image normalisation, percentiles of a batch) lets the
optimizer make unchanged pixels darker by brightening others. Use declared physical units or one fixed
calibration scale, measured once before learning and kept.

## Fitted controls

| Modality | Controls (outputs of the generator) |
| --- | --- |
| Ultrasound | A diffuse-scattering multiplier for each of nine tissue roles (myocardium, lung, fat, muscle, valve, pericardial surface, connective tissue, vessel wall, liver), receiver noise, gain (dB), depth slope (dB/cm), noise floor, three coherent filters (axial, lateral, contrast), and optionally five posterior artifact strengths (aberration, reverberation, near field, shadow, pleural): 16 or 21 outputs |
| MR | A proton-density factor per material, a receiver-noise factor, and relative weights of coils 2 to C in the root sum of squares. T1, T2 and receive sensitivities are not fitted; a global gain is left out because the encoder rescales every frame |

## Interface

The package is `cardioforger.imaging.drifting`.

| Name | Role |
| --- | --- |
| `generator.build_generator(inputs, outputs, width=1024, depth=3)` | The network; the last layer starts at zero |
| `replay.clip_features(render_clip, embed, params, draws)` | Features (n, D) of n generator outputs |
| `render_clip(p, draw)` | Frames (F, H, W) of one clip at the controls `p`, differentiable in `p` |
| `embed(frames)` | Your encoder: frames to frame embeddings (F, D) |
| `loss.drifting_loss(generated, real)` | The global loss of generated (N, D) against real (M, D) features |
| `fit.fit(gen, draw, features, real, steps, folder, block=10, checkpoint_every=100)` | The fit loop |
| `us.make_render_clip(cache, rows)`, `us.features(...)` | The ultrasound replay of cached planes |
| `mr.Replay`, `mr.build_replay`, `mr.clip_features(...)` | The MR replay |

`draw(step)` returns the generator inputs `z` (n, inputs) and a list of n draw descriptors that are handed to
`render_clip` unchanged. `features(params, draws)` returns the (n, D) clip features and is differentiable in
`params`. `real` is the (M, D) bank of features of real clips, made with the same encoder and the same crop.
The number of clips per update is even: the trace records the mean distance between neighbouring pairs.

Replay files are Python pickles (ultrasound) or `torch.save` files (MR). Load only files that you made
yourself.

## A runnable example

The example fits a small generator to a synthetic MR replay with a stub encoder. It shows the interface and
runs on a CPU in seconds. It fits nothing real: a real fit needs a cached replay of a simulated cine, a
pretrained encoder and real images from you.

```python
import torch

from cardioforger.imaging.drifting import fit, generator, mr
from cardioforger.imaging.drifting.replay import clip_feature, clip_features

torch.manual_seed(0)
roles, coils, phases, size = ("blood", "myocardium", "fat"), 3, 4, 32


def noise(*shape):
    return torch.complex(torch.randn(*shape), torch.randn(*shape))


# A stand-in for the cached readout of a cine (see "Build a replay" below for the real one)
basis = noise(len(roles), coils, phases, size, size)
noise_unit = noise(coils, phases, size, size)
reference_pd = torch.tensor([1.0, 0.8, 0.9])
reference = (reference_pd[:, None, None, None, None] * basis).sum(0) + 0.05 * noise_unit
replay = mr.Replay(
    basis=basis,
    reference=reference,
    noise_unit=noise_unit,
    reference_pd=reference_pd,
    reference_noise=0.05,
    role_names=list(roles),
    fov_m=(0.4, 0.3),
    flip_rows=False,
    meta={},
    verified_roles={"blood": "stub", "myocardium": "stub"},
)
# Fit only the materials that were verified against the renderer (fat is left at its preset)
layout = mr.control_layout(["blood", "myocardium"], coils, mr.verified_in_all([replay]))

# A stub encoder: frames (F, H, W) to frame embeddings (F, 12). Use a pretrained encoder in practice.
projection = torch.randn(16, 12)


def embed(frames):
    return torch.nn.functional.adaptive_avg_pool2d(frames[:, None], 4).flatten(1) @ projection


def render_clip(p, draw):
    cine = mr.render(replay, *mr.physical(p, layout, replay, bound=2.0))
    return mr.crop(cine, replay.fov_m, size=32, spacing_m=0.01)


def features(params, draws):
    return clip_features(render_clip, embed, params, draws)


# Features of real clips: here random frames; in practice real images through the same encoder and crop
real = torch.stack([clip_feature(embed(torch.rand(phases, 32, 32))) for _ in range(30)])

net = generator.build_generator(16, len(layout), width=64, depth=2)


def draw(step):
    z = torch.randn(20, 16, generator=torch.Generator().manual_seed(step))
    return z, [None] * 20


fit.fit(net, draw, features, real, steps=5, folder="runs/drift-demo", block=10, checkpoint_every=5)
print(open("runs/drift-demo/trace.jsonl").read())
```

Running the same call with a larger `steps` continues from the checkpoint in `runs/drift-demo`.

## Build a replay

Both replays are built once per heart and view from a saved beat, then stored.

**Ultrasound.** [Imaging](imaging.md#plane-ultrasound-and-fixed-views) shows how `prepare` makes a
`FixedView` of one plane. Prepare it with `roles=cardioforger.imaging.drifting.us.roles`, so that every role
the generator controls has an isolated response, and store it with `us.pack(fixed)`, which returns the pickle
bytes and one flat tensor buffer. Collect the packed views in a list `cache` and describe each plane in a
list `rows` of dictionaries with `shape` (the range and beam shape of the polar image) and
`identity["geometry"]` (the native sector as width, near and far limits). `us.make_render_clip(cache, rows)`
then gives the `render_clip` of the example above; its `draw` is `(plane index, target sector)`, and the
target sector is cropped from the native one to the shape of the real clips (`crop_shape`, default 256 by
128).

**MR.** `mr.build_replay(adapter, values, role_names=..., flip_rows=..., fov_m=...)` renders the cine once
with a proton-density cache of the MR renderer and returns the `Replay` and the native reference
cine. `mr.save_replay` and `mr.load_replay` store it. `adapter` is the prepared MR acquisition of the cine
and `values` the material table and controls at their preset. `mr.clip_features(replays, layout, embed, params, draws, frames, bound=None)` takes a dictionary of
replays by heart and draws `(heart, rotation in degrees, shift in mm)`, which move the crop window of the
encoder over the cine.

Use `bound=2` for MR. It limits every material amplitude smoothly to the range from 1/2 to 2 times its
preset (`mr.physical(..., bound=2)` and `mr.clip_features(..., bound=2)`). Without a bound the fit can push
tissues to implausible values to compensate for tissues that stay fixed; in one test the pericardium went
to about five times its preset. In one experiment the bounded fit reduced the CineMA feature distance to
real four-chamber cines; it did not close the gap, and the images are not yet realistic.

The MR replay is linear in the receiver noise, but in the proton density only for some materials. It was
compared with the MR renderer on three hearts, one material at a time with its proton density raised by
30 %. Blood, myocardium, valve, vessel wall, pericardium, serous fluid, liver, bone cortex, gut wall and
lung agree to 1.2e-3 or better. Fat, marrow, cerebrospinal fluid, muscle and connective tissue do not: fat
is off by up to 12 % of the image maximum (4.5 % in the L2 norm). The cause is unknown. `Replay.verified_roles` records
the materials that passed, `mr.verified_in_all(replays)` gives those verified on every replay, and
`mr.control_layout(roles, coils, verified, allow=())` raises `mr.UnverifiedRole` for any requested material
outside that set unless you name it in `allow`, in which case its amplitude is an approximation. A
material that is not in the layout keeps its preset amplitude. `build_replay` takes `verified_roles` from
you; the comparison with the renderer is not part of this release. No statement is made here about the
quality of fits to real MR images.

## Check on a heart in the chest

`scripts/drift_check.py` runs a drifting fit on real simulator output for each scanner. It builds the
replay of a heart in the chest, simulates a target from the same heart with settings changed by known
amounts, and fits the generator toward that target. Because the target's settings are known, the result
can be judged: the fit must move the settings toward them. The encoder is a fixed random projection of
the pooled image, a stand-in for your pretrained encoder; no real image is involved and nothing is learned
about a real scanner.

```bash
# the heart in the chest, with its echo plane maps and acquisitions (docs/imaging.md)
uv run python scripts/heart_in_chest.py --heart karlsruhe --run runs/karlsruhe --output runs/karlsruhe-chest

C=runs/karlsruhe-chest
uv run python scripts/drift_check.py us --planes $C/us --heart karlsruhe --output runs/karlsruhe-drift-us
uv run python scripts/drift_check.py ct --run runs/karlsruhe/run --anatomy $C/fit/model.json \
  --acquisition $C/ct-acquisition.json --output runs/karlsruhe-drift-ct
uv run python scripts/drift_check.py mr --run runs/karlsruhe/run --anatomy $C/fit/model.json \
  --protocol $C/mr-protocol.json --flow runs/karlsruhe/replay --output runs/karlsruhe-drift-mr
```

| Scanner | Replay | Controls of the check | Target (known change) |
| --- | --- | --- | --- |
| Ultrasound | `drifting.us` on a `FixedView` of the apical four-chamber plane | The sixteen controls without the posterior artifacts | Myocardial scattering up, receiver noise down, gain up, depth slope down |
| CT | The differentiable scan `FixedCTGeometry` (`renderer.prepare_tensor`), expected counts and full reconstruction | HU of myocardium, blood, fat, muscle and lung | Myocardium +90 HU, blood +150 HU, fat -60 HU |
| MR | `drifting.mr` on the proton-density cache of the four-chamber cine | Proton density of blood and myocardium, receiver noise, coil weights | Blood x1.35, myocardium x0.74, noise x1.13 |

`report.json` in the output holds the controls, the target, the trace of every update and the distances to
the target before and after, in feature space and in control space; `preview.png` shows the preset, the
fitted and the target image. The exit status is 0 when loss and gradients were finite, the gradient was not
zero and the fit moved toward the target. `--steps` sets the number of updates (default 100 for ultrasound,
60 for CT, 300 for MR, a few minutes each; `--steps 1` is a single update).

For MR the script also renders the target with the MR renderer itself and compares it with the replay at
the same settings; the peak difference is in the report, and the fitted materials count as verified
(`Replay.verified_roles`) only when it is below 0.5 %. CT has no cached replay in
`cardioforger.imaging.drifting`: the check renders the differentiable scan anew for every clip, which is
exact and slow (about 3 s per clip at 2 mm). The script is also the worked example of preparing each
replay from a saved beat: `us_replay`, `ct_replay` and `mr_replay` in it are short.

What the check shows is that the chain works and that the optimizer recovers a known change of settings
on simulated images. It says nothing about the fit to real images. For the default heart use
`--heart default` in the first command, `runs/first/full-beat` as the record, `runs/first/replay` as the
flow and `--heart 250` for ultrasound.
