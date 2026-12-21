# Running a simulation

Run all commands from the repository root.

## Data

Two data sets are unpacked once, without a GPU:

```bash
uv run python scripts/data_package.py unpack            # data/main-root12, about 3 min, 2.4 GiB
uv run python scripts/ct_inputs.py unpack --pack mesh   # data/ct250-mesh, the default heart, 1 s
```

Images of the heart in the chest need a third one ([imaging](imaging.md#heart-in-the-chest)):

```bash
uv run python scripts/chest_inputs.py unpack --chest s0011   # data/chest-imaging-s0011, 10 s, 1.4 GiB
```

`data/main-root12` is the reference heart, the four-chamber heart of Gerach et al.
([Zenodo 10526554](https://doi.org/10.5281/zenodo.10526554)). It also holds the settings, material and
reference case that every CT heart needs. `data/ct250-mesh` is the default heart, a mesh derived from CT
(licence and sources: [`bootstrap/ct250-mesh`](../bootstrap/ct250-mesh/README.md)). Unpacking checks the
sha256 of every file and refuses to write a different version. `unpack --output DIR` writes elsewhere; the
whole-model command reads `data/` of the repository, or `CARDIOFORGER_DATA` when that is set.

## The default heart: the whole-model command

```bash
uv run python -m cardioforger.components.ct_mesh.whole_model run --output runs/first [--device cuda:0] [--to STAGE] [--dry-run]
```

The command takes case 250 from its mesh and simulated fat to a finished flow replay of the last beat. Each
command starts with a line saying which heart it runs. `--dry-run` prints the plan and touches no file.
`--to STAGE` stops after a stage; running the same command again continues there.

| Stage | What it does |
| --- | --- |
| `assembly` | Joins the heart and the fat into one mesh and records its checksums |
| `preparation` | Builds the pericardial pad on the muscle, attaches the fat and runs the contract and launch gates |
| `aortic_wall` | Stiffens the aortic wall to the target compliance and writes the wave geometry of the aortic lumen |
| `sac` | Builds the fixed pericardial sac around heart and fat |
| `valves` | Prepares the four valve shells on the case |
| `beats` | Seed stage and three coupled beats of 800 steps; refuses a run whose ventricles do not activate |
| `replay` | Resolved 3D blood flow of the last beat on both sides of the heart |
| `receipt` | Writes `whole-model.json` |

A stage is reused only when its record exists, exited 0 and its inputs are unchanged. Beats and replay never
reuse a folder: a repeat needs a new `--output`. Nothing waits for or refuses a busy GPU. The pericardial
sac, its stiffness, an effusion (`--added-fluid-ml`) or a constriction (`--capacity-reduction-ml`) are set
with the options listed by `run --help`; the defaults are the tight sac with a combined film and pressure
law. `--device cuda:N` with N above 0 fails in the multigrid library: select the card with
`CUDA_VISIBLE_DEVICES=N` and `--device cuda:0`.

| Path | Content |
| --- | --- |
| `<output>/whole-model.json` | Receipt: wall seconds per stage, identities, health of each beat, replay checks |
| `<output>/stages/` | One record per stage, with the GPU and the compute processes seen at its start |
| `<output>/full-beat/` | The heart state of the three beats ([beat record](beat-record.md)) |
| `<output>/replay/` | Flow fields of the last beat |
| `<output>/*.log` | One log per stage |
| `<output>/source-pin/` | Copy of the code that every stage imports |

Measured wall time of one run of the default heart on one RTX 5090 shared with other jobs (the preparation
stage alone took 8 minutes in a clean clone on a card with room to spare):

| Stage | Minutes |
| --- | --- |
| assembly | under 1 |
| preparation | 9 |
| aortic_wall | 1.5 |
| sac | 0.7 |
| valves | 1.3 |
| beats (three beats, 2400 steps) | 21 |
| replay (3D flow of the last beat) | 6 |
| Total | about 40 |

The beat report flags valves with more than 15 % regurgitant volume, ejection fractions outside 45 to 75 %
(left) and 35 to 75 % (right), and similar. These are screening thresholds for simulated hearts, not
clinical criteria, and a first beat from rest is not a periodic state.

## The reference heart: the launcher

The heart of Gerach et al. runs only when it is named, as `karlsruhe`:

```bash
uv run python scripts/run_main_simulation.py --heart karlsruhe --output runs/karlsruhe
```

This simulates one 800 ms beat in 1 ms steps and then computes the 3D blood flow of the saved beat.
Without `--heart karlsruhe` the launcher exits with code 2 and names both routes.

| Option | Effect |
| --- | --- |
| `--output DIR` | New run directory |
| `--steps N` | Number of 1 ms steps (default 800). The flow replay needs at least 4 |
| `--fidelity heart` | Skip the flow replay |
| `--scenario NAME[+NAME...]` | Apply scenarios from `scenarios/` |
| `--shape KEY=VALUE` | Anatomical change, for example `--shape lv_wall_factor=1.2` |
| `--resume CHECKPOINT.pt` | Continue from a saved checkpoint |
| `--record-detail detailed` | Save every 1 ms step as float64 instead of the economic 2 ms record |
| `--data-dir DIR` | Unpacked heart model |
| `--device cuda:N` | CUDA device (default `cuda:0`) |
| `--dry-run` | Print the plan as JSON without using the GPU |

On one RTX 5090 a beat takes 4 to 5 minutes and its flow replay 2 minutes. A beat started from rest is
a transient: continue with `--resume` for several beats before reading steady values.

## Scenarios

A scenario is a JSON file in `scenarios/` that changes the default launch: conduction, pacing,
circulation, contractility or shape. `ls scenarios/` lists them; `healthy` changes nothing. Scenarios
stack in order:

```bash
uv run python scripts/run_main_simulation.py --scenario lbbb --output runs/lbbb
uv run python scripts/run_main_simulation.py --scenario lbbb+high-systemic-resistance --dry-run
```

To add one, copy a file, set `name` to the new file name and check it with `--dry-run`. The files in
`scenarios/components/` are building blocks that scenarios include. Scenarios are illustrative model
changes, not calibrated disease models.

## Outputs

| Path | Content |
| --- | --- |
| `<output>/run/` | The [beat record](beat-record.md), checkpoints, `metrics.json` and `ecg/` |
| `<output>/run-seed/` | Short start-up stage of a launch from rest |
| `<output>/replay/` | Flow fields every 2 ms in `replay.zarr` |
| `<output>/fidelity-run.json` | Plan, data and scenario identities, wall times |
| `<output>/*.log` | Log of each stage |

A full beat writes about 1.5 GiB: 0.3 GiB of beat record, 0.5 GiB of flow and 0.6 GiB per checkpoint.

## Flow video

```bash
uv sync --extra reports --extra visualization
uv run cardioforger connected-flow-video --help
```

`connected-flow-video` renders a video of a saved beat with its 3D flow. It needs the PyVista packages
of the `visualization` extra.

## Troubleshooting

| Message of the whole-model command | Meaning |
| --- | --- |
| `PackageMissing` or `PackMissing` | A data package is not unpacked; the message names the command |
| `NoCard` | The stage needs an NVIDIA GPU and none is visible to PyTorch; `--dry-run` needs none |
| `OutputExists` | Beats and replay never reuse a folder; give a new `--output` |
| `refused`, with a gate name | A quality gate refused the result; its numbers are in the message and the receipt |
| exit 137 | The process was killed, usually by a memory limit |

For the launcher of the reference heart:

- **`FileExistsError`**: the output directory of a finished or partly finished run is not reused.
  Choose a new one. A launch whose first stage failed can be run again into the same directory.
- **Another GPU**: `--device cuda:1`, or set `CUDA_VISIBLE_DEVICES`.
- **A stage failed**: the launcher names the stage and prints the end of its log; the full log is
  `<output>/<stage>.log`.
