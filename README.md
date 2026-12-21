<h1 align="center">CardioForger</h1>

<h3 align="center">Physics-Based Multimodal Cardiac Image Synthesis</h3>

<p align="center">
  <a href="https://github.com/Ahus-AIM/CardioForger/actions/workflows/ci.yml">
    <img src="https://github.com/Ahus-AIM/CardioForger/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status">
  </a>
  <a href="https://arxiv.org/abs/2612.30545">
    <img src="https://img.shields.io/badge/arXiv-2612.30545-b31b1b?logo=arxiv&logoColor=white" alt="Paper on arXiv">
  </a>
  <a href="https://huggingface.co/datasets/Ahus-AIM/MnMs2-LV-tracks">
    <img src="https://img.shields.io/badge/Hugging%20Face-MR%20point%20tracks-ffd21e?logo=huggingface" alt="MR point tracks on Hugging Face">
  </a>
  <a href="https://huggingface.co/datasets/Ahus-AIM/EchoXFlow">
    <img src="https://img.shields.io/badge/Hugging%20Face-EchoXFlow-ffd21e?logo=huggingface" alt="EchoXFlow echocardiography dataset on Hugging Face">
  </a>
</p>

<p align="center">
  <img src="assets/banner.webp" alt="One simulated heartbeat: membrane voltage, valves and blood flow in the cut heart, and ultrasound, CT and MR in five views each" width="100%">
</p>

<p align="center">
  <sub>One simulated heartbeat, imaged three ways.</sub>
</p>

---

CardioForger simulates a beating four-chamber heart on one NVIDIA GPU and renders it as synthetic
ultrasound, CT and cine MR.

- **Simulation:** electrical activation, muscle mechanics, closed-loop circulation, four valves, pericardial
  sac and 3D blood flow ([model and limitations](docs/model.md))
- **Default heart:** built from a CT scan [1-3], with great vessels, coronary arteries and epicardial fat.
  The four-chamber heart of Gerach et al. [4, 5] is also included
- **Output:** motion, pressures, volumes, valve areas and a 12-lead ECG ([beat record](docs/beat-record.md))
- **Images:** ultrasound, CT and MR of the heart, alone or placed in a CT-derived chest
  ([imaging](docs/imaging.md)), with scanner settings that can be fitted to real images
  ([drifting](docs/drifting.md))

## Quick start

You need Linux x86-64, an NVIDIA GPU with at least 16 GiB of memory and driver 570.26 or newer, 32 GiB of RAM,
30 GiB of free disk and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ahus-AIM/CardioForger.git
cd CardioForger
uv sync --locked --extra reports

# Unpack the bundled data (about 2 min)
uv run python scripts/data_package.py unpack
uv run python scripts/ct_inputs.py unpack --pack mesh

# Simulate three beats and the blood flow of the last one (about 40 min on an RTX 5090)
uv run python -m cardioforger.components.ct_mesh.whole_model run --output runs/first
```

Add `--dry-run` to print the plan without a GPU. Then load the result in Python:

```python
from cardioforger.core.beat_record import BeatRecord

rec = BeatRecord.open("runs/first/full-beat")
frame = rec.at_time(rec.times[-1])
print(frame.position.shape, frame.pressure_mmhg_lv_ra_rv_la)
```

Place the heart in the chest and image it with the three scanners (about 30 min):

```bash
uv run python scripts/chest_inputs.py unpack --chest s0011
uv run python scripts/heart_in_chest.py --heart default --run runs/first --output runs/first-chest
```

[Running a simulation](docs/running.md) covers the stages, options, scenarios, the second heart and
error messages. [Imaging](docs/imaging.md) covers the renderers and the chest, and
[drifting](docs/drifting.md) the fit of the scanner settings with a check that runs on these images.

## Development

```bash
uv sync --group dev
uv run pre-commit run --all-files
uv run pytest -q    # without a display: xvfb-run -a uv run pytest -q
```

Tests that need a GPU are skipped when there is none ([details](docs/model.md#tests)).

## Citation

If you use CardioForger, please cite the preprint:

> Stenhede E, Fagerbakke E, Sulkowska J, Ranjbar A. Physics-Based Multimodal Cardiac Image Synthesis. 2026.
> [arXiv:2612.30545](https://arxiv.org/abs/2612.30545)

```bibtex
@misc{stenhede_2026_cardioforger,
  title = {Physics-Based Multimodal Cardiac Image Synthesis},
  author = {Stenhede, Elias and Fagerbakke, Eirik and Sulkowska, Joanna and Ranjbar, Arian},
  year = {2026},
  eprint = {2612.30545},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.30545}
}
```

Please also cite the sources of what you use: 1-3 for the default heart, 4 and 5 for the heart of
Gerach et al., and 3 and 6 for the chest.

1. Hansen B, Pedersen J, Kofoed KF, Camara O, Paulsen RR, Soerensen K. A public cardiac CT dataset featuring the
   left atrial appendage. STACOM 2025. [arXiv:2510.06090](https://arxiv.org/abs/2510.06090)
2. Zeng A, Wu C, Lin G, et al. ImageCAS: A large-scale dataset and benchmark for coronary artery segmentation
   based on computed tomography angiography images. *Computerized Medical Imaging and Graphics* 2023;109:102287.
   [doi:10.1016/j.compmedimag.2023.102287](https://doi.org/10.1016/j.compmedimag.2023.102287)
3. Wasserthal J, Breit HC, Meyer MT, et al. TotalSegmentator: Robust segmentation of 104 anatomic structures in CT
   images. *Radiology: Artificial Intelligence* 2023;5(5):e230024.
   [doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)
4. Gerach T, Schuler S, Wachter A, Loewe A. Four-chamber human heart model for the simulation of cardiac
   electrophysiology and cardiac mechanics, version 1.1. Zenodo 2024.
   [doi:10.5281/zenodo.10526554](https://doi.org/10.5281/zenodo.10526554)
5. Gerach T, Schuler S, Fröhlich J, et al. Electro-mechanical whole-heart digital twins: A fully coupled
   multi-physics approach. *Mathematics* 2021;9(11):1247.
   [doi:10.3390/math9111247](https://doi.org/10.3390/math9111247)
6. Xu M, Navarro F, Fritsak M, et al. CADS: A comprehensive anatomical dataset and segmentation for whole-body
   anatomy in computed tomography. *Nature Communications* 2026.
   [doi:10.1038/s41467-026-78732-1](https://doi.org/10.1038/s41467-026-78732-1)

## License

| Part | License |
| --- | --- |
| Software | [GPL-3.0-only](LICENSE). Parts derive from [CardioMechanics](https://github.com/KIT-IBT/CardioMechanics) (GPL-3.0) [5] |
| Heart of Gerach et al. [4] | CC BY-NC 4.0: no commercial use |
| Default heart | CC BY-NC 4.0: no commercial use, and not for training segmentation models: [notice](bootstrap/ct250-mesh/README.md) [1-3] |
| Chest | Derived from the CADS dataset (CC BY 4.0) [6]; the parts that face the heart follow the heart of Gerach et al. (CC BY-NC 4.0): [notice](bootstrap/chest-imaging-s0011/README.md) |
| Drifting loss | Port of [lambertae/drifting](https://github.com/lambertae/drifting) ([MIT](src/cardioforger/imaging/drifting/LICENSE-drifting.txt)) |
| Drifting optimizer | Adapted from [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (CC BY-SA 4.0) |

All notices are in [`bootstrap/`](bootstrap/README.md). This is research software. It is not validated for clinical use.
