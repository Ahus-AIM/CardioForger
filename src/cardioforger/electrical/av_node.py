"""Atrial-triggered functional AV conduction, with an independent CPU reference.

One nodal pathway uses the recovery laws of Karlsson et al. (2021), equations
1--3: DI = input - last conducted input - previous refractory period,
D = Dmin + Ddelta exp(-DI/tauD), R = Rmin + Rdelta(1-exp(-DI/tauR)).
An input in refractoriness is blocked. This is a functional forward-conduction
model, not an ionic AV cell or a dual-pathway/reentry model. The explicit cable
network supplies His-Purkinje propagation; no extra fixed HV delay is added.
https://pmc.ncbi.nlm.nih.gov/articles/PMC8584495/
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

MODEL = "atrial-triggered-av-restitution-v1"
SENSOR_FILE = "av-node.npz"
STATE_FIELDS = (
    "initialized",
    "above",
    "last_input_s",
    "last_conducted_input_s",
    "refractory_s",
    "pending_s",
    "pulse_start_s",
    "pulse_end_s",
    "last_output_s",
    "inputs",
    "conducted_inputs",
    "blocked_inputs",
    "last_time_s",
    "invalid",
    "last_delay_s",
    "outputs",
    "sensed_voltage_v",
)


@dataclass(frozen=True)
class AVParameters:
    """Seconds and volts; illustrative human-scale priors, not a fitted patient."""

    threshold_v: float = -0.02
    delay_min_s: float = 0.08
    delay_delta_s: float = 0.10
    delay_tau_s: float = 0.12
    refractory_min_s: float = 0.22
    refractory_delta_s: float = 0.10
    refractory_tau_s: float = 0.25
    blocked: bool = False

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "blocked":
                if not isinstance(value, bool):
                    raise ValueError("AV blocked must be Boolean")
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"AV {name} must be finite")
        if not -0.1 < self.threshold_v < 0.05:
            raise ValueError("AV threshold_v must lie in (-0.1, 0.05) V")
        if self.delay_min_s < 0 or self.delay_delta_s < 0 or self.refractory_delta_s < 0:
            raise ValueError("AV delays and recovery increments must be nonnegative")
        if min(self.delay_tau_s, self.refractory_tau_s, self.refractory_min_s) <= 0:
            raise ValueError(
                "AV recovery time constants and minimum refractory period must be positive"
            )
        if self.delay_min_s + self.delay_delta_s >= self.refractory_min_s:
            raise ValueError("Single-path AV maximum delay must be below minimum refractoriness")

    def packed(self):
        return np.array(list(asdict(self).values()), dtype=np.float64)


def initial_state():
    return np.array(
        [
            0,
            0,
            -math.inf,
            -math.inf,
            0,
            math.inf,
            math.inf,
            -math.inf,
            -math.inf,
            0,
            0,
            0,
            -math.inf,
            0,
            math.nan,
            0,
            math.nan,
        ],
        dtype=np.float64,
    )


def reference_step(state, sensed_voltage_v, time_s, parameters, pulse_duration_s=0.003):
    """Immutable scalar reference; a loaded depolarized pose creates no false input.

    Inputs/outputs are quantized to actual sample clocks. A pending accepted
    impulse and its refractory history are immutable until delivery. Changing
    parameters acts on subsequent inputs. The pulse occupies [start, end).
    """
    if not math.isfinite(sensed_voltage_v) or not math.isfinite(time_s) or time_s < state[12]:
        raise ValueError("AV input/clock must be finite and time cannot move backwards")
    if not math.isfinite(pulse_duration_s) or pulse_duration_s <= 0:
        raise ValueError("AV pulse duration must be positive and finite")
    out = np.array(state, dtype=np.float64, copy=True)
    if out.shape != (len(STATE_FIELDS),) or out[13]:
        raise ValueError("Invalid AV state")
    if out[0] and not math.isfinite(out[16]):
        raise ValueError("Initialized AV state needs finite previous sensed voltage")
    above = sensed_voltage_v > parameters.threshold_v
    # Re-evaluate the preceding voltage under the current threshold. The saved
    # ``above`` flag belongs to the preceding parameter set after a fork and
    # could otherwise fabricate an input or hide an actual voltage upstroke.
    rising = bool(out[0]) and above and out[16] <= parameters.threshold_v
    out[0], out[1], out[12], out[16] = 1, above, time_s, sensed_voltage_v
    if rising:
        out[2], out[9] = time_s, out[9] + 1
        di = time_s - out[3] - out[4]
        if parameters.blocked or di < 0 or math.isfinite(out[5]) or time_s < out[7]:
            out[11] += 1
        else:
            delay = parameters.delay_min_s + parameters.delay_delta_s * math.exp(
                -di / parameters.delay_tau_s
            )
            refractory = parameters.refractory_min_s + parameters.refractory_delta_s * (
                1 - math.exp(-di / parameters.refractory_tau_s)
            )
            out[3], out[4], out[5], out[14] = time_s, refractory, time_s + delay, delay
            out[10] += 1
    if time_s >= out[5]:
        out[6], out[7], out[8], out[5] = time_s, time_s + pulse_duration_s, time_s, math.inf
        out[15] += 1
    return out, bool(out[6] <= time_s < out[7])


class AVNode:
    """A small fixed CUDA state and one allocation-free sensing/update kernel.

    ``state`` is the sole mutable history, included in checkpoint and transactional
    rollback. No activation decision or scalar convergence read crosses to CPU.
    Invalid sensing/clock writes NaN stimulation for the existing finite check.
    """

    def __init__(
        self,
        metadata,
        sensor_nodes,
        weights,
        stimulus_nodes,
        *,
        device,
        amplitude,
        duration_s,
        cutoff_v,
    ):
        import cupy as cp

        if metadata["model"] != MODEL:
            raise ValueError("Unsupported AV node model")
        self.metadata = metadata
        self.parameters = AVParameters(**metadata["parameters"])
        sensor_nodes = np.asarray(sensor_nodes)
        weights = np.asarray(weights, dtype=np.float64)
        stimulus_nodes = np.asarray(stimulus_nodes)
        for name, values in (("sensor", sensor_nodes), ("stimulus", stimulus_nodes)):
            if (
                values.ndim != 1
                or not len(values)
                or values.dtype.kind not in "iu"
                or (values < 0).any()
                or len(np.unique(values)) != len(values)
            ):
                raise ValueError(
                    f"AV {name} nodes must be a nonempty unique nonnegative index vector"
                )
        if (
            weights.shape != sensor_nodes.shape
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("AV sensor weights must be finite, positive and match sensor nodes")
        if (
            not math.isfinite(amplitude)
            or amplitude >= 0
            or not math.isfinite(duration_s)
            or duration_s <= 0
        ):
            raise ValueError(
                "AV His stimulus requires negative finite amplitude and positive duration"
            )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("AV runtime stays on CUDA; use reference_step for CPU checks")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.sensor_max = int(sensor_nodes.max())
        self.stimulus_max = int(stimulus_nodes.max())
        self.sensor = torch.as_tensor(sensor_nodes.astype(np.int64), device=self.device)
        self.weights = torch.as_tensor(weights / weights.sum(), device=self.device)
        self.stimulus = torch.as_tensor(stimulus_nodes.astype(np.int64), device=self.device)
        self.coefficients = torch.as_tensor(self.parameters.packed(), device=self.device)
        self.state = torch.as_tensor(initial_state(), device=self.device)
        self.amplitude, self.duration_s = float(amplitude), float(duration_s)
        if not math.isfinite(cutoff_v) or not -0.1 < cutoff_v < 0.1:
            raise ValueError("AV His stimulus cut-off must be finite and within (-0.1, 0.1) V")
        self.cutoff_v = float(cutoff_v)
        self.cp = cp
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index):
            module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.kernel = module.get_function("av_node_step")

    @classmethod
    def from_prepared(cls, root, metadata, tissue_capacitance, stimulus_nodes, **kwargs):
        path = Path(root) / SENSOR_FILE
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sensor_sha256"]:
            raise ValueError("AV sensor artifact hash differs from prepared metadata")
        with np.load(path) as data:
            nodes = data["sensor_nodes"]
        capacitance = np.asarray(tissue_capacitance, dtype=np.float64)
        if nodes.dtype.kind not in "iu" or (nodes < 0).any() or (nodes >= len(capacitance)).any():
            raise ValueError("AV sensor node outside tissue capacitance")
        return cls(metadata, nodes, capacitance[nodes], stimulus_nodes, **kwargs)

    def step(self, time_s, tissue_voltage, stimulation, cable_voltage):
        for values, maximum in (
            (tissue_voltage, self.sensor_max),
            (stimulation, self.stimulus_max),
            (cable_voltage, self.stimulus_max),
        ):
            if (
                values.ndim != 1
                or values.numel() <= maximum
                or values.device != self.device
                or values.dtype != torch.float64
                or not values.is_contiguous()
            ):
                raise ValueError(
                    "AV voltage/stimulation must be matching contiguous CUDA float64 vectors"
                )
        cp = self.cp
        stream = torch.cuda.current_stream(self.device)
        tensors = (
            self.sensor,
            self.weights,
            tissue_voltage,
            self.coefficients,
            self.state,
            self.stimulus,
            stimulation,
            cable_voltage,
        )
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(stream.cuda_stream),
        ):
            self.kernel(
                (1,),
                (32,),
                (
                    np.int32(len(self.sensor)),
                    np.int32(len(self.stimulus)),
                    np.float64(time_s),
                    np.float64(self.duration_s),
                    np.float64(self.amplitude),
                    *(cp.from_dlpack(t) for t in tensors),
                    np.float64(self.cutoff_v),
                ),
            )
        for value in tensors:
            value.record_stream(stream)

    def state_dict(self):
        return {
            "model": MODEL,
            "sensor_sha256": self.metadata["sensor_sha256"],
            "state": self.state,
        }

    def report(self):
        """Read history only at the existing accepted-step reporting boundary."""
        values = self.state.detach().cpu().tolist()
        return {
            "model": MODEL,
            **{
                name: float(value) if math.isfinite(value) else None
                for name, value in zip(STATE_FIELDS, values, strict=True)
            },
        }

    def load_state_dict(self, saved):
        if saved["model"] != MODEL or saved["sensor_sha256"] != self.metadata["sensor_sha256"]:
            raise ValueError("Checkpoint AV sensor/model differs; cannot reinterpret nodal history")
        state = saved["state"]
        if state.shape != self.state.shape or state.dtype != torch.float64:
            raise ValueError("Checkpoint AV state shape/dtype differs")
        self.state.copy_(state.to(self.device))


def default_config_path():
    return Path(__file__).with_name("configs") / "av_node_v1.json"


def load_config(path=None):
    path = default_config_path() if path is None else Path(path)
    config = json.loads(path.read_text())
    if (
        set(config) != {"schema", "name", "model", "provenance", "parameters", "sensor"}
        or config["schema"] != 1
        or config["model"] != MODEL
    ):
        raise ValueError("Invalid AV node configuration schema/model")
    AVParameters(**config["parameters"])
    sensor = config["sensor"]
    if set(sensor) != {"radius_mm", "max_his_distance_mm", "minimum_nodes"}:
        raise ValueError("AV sensor needs radius_mm, max_his_distance_mm and minimum_nodes")
    if (
        not 0 < sensor["radius_mm"] <= 5
        or not sensor["radius_mm"] < sensor["max_his_distance_mm"] <= 30
        or isinstance(sensor["minimum_nodes"], bool)
        or not isinstance(sensor["minimum_nodes"], int)
        or sensor["minimum_nodes"] < 1
    ):
        raise ValueError("Invalid AV sensor geometry bounds")
    return config
