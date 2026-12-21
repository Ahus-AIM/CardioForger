"""Native float64 Karlsruhe ionic equations, with Torch/CuPy zero-copy launches.

Parameters and lookup tables must be exported by the pinned upstream C++ code.
The binary fixture also contains independent CPU one-step reference states.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardioforger.electrical.ghk import ionic_cuda_source, validate_ghk_mode
from cardioforger.electrical.ischaemia import ischaemia_source


def supported_ionic_timestep(value):
    """Explicit alternative steps; each requires matching independently generated tables."""
    value = float(value)
    if math.isfinite(value):
        for candidate in (2.5e-6, 5e-6, 1e-5, 2e-5, 4e-5):
            if math.isclose(value, candidate, rel_tol=1e-12):
                return candidate
    raise ValueError("Supported ionic study timesteps are 2.5, 5, 10, 20 and 40 microseconds")


@dataclass
class CellData:
    model: str
    parameters: np.ndarray
    tables: np.ndarray
    initial_state: np.ndarray
    initial_voltage: float
    references: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path, model):
        metadata = json.loads(Path(__file__).with_name(f"ionic_{model}.json").read_text())
        sidecar = Path(path).with_suffix(".json")
        if sidecar.exists():
            provenance = json.loads(sidecar.read_text())
            if provenance.get("model") != model or any(
                provenance.get(key) != metadata[key] for key in ("source_revision", "source_sha256")
            ):
                raise ValueError("Ionic fixture provenance does not match the pinned source model")
            metadata["dt_seconds"] = supported_ionic_timestep(provenance["dt_seconds"])
            metadata["fixture_provenance"] = provenance
        values = np.fromfile(path, dtype="<f8")
        if len(values) < 4 or tuple(values[:3]) != (4000, 10, 200):
            raise ValueError("Invalid upstream ionic fixture header")
        nparams = len(metadata["parameters"]) + len(metadata["scalar_members"])
        ntables, nstates = len(metadata["tables"]), len(metadata["states"])
        expected = 4 + nparams + ntables * 4000 + nstates + 8 * (4 + nstates)
        if values.size != expected:
            raise ValueError(f"Invalid ionic fixture length: {values.size} != {expected}")
        pos = 4
        parameters = values[pos : pos + nparams].copy()
        pos += nparams
        tables = values[pos : pos + ntables * 4000].reshape(ntables, 4000).copy()
        pos += ntables * 4000
        initial = values[pos : pos + nstates].copy()
        references = values[pos + nstates :].reshape(8, 4 + nstates).copy()
        return cls(model, parameters, tables, initial, float(values[3]), references, metadata)


_SPECIALIZED = (
    "specialized",
    "specialized_scheduled",
    "mixed_rates",
    "experimental_algebra",
    "experimental_algebra_pow8_fma",
    "experimental_voltage_rates",
    "experimental_voltage_rates_masked",
    "experimental_rational",
    "experimental_rational_fast",
    "selective_fp32",
)


class IonicPopulation:
    """A population sharing parameters, with mutable SoA state on one GPU.

    Voltages are volts; free calcium is millimolar; Ca_TRPN is fractional occupancy. The tables use
    10 microseconds; other timesteps require independently regenerated tables at the population's
    configured timestep.

    ``selective_fp32`` (:mod:`ionic_fp32`) kernels take a node index (``launch``)
    and keep OHara voltage gates in a float32 mirror: their FP64 state rows are
    current only after ``publish_state``; ``refresh_gates`` reloads the mirror
    after any other write to ``state``.
    """

    def __init__(
        self,
        data,
        count,
        device="cuda:0",
        *,
        dt_seconds=None,
        sr_release_mode="upstream",
        ghk_mode="upstream",
        execution_backend="generic",
    ):
        validate_ghk_mode(ghk_mode, model=data.model)
        if execution_backend not in ("generic", *_SPECIALIZED):
            raise ValueError(
                "Ionic execution backend must be generic, specialized, specialized_scheduled, "
                "mixed_rates, experimental_algebra, experimental_algebra_pow8_fma or "
                "experimental_voltage_rates, experimental_voltage_rates_masked, "
                "experimental_rational(_fast) or selective_fp32"
            )
        if execution_backend == "mixed_rates" and ghk_mode != "upstream":
            raise ValueError("Experimental mixed_rates currently requires upstream GHK")
        if execution_backend == "selective_fp32" and ghk_mode != "upstream":
            raise ValueError("selective_fp32 ionic kernels require the upstream GHK policy")
        self.execution_backend = execution_backend
        import cupy as cp

        self.data = data
        if sr_release_mode not in ("upstream", "conservative"):
            raise ValueError("SR release mode must be upstream or conservative")
        if data.model != "ohara" and sr_release_mode != "upstream":
            raise ValueError("Conservative SR release is defined only for OHara cells")
        self.sr_release_mode = sr_release_mode
        self.ghk_mode = ghk_mode
        self.dt_seconds = supported_ionic_timestep(
            data.metadata["dt_seconds"] if dt_seconds is None else dt_seconds
        )
        if self.dt_seconds != data.metadata["dt_seconds"]:
            raise ValueError(
                "Ionic timestep requires matching independently generated lookup tables"
            )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The electrophysiology port requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.count = int(count)
        self.ischaemia_fields = None
        fields = data.metadata.get("ischaemia_fields")
        if fields is not None:
            # Opt-in per-node ischaemia (electrical/ischaemia.py); absent otherwise.
            if fields.shape[1] != self.count:
                raise ValueError("Per-node ischaemia fields do not match the population size")
            self.ischaemia_fields = torch.as_tensor(fields, device=self.device).contiguous()
        self.node_indexed = execution_backend == "selective_fp32"
        self.gate_mirror = None
        if self.node_indexed:
            self._init_selective_fp32(data, cp)
            return
        source = ionic_cuda_source(data.model, ghk_mode)
        algebra_rewrites = None
        voltage_rate_table = voltage_rate_identity = None
        if (
            execution_backend
            in (
                "experimental_voltage_rates",
                "experimental_voltage_rates_masked",
                "experimental_rational",
                "experimental_rational_fast",
            )
            and data.model == "ohara"
        ):
            if execution_backend in (
                "experimental_voltage_rates_masked",
                "experimental_rational",
                "experimental_rational_fast",
            ):
                from cardioforger.electrical.ionic_voltage_rate_mask import (
                    prepare_masked_voltage_rates as prepare_voltage_rates,
                )
            else:
                from cardioforger.electrical.ionic_voltage_rates import (
                    prepare_voltage_rates,
                )

            source, voltage_rate_table, voltage_rate_identity = prepare_voltage_rates(
                data, self.device, self.dt_seconds, ghk_mode=ghk_mode
            )
        if (
            execution_backend in ("experimental_algebra", "experimental_algebra_pow8_fma")
            and data.model == "ohara"
        ):
            from cardioforger.electrical.ionic_algebra import algebra_ohara_source

            source, algebra_rewrites = algebra_ohara_source(
                source, eighth_powers=execution_backend == "experimental_algebra_pow8_fma"
            )
        if execution_backend == "mixed_rates" and data.model == "ohara":
            from cardioforger.electrical.ionic_mixed_precision import mixed_ohara_source

            source = mixed_ohara_source(source)
        if execution_backend == "specialized_scheduled" and data.model == "ohara":
            from cardioforger.electrical.ionic_scheduling import (
                schedule_ohara_gate_state,
            )

            source = schedule_ohara_gate_state(source)
        if execution_backend in (
            "specialized",
            "specialized_scheduled",
            "mixed_rates",
            "experimental_algebra",
            "experimental_algebra_pow8_fma",
            "experimental_voltage_rates",
            "experimental_voltage_rates_masked",
            "experimental_rational",
            "experimental_rational_fast",
        ):
            from cardioforger.electrical.ionic_specialization import (
                specialize_parameters,
            )

            source = specialize_parameters(source, data.parameters)
        rational_rewrites = None
        if execution_backend in ("experimental_rational", "experimental_rational_fast"):
            from cardioforger.electrical.ionic_rational import rational_ionic_source

            source, rational_rewrites = rational_ionic_source(source, data.model)
        fast_rewrites = None
        if execution_backend == "experimental_rational_fast":
            from cardioforger.electrical.ionic_fast_math import fast_ionic_source

            source, fast_rewrites = fast_ionic_source(source, data.model)
        source = ischaemia_source(source, data)
        self.execution_metadata = {
            "backend": execution_backend,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "parameter_sha256": hashlib.sha256(data.parameters.tobytes()).hexdigest(),
            "precision": "FP64, --fmad=false; unchanged equations and tables",
        }
        if algebra_rewrites is not None:
            from cardioforger.electrical.ionic_algebra import (
                ALGEBRA_POLICY,
                ALGEBRA_POW8_FMA_POLICY,
                ALGEBRA_POW8_FMA_PRECISION,
                ALGEBRA_PRECISION,
            )

            pow8_fma = execution_backend == "experimental_algebra_pow8_fma"
            self.execution_metadata.update(
                precision=ALGEBRA_POW8_FMA_PRECISION if pow8_fma else ALGEBRA_PRECISION,
                experimental_arithmetic_policy=ALGEBRA_POW8_FMA_POLICY
                if pow8_fma
                else ALGEBRA_POLICY,
                algebra_rewrites=algebra_rewrites,
            )
        if voltage_rate_identity is not None:
            from cardioforger.electrical.ionic_voltage_rates import (
                VOLTAGE_RATE_POLICY,
                VOLTAGE_RATE_PRECISION,
            )

            self.execution_metadata.update(
                precision=VOLTAGE_RATE_PRECISION,
                experimental_arithmetic_policy=VOLTAGE_RATE_POLICY,
                voltage_rate_table=voltage_rate_identity,
            )
        if rational_rewrites is not None:
            from cardioforger.electrical.ionic_rational import (
                RATIONAL_POLICY,
                RATIONAL_PRECISION,
            )

            self.execution_metadata.update(
                precision=RATIONAL_PRECISION,
                experimental_arithmetic_policy=RATIONAL_POLICY,
                rational_rewrites=rational_rewrites,
            )
        if fast_rewrites is not None:
            from cardioforger.electrical.ionic_fast_math import (
                FAST_IONIC_POLICY,
                FAST_IONIC_PRECISION,
            )

            self.execution_metadata.update(
                precision=FAST_IONIC_PRECISION,
                experimental_arithmetic_policy=FAST_IONIC_POLICY,
                fast_rewrites=fast_rewrites,
            )
        if execution_backend == "mixed_rates":
            from cardioforger.electrical.ionic_mixed_precision import (
                MIXED_IONIC_POLICY,
                MIXED_IONIC_PRECISION,
            )

            self.execution_metadata.update(
                precision=(
                    MIXED_IONIC_PRECISION
                    if data.model == "ohara"
                    else "Unchanged FP64 specialized Courtemanche, --fmad=false"
                ),
                experimental_precision_policy=MIXED_IONIC_POLICY,
                mixed_rate_arithmetic=data.model == "ohara",
            )
        compile_options = (
            "--std=c++17",
            "--fmad=true"
            if execution_backend
            in (
                "experimental_algebra_pow8_fma",
                "experimental_voltage_rates",
                "experimental_voltage_rates_masked",
                "experimental_rational",
                "experimental_rational_fast",
            )
            and data.model == "ohara"
            else "--fmad=false",
        )
        if fast_rewrites is not None:
            from cardioforger.electrical.ionic_fast_math import FAST_IONIC_OPTIONS

            compile_options = FAST_IONIC_OPTIONS
        if execution_backend in (
            "experimental_algebra_pow8_fma",
            "experimental_voltage_rates",
            "experimental_voltage_rates_masked",
            "experimental_rational",
            "experimental_rational_fast",
        ):
            self.execution_metadata["compiler_options"] = list(compile_options)
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index or 0):
            self.module = cp.RawModule(
                code=source,
                options=compile_options,
            )
            self.kernel = self.module.get_function("ionic")
        self.parameters = torch.as_tensor(data.parameters, device=self.device)
        self._compiled_parameters = self.parameters
        self._compiled_parameter_version = self.parameters._version
        self.tables = (
            voltage_rate_table
            if voltage_rate_table is not None
            else torch.as_tensor(data.tables, device=self.device)
        )
        if voltage_rate_identity is not None:
            self._compiled_rate_table = self.tables
            self._compiled_rate_table_version = self.tables._version
        self.state = torch.as_tensor(data.initial_state, device=self.device)[:, None].repeat(
            1, count
        )
        self.voltage = torch.full(
            (count,), data.initial_voltage, dtype=torch.float64, device=self.device
        )
        self.stimulation = torch.zeros_like(self.voltage)
        self.stretch = torch.ones_like(self.voltage)
        self.output = torch.empty_like(self.voltage)
        self.cp = cp
        self._load_ischaemia_initial(data)

    def _init_selective_fp32(self, data, cp):
        from cardioforger.electrical.ionic_fp32 import (
            OHARA_GATES,
            SELECTIVE_FP32_OPTIONS,
            GateMirror,
            selective_fp32_metadata,
            selective_fp32_source,
            selective_fp32_tables,
        )

        source, transforms = selective_fp32_source(data)
        self.execution_metadata = selective_fp32_metadata(data, source, transforms)
        with torch.cuda.device(self.device), cp.cuda.Device(self.device.index or 0):
            self.module = cp.RawModule(code=source, options=SELECTIVE_FP32_OPTIONS)
            self.kernel = self.module.get_function("ionic")
        self.parameters = torch.as_tensor(data.parameters, device=self.device)
        self._compiled_parameters = self.parameters
        self._compiled_parameter_version = self.parameters._version
        self.tables = torch.as_tensor(selective_fp32_tables(data), device=self.device)
        self.state = torch.as_tensor(data.initial_state, device=self.device)[:, None].repeat(
            1, self.count
        )
        self.voltage = torch.full(
            (self.count,), data.initial_voltage, dtype=torch.float64, device=self.device
        )
        self.stimulation = torch.zeros_like(self.voltage)
        self.stretch = torch.ones_like(self.voltage)
        self.output = torch.empty_like(self.voltage)
        self.cp = cp
        self._load_ischaemia_initial(data)
        if data.model == "ohara":
            self.gate_mirror = GateMirror(self, OHARA_GATES)

    def _load_ischaemia_initial(self, data):
        """Per-cell pre-paced states of an opt-in per-node ischaemia population."""
        initial = data.metadata.get("ischaemia_initial")
        if initial is None:
            return
        initial = torch.as_tensor(initial, dtype=torch.float64, device=self.device)
        if initial.shape != (self.count, 1 + self.state.shape[0]):
            raise ValueError("Per-node ischaemia initial states do not match the population")
        self.voltage.copy_(initial[:, 0])
        self.state.copy_(initial[:, 1:].T)

    def refresh_gates(self):
        """Reload the float32 gate mirror if ``state`` was written or rebound elsewhere."""
        if self.gate_mirror is not None:
            self.gate_mirror.ensure()

    def publish_state(self):
        """Write the float32 gates into the FP64 state rows (interval ends)."""
        if self.gate_mirror is not None:
            self.gate_mirror.publish()

    def launch(self, voltage, stimulation, stretch, out, index=None):
        """One node-indexed update: read at and write ``out`` at ``index[i]`` (or ``i``).

        ``stimulation=None`` means zero stimulus. Call ``refresh_gates`` first; this
        launch itself only enqueues the kernel (graph-capture safe).
        """
        if not self.node_indexed:
            raise ValueError("Node-indexed launches require the selective_fp32 backend")
        if (
            self.parameters is not self._compiled_parameters
            or self.parameters._version != self._compiled_parameter_version
        ):
            raise ValueError("Specialized ionic parameters are immutable; rebuild the population")
        length = self.count if index is None else voltage.shape[0]
        for tensor in (voltage, stretch, out) + ((stimulation,) if stimulation is not None else ()):
            if (
                tensor.shape != (length,)
                or tensor.dtype != torch.float64
                or tensor.device != self.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("Ionic vectors must be contiguous float64 on the population GPU")
        if index is not None and (
            index.shape != (self.count,)
            or index.dtype != torch.int64
            or index.device != self.device
            or not index.is_contiguous()
        ):
            raise ValueError("Ionic node index must be contiguous int64 on the population GPU")
        mirror = self.gate_mirror
        pointers = (
            self.state,
            None if mirror is None else mirror.gates,
            index,
            self.parameters,
            self.tables,
            voltage,
            stimulation,
            stretch,
            out,
        )
        p = [np.uint64(0) if t is None else np.uint64(t.data_ptr()) for t in pointers]
        args = [np.int32(self.count), *p[:5], np.int32(4000), *p[5:8]]
        args.append(np.float64(self.dt_seconds))
        if self.data.model == "ohara":
            args.append(np.int32(self.sr_release_mode == "conservative"))
        args.append(p[8])
        if self.ischaemia_fields is not None:
            args.append(np.uint64(self.ischaemia_fields.data_ptr()))
        cp = self.cp
        with (
            cp.cuda.Device(self.device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            self.kernel(((self.count + 127) // 128,), (128,), tuple(args))

    def step(self, voltage=None, stimulation=None, stretch=None, dt_seconds=None):
        if self.execution_backend in _SPECIALIZED and (
            self.parameters is not self._compiled_parameters
            or self.parameters._version != self._compiled_parameter_version
        ):
            raise ValueError("Specialized ionic parameters are immutable; rebuild the population")
        if getattr(self, "_compiled_rate_table", None) is not None and (
            self.tables is not self._compiled_rate_table
            or self.tables._version != self._compiled_rate_table_version
        ):
            raise ValueError("Voltage-rate coefficients are immutable; rebuild the population")
        dt_seconds = self.dt_seconds if dt_seconds is None else dt_seconds
        if dt_seconds != self.dt_seconds:
            raise ValueError("The lookup tables require the population's configured timestep")
        voltage = self.voltage if voltage is None else voltage
        stimulation = self.stimulation if stimulation is None else stimulation
        stretch = self.stretch if stretch is None else stretch
        for value in (voltage, stimulation, stretch):
            if (
                value.shape != (self.count,)
                or value.device != self.device
                or value.dtype != torch.float64
                or not value.is_contiguous()
            ):
                raise ValueError(
                    "Cell inputs must be contiguous float64 vectors on the population GPU"
                )
        if self.node_indexed:
            self.refresh_gates()
            self.launch(voltage, stimulation, stretch, self.output)
            self.voltage, self.output = self.output, self.voltage
            return self.voltage
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index or 0),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            tensors = (self.state, self.parameters, self.tables)
            args = [np.int32(self.count), *(cp.from_dlpack(t) for t in tensors), np.int32(4000)]
            args.extend(cp.from_dlpack(t) for t in (voltage, stimulation, stretch))
            args.append(np.float64(dt_seconds))
            if self.data.model == "ohara":
                args.append(np.int32(self.sr_release_mode == "conservative"))
            args.append(cp.from_dlpack(self.output))
            if self.ischaemia_fields is not None:
                args.append(cp.from_dlpack(self.ischaemia_fields))
            self.kernel(((self.count + 127) // 128,), (128,), tuple(args))
        self.voltage, self.output = self.output, self.voltage
        return self.voltage

    @property
    def calcium(self):
        return self.state[self.data.metadata["states"].index("Ca_i")]

    @property
    def troponin_calcium(self):
        return self.state[self.data.metadata["states"].index("Ca_TRPN")]
