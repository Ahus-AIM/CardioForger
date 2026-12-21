"""Passive immutable-weight ECG projection, without simulation state mutation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cardioforger.ecg.prepare import array_hash


class ECGProjector:
    def __init__(self, prepared, *, device="cpu", precision="float64"):
        root = Path(prepared)
        self.metadata = json.loads((root / "metadata.json").read_text())
        if self.metadata.get("schema") != 1:
            raise ValueError("Unsupported prepared ECG schema")
        weights = np.load(root / "weights.npy", allow_pickle=False)
        if (
            weights.shape != tuple(self.metadata["shape"])
            or array_hash(weights) != self.metadata["weights_sha256"]
        ):
            raise ValueError("Stale/truncated ECG weights")
        if weights.shape[0] != 8 or not np.isfinite(weights).all():
            raise ValueError("Prepared ECG must have eight finite independent lead rows")
        if precision not in ("float64", "float32"):
            raise ValueError("ECG projection supports explicit float64/float32 only")
        self.weights = torch.tensor(weights, device=device, dtype=getattr(torch, precision))
        self.prepared_hash = hashlib.sha256((root / "metadata.json").read_bytes()).hexdigest()
        self.node_count = weights.shape[1]
        self._validated_source = None

    def validate_source(self, electrical):
        """One-time enabled setup boundary; reject wrong node order before stepping."""
        if self._validated_source is electrical:
            return
        provenance = self.metadata["provenance"]
        if "native_points_order_sha256" not in provenance:
            raise ValueError("Prepared ECG lacks native node-order identity; reprepare weights")
        points = electrical.points.detach().cpu().numpy()
        native = points.astype(provenance["native_points_dtype"])
        if array_hash(native) != provenance["native_points_order_sha256"]:
            raise ValueError("ECG source node ordering/geometry differs")
        expected = dict(provenance["electrical_metadata"])
        actual = dict(electrical.metadata)
        for item in (expected, actual):
            for key in (
                "sr_release_mode",
                "sr_release_policy",
                "dt_seconds",
                "prepared_dt_seconds",
                "experimental_time_integration",
                "cell_fixtures",
                # Lead fields depend on geometry and conductivity, not on stimulus sites.
                "activation_sequence",
                # Nor on ionic execution scheduling.
                "resting_skip",
                "purkinje_iterations",
                # Nor on ionic parameters of opt-in ischaemia populations (lead weights keep
                # the prepared conductivity).
                "ischaemia",
                "ischaemia_populations",
            ):
                item.pop(key, None)
        if actual != expected or electrical.voltage.shape != (self.node_count,):
            raise ValueError("ECG source electrical metadata/node count differs")
        if electrical.voltage.device != self.weights.device:
            raise ValueError("ECG projector and source must share a device")
        self._validated_source = electrical

    def project(self, voltage_v):
        if voltage_v.shape != (self.node_count,) or voltage_v.device != self.weights.device:
            raise ValueError("ECG voltage node ordering/device differs from prepared weights")
        voltage = voltage_v.to(dtype=self.weights.dtype)
        # The continuous source depends only on grad(Vm). Fix its constant gauge
        # explicitly, including when weights are narrowed to FP32.
        return self.weights @ (voltage - voltage[0])
