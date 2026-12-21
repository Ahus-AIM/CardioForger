"""Differentiable proton-density calibration of a fixed MR acquisition."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProtonDensityResult:
    kspace: torch.Tensor
    cine: torch.Tensor


class PreparedProtonDensityBasis:
    """Owned fixed-source complex components; every call builds a fresh graph.

    Inputs have shape ``(coils, phases, rows, columns)``. Components contain the
    signal at their respective *reference* proton densities. The noise component
    contains the exact reference realization, before coil combination. All other
    signals remain in ``reference_kspace``. The caller must independently qualify
    the components against the original renderer, including transported blood,
    fallback, texture, ownership, coil and noise semantics.

    Original MR noise scales with the on-resonance myocardial reference signal.
    Its amplitude thus scales as ``PD_myo / PD_myo0 * noise / noise0``. Random
    draws are fixed during calibration; new noise seeds are a separate check.
    """

    def __init__(
        self,
        reference_kspace: torch.Tensor,
        components: Mapping[str, torch.Tensor],
        reference_pd_relative: Mapping[str, float],
        noise_kspace: torch.Tensor,
        reference_noise_relative: float,
        *,
        noise_reference_role: str = "myocardium",
    ):
        if (
            reference_kspace.ndim != 4
            or not reference_kspace.is_complex()
            or min(reference_kspace.shape) < 1
        ):
            raise ValueError("Reference is complex (coils, phases, rows, columns)")
        if not components or set(components) != set(reference_pd_relative):
            raise ValueError("Every component requires exactly one reference proton density")
        if noise_reference_role not in components:
            raise ValueError("The noise-reference material must have its own component")
        if any(not 0 < float(v) <= 1 for v in reference_pd_relative.values()):
            raise ValueError("Reference proton densities must be in (0, 1]")
        values = [*reference_pd_relative.values(), reference_noise_relative]
        if any(not 0 < float(v) < float("inf") for v in values):
            raise ValueError("Reference proton densities and noise must be finite and positive")
        for value in (*components.values(), noise_kspace):
            if (
                value.shape != reference_kspace.shape
                or value.dtype != reference_kspace.dtype
                or value.device != reference_kspace.device
            ):
                raise ValueError("All complex components must match reference shape/dtype/device")
        buffers = {"reference": reference_kspace, "noise": noise_kspace, **components}
        if any(not bool(torch.isfinite(v).all()) for v in buffers.values()):
            raise ValueError("Complex acquisition components must be finite")
        if "reference" in components or "noise" in components:
            raise ValueError("Material names reference and noise are reserved")
        self.device = reference_kspace.device
        self.role_names = tuple(sorted(components))
        self.reference_pd_relative = tuple(float(reference_pd_relative[n]) for n in self.role_names)
        self.reference_noise_relative = float(reference_noise_relative)
        self.noise_reference_index = self.role_names.index(noise_reference_role)
        self._buffers = {k: v.detach().clone() for k, v in buffers.items()}
        self._versions = {k: v._version for k, v in self._buffers.items()}
        self._ready = None
        if self.device.type == "cuda":
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.device))

    def controls(self):
        """Fresh real controls; vector order is ``role_names``."""
        dtype = self._buffers["reference"].real.dtype
        return {
            "pd_relative": torch.tensor(
                self.reference_pd_relative, dtype=dtype, device=self.device
            ),
            "noise_relative": torch.tensor(
                self.reference_noise_relative, dtype=dtype, device=self.device
            ),
        }

    def __call__(
        self,
        pd_relative: torch.Tensor,
        noise_relative: torch.Tensor,
        *,
        phase_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> ProtonDensityResult:
        for key, value in self._buffers.items():
            if value._version != self._versions[key]:
                raise RuntimeError("Prepared MR k-space components were mutated")
        if pd_relative.shape != (len(self.role_names),) or noise_relative.numel() != 1:
            raise ValueError("One proton density per role and one scalar noise level are required")
        for value in (pd_relative, noise_relative):
            if value.device != self.device or value.is_complex() or not value.is_floating_point():
                raise ValueError("Controls must be real floating tensors on the prepared device")
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError("Proton densities and noise must be finite and nonnegative")
        if bool(((pd_relative <= 0) | (pd_relative > 1)).any()):
            raise ValueError("Proton densities must be in (0, 1]")
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._ready)
            for value in self._buffers.values():
                value.record_stream(stream)
        selection = None
        if phase_indices is not None:
            selection = torch.as_tensor(phase_indices, dtype=torch.int64, device=self.device)
            phases = self._buffers["reference"].shape[1]
            if (
                selection.ndim != 1
                or not selection.numel()
                or bool(((selection < 0) | (selection >= phases)).any())
            ):
                raise ValueError("Phase selection must contain valid phase indices")

        def selected(value):
            return value if selection is None else value.index_select(1, selection)

        reference_pd = pd_relative.new_tensor(self.reference_pd_relative)
        ratios = pd_relative / reference_pd
        kspace = selected(self._buffers["reference"])
        # Anchoring at the saved acquisition avoids cancellation at baseline.
        for index, role in enumerate(self.role_names):
            kspace = kspace + (ratios[index] - 1) * selected(self._buffers[role])
        noise_ratio = (
            ratios[self.noise_reference_index]
            * noise_relative.reshape(())
            / self.reference_noise_relative
        )
        kspace = kspace + (noise_ratio - 1) * selected(self._buffers["noise"])
        channels = torch.fft.ifft2(kspace, norm="ortho")
        cine = channels.abs().pow(2).sum(0).sqrt()
        return ProtonDensityResult(kspace, cine)
