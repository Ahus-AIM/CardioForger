"""Device-only geometry flags for explicit FULL-feedback acceptance boundaries.

The source kernel's identity-deformation fallback stays available to raw advance
calls. A public accepted step rejects that substituted electrical operator unless the
heart's ``InvalidDeformationPolicy`` (``coupling.invalid_deformation``) logs it.
"""

from numbers import Integral

import torch

FEEDBACK_LABELS = (
    "feedback_reference_invalid_count",
    "feedback_current_invalid_deformation_count",
    "feedback_missing_csr_entry_count",
    "feedback_unknown_invalid_flag_count",
    "feedback_current_unevaluated_count",
)


def validate_feedback_layout(feedback, like):
    """Check metadata before mutation, without inspecting device flag values."""
    if feedback is None:
        return
    assembler = getattr(feedback, "assembler", None)
    if assembler is None:
        raise ValueError("Feedback validity requires its assembler and evaluated flags")
    count = getattr(assembler, "count", None)
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError("Feedback validity requires a nonnegative integer assembler.count")
    for name in ("reference_invalid_elements", "invalid_elements"):
        flags = getattr(assembler, name, None)
        if (
            not isinstance(flags, torch.Tensor)
            or flags.ndim != 1
            or flags.device != like.device
            or flags.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64)
            or flags.shape != (count,)
        ):
            raise ValueError(f"Feedback validity requires matching device integer flags: {name}")
    if not isinstance(getattr(assembler, "_mass_initialized", None), bool):
        raise ValueError("Feedback validity requires its current-operator evaluation marker")


def feedback_admissibility_counts(feedback, like, *, require_current=False):
    """Return integer reductions on the input device; never copy flags to the CPU.

    Current flags use source kernel codes 0=valid, 1=invalid F, 2=missing CSR slot.
    Before the first update their torch.empty storage must not be read. Reference
    flags have already been evaluated by construction and are always checked.
    """
    validate_feedback_layout(feedback, like)
    zero = torch.zeros((), dtype=torch.int64, device=like.device)
    if feedback is None:
        return torch.stack((zero,) * len(FEEDBACK_LABELS))
    assembler = feedback.assembler
    reference = (assembler.reference_invalid_elements != 0).sum()
    if not assembler._mass_initialized:
        unevaluated = zero + int(require_current)
        return torch.stack((reference, zero, zero, zero, unevaluated))
    flags = assembler.invalid_elements
    return torch.stack(
        (
            reference,
            (flags == 1).sum(),
            (flags == 2).sum(),
            ((flags != 0) & (flags != 1) & (flags != 2)).sum(),
            zero,
        )
    )


def current_invalid_deformation_cells(feedback):
    """Copy the invalid-F cell numbers to the CPU. Call only when the count is nonzero."""
    return (feedback.assembler.invalid_elements == 1).nonzero().flatten().cpu().tolist()


def feedback_health_fields(feedback, counts):
    """Describe already transferred reductions; callers own the report boundary."""
    fields = dict(zip(FEEDBACK_LABELS, map(int, counts), strict=True))
    fields.update(
        feedback_enabled=feedback is not None,
        feedback_current_evaluated=feedback is not None and feedback.assembler._mass_initialized,
        feedback_flags_pass=all(value == 0 for value in counts),
        feedback_validity_scope=(
            "Reference and last assembled feedback geometry/CSR flags; no global "
            "intersection certificate or endpoint geometry reassembly. Current flags "
            "are unevaluated before the first feedback update."
        ),
    )
    return fields
