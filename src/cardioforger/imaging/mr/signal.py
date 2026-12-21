"""Signal models: (proton density, T1, T2, sequence timing) -> steady-state signal.

A model is an elementwise torch function registered in ``SIGNAL_MODELS`` under the
sequence name used by ``MRProtocol.sequence``. New sequences (spoiled GRE, inversion
recovery, TSE) add an entry here and a name to ``protocol.SEQUENCES``; the k-space and
slab modules do not depend on the model.
"""

import torch


def bssfp_steady_state(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, *, backend="auto"):
    """On-resonance balanced SSFP steady-state magnitude (arbitrary units).

    E1 = exp(-TR/T1), E2 = exp(-TR/T2), a = flip angle,
    S = pd * sin(a) * (1 - E1) / (1 - (E1 - E2) cos(a) - E1 E2) * exp(-TE/T2).

    CUDA uses stable FP32 expm1 arithmetic without full-vector temporaries.
    ``backend="torch"``, CPU and autograd retain the original FP64 reference.

    Not modeled: off-resonance banding (the response is the on-resonance value
    everywhere), flow and inflow, magnetisation-transfer, transient approach to steady
    state, and T2* effects. The echo factor exp(-TE/T2) is an assumption for the
    TE = TR/2 echo of a balanced sequence. Works elementwise on tensors or floats.
    """
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("signal backend must be auto, torch or fused")
    cuda = any(isinstance(v, torch.Tensor) and v.is_cuda for v in (pd, t1_ms, t2_ms))
    if backend == "fused" or (backend == "auto" and cuda):
        from cardioforger.imaging.mr import signal_cuda

        if signal_cuda.eligible(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg):
            return signal_cuda.evaluate(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg)
        if backend == "fused":
            raise ValueError("fused signal needs CUDA float32/float64 vectors without autograd")
    pd, t1_ms, t2_ms = (torch.as_tensor(v, dtype=torch.float64) for v in (pd, t1_ms, t2_ms))
    angle = torch.deg2rad(torch.as_tensor(flip_deg, dtype=torch.float64))
    e1 = torch.exp(-tr_ms / t1_ms)
    e2 = torch.exp(-tr_ms / t2_ms)
    denominator = 1 - (e1 - e2) * torch.cos(angle) - e1 * e2
    return pd * torch.sin(angle) * (1 - e1) / denominator * torch.exp(-te_ms / t2_ms)


bssfp_steady_state.formula = (
    "S = pd sin(a) (1 - E1) / (1 - (E1 - E2) cos(a) - E1 E2) exp(-TE/T2), "
    "E1 = exp(-TR/T1), E2 = exp(-TR/T2); on resonance"
)


def bssfp_flow(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, *, backend="auto"):
    """Static-tissue signal of ``bssfp_flow``: the steady-state bSSFP signal.

    The flow factors (inflow replacement and intravoxel dephasing) act on voxels that carry
    a velocity and need the through-plane velocity and its gradient, so they are applied to
    the signal volume by ``flow.apply_flow_factors``, not elementwise here. Stationary
    tissue and blood without a flow field keep this value.
    """
    return bssfp_steady_state(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, backend=backend)


bssfp_flow.formula = (
    bssfp_steady_state.formula + "; where blood carries a saved velocity v: "
    "S' = S + (pd sin(a) - S) f, f = clamp(|v_n| t_inflow / slice_thickness, 0, 1) "
    "(first-order inflow replacement, v_n through-plane), then S'' = S' exp(-(dv / v_dephase)^2), "
    "dv = |grad v|_F * raster spacing (first-order intravoxel velocity spread)"
)


def phase_contrast(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, *, backend="auto"):
    """Magnitude model of ``pc``: the on-resonance bSSFP steady state (a stand-in).

    Real phase-contrast imaging uses a (spoiled) gradient echo; here the magnitude contrast
    reuses the bSSFP model so that tissue contrast is unchanged and only the velocity-encoded
    phase (added per spin or voxel by the renderer from the saved velocity) is new.
    """
    return bssfp_steady_state(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, backend=backend)


phase_contrast.formula = (
    bssfp_steady_state.formula + "; phase-contrast: spin signal x exp(i pi v_enc / venc) per "
    "encoding, phase difference against a zero-moment reference encoding (stand-in magnitude "
    "model, not a spoiled gradient echo)"
)


def pulse_reference(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, *, backend="auto"):
    """Single-excitation reference for noise units, never the pulse-program image."""
    value = torch.as_tensor(pd, dtype=torch.float64)
    return (
        value
        * torch.sin(torch.deg2rad(torch.as_tensor(flip_deg)))
        * torch.exp(-torch.as_tensor(te_ms) / torch.as_tensor(t2_ms))
    )


pulse_reference.formula = (
    "PD sin(flip) exp(-TE/T2): noise reference only; image uses RF event history"
)


SIGNAL_MODELS = {
    "bssfp": bssfp_steady_state,
    "bssfp_flow": bssfp_flow,
    "pc": phase_contrast,
    "pulse": pulse_reference,
}

OFF_RESONANCE_FORMULA = (
    "off-resonance bSSFP, alternating 0/pi RF, matrix steady state: demodulated per-TR map "
    "M+ = Rx(a) [Z(pi) Rz(theta) diag(E2, E2, E1) M+ + (0, 0, pd (1 - E1))], theta = 2 pi df TR, "
    "solved exactly (3x3 linear system); read at TE after Rz(2 pi df TE) and exp(-TE/T2); "
    "S = -my + i mx (positive real on resonance, equal to the closed form)"
)
_SOLVE_CHUNK = 1 << 20


def _rotz(theta, mx, my):
    c, s = torch.cos(theta), torch.sin(theta)
    return c * mx - s * my, s * mx + c * my


def bssfp_steady_state_vector(pd, t1_ms, t2_ms, tr_ms, flip_deg, offres_hz=0.0):
    """Demodulated post-pulse steady-state magnetisation M+ (..., 3) of off-resonance bSSFP.

    Inputs broadcast to a common shape; float64; solved in chunks so a volume does not need a
    huge batched matrix. Conventions: see ``OFF_RESONANCE_FORMULA``.
    """
    inputs = (pd, t1_ms, t2_ms, offres_hz, flip_deg)
    device = next((v.device for v in inputs if isinstance(v, torch.Tensor)), torch.device("cpu"))
    pd, t1, t2, df, angle = torch.broadcast_tensors(
        *(torch.as_tensor(v, dtype=torch.float64, device=device) for v in inputs)
    )
    device = pd.device
    shape = pd.shape
    angle = torch.deg2rad(angle)
    out = torch.empty((pd.numel(), 3), dtype=torch.float64, device=device)
    flat = [x.reshape(-1) for x in (pd, t1, t2, df, angle)]
    for start in range(0, pd.numel(), _SOLVE_CHUNK):
        sl = slice(start, start + _SOLVE_CHUNK)
        m0, a1, a2, f, angle_chunk = (x[sl] for x in flat)
        ca, sa = torch.cos(angle_chunk), torch.sin(angle_chunk)
        e1, e2 = torch.exp(-tr_ms / a1), torch.exp(-tr_ms / a2)
        theta = 2 * torch.pi * f * (tr_ms * 1e-3)
        c, s = torch.cos(theta), torch.sin(theta)
        zero = torch.zeros_like(c)
        one = torch.ones_like(c)
        # A = Z(pi) Rz(theta) diag(E2, E2, E1); rows (x, y, z)
        a = torch.stack(
            (-e2 * c, e2 * s, zero, -e2 * s, -e2 * c, zero, zero, zero, e1), -1
        ).reshape(-1, 3, 3)
        rx = torch.stack((one, zero, zero, zero, ca * one, -sa * one, zero, sa * one, ca * one), -1)
        rx = rx.reshape(-1, 3, 3)
        b = torch.stack((zero, zero, m0 * (1 - e1)), -1)[..., None]
        system = torch.eye(3, dtype=torch.float64, device=device) - rx @ a
        out[sl] = torch.linalg.solve(system, rx @ b)[..., 0]
    return out.reshape(*shape, 3)


def bssfp_off_resonance(pd, t1_ms, t2_ms, tr_ms, te_ms, flip_deg, offres_hz):
    """Complex off-resonance bSSFP signal at TE (see ``OFF_RESONANCE_FORMULA``), complex128.

    Zero offset reproduces ``bssfp_steady_state``; the magnitude is periodic in
    1 / TR with the pass band at zero offset and the band null at 1 / (2 TR).
    """
    m = bssfp_steady_state_vector(pd, t1_ms, t2_ms, tr_ms, flip_deg, offres_hz)
    t2 = torch.as_tensor(t2_ms, dtype=torch.float64)
    df = torch.as_tensor(offres_hz, dtype=torch.float64)
    decay = torch.exp(-te_ms / t2)
    mx, my = _rotz(2 * torch.pi * df * (te_ms * 1e-3), m[..., 0] * decay, m[..., 1] * decay)
    return torch.complex(-my, mx)


bssfp_off_resonance.formula = OFF_RESONANCE_FORMULA
