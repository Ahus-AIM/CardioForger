"""Pinned numerical kernels for the one-step preparation (````).

``PINNED`` selects the AVX2/FMA3 (x86-64-v3) kernels of NumPy and torch/MKL on every machine
that has them, so an AVX-512 workstation computes what an AVX2 desktop does, and OpenBLAS's
SSE (Nehalem) kernels, which every x86-64-v2 CPU runs: OpenBLAS 0.3.34 forced to its AVX2
``Haswell`` or ``Zen`` kernels segfaults in DGEMM on this Zen 5 machine. The thread
counts are fixed too, because threaded LAPACK and torch reductions split their sums by thread
count. The variables are read
when the libraries load, so ``pin_environment`` must run before NumPy, SciPy or torch are
imported (the script does it first; ``cardioforger`` imports both). ``effective`` reports
what the loaded libraries actually use; ``core.prepare_all`` records it per stage and refuses to
build when it differs from the pin.

This module imports nothing outside the standard library at load time.
"""

import ctypes
import os
import platform

# NumPy 2.5 dispatch targets above x86-64-v3; disabling one the CPU lacks is a no-op.
NUMPY_DISABLED = "X86_V4 AVX512_ICL AVX512_SPR"
# Threads of the numerical libraries: fixed, so that ``--threads`` (cKDTree and TetGen-free
# parallel work) never changes a float. One thread also removes OpenMP scheduling order.
NUMERIC_THREADS = 1
PINNED = {
    "NPY_DISABLE_CPU_FEATURES": NUMPY_DISABLED,
    "OPENBLAS_CORETYPE": "Nehalem",
    "MKL_CBWR": "AVX2",
    "ATEN_CPU_CAPABILITY": "avx2",
    "ONEDNN_MAX_CPU_ISA": "AVX2",
    "OPENBLAS_NUM_THREADS": str(NUMERIC_THREADS),
    "OMP_NUM_THREADS": str(NUMERIC_THREADS),
    "MKL_NUM_THREADS": str(NUMERIC_THREADS),
    # No float depends on it. On a busy host, huge-page requests for NumPy's large arrays stall in
    # the kernel: 56 s of electrical remodeling took over 20 min, almost all of it system time.
    "NUMPY_MADVISE_HUGEPAGE": "0",
}
# What ``effective`` must report under the pin.
EXPECTED = {
    "numpy_x86_v3": True,
    "numpy_x86_v4": False,
    "openblas_cores": ["Nehalem"],
    "torch_cpu_capability": "AVX2",
    "torch_threads": NUMERIC_THREADS,
}


def supported():
    """None when this machine can run the pinned kernels, else the reason it cannot."""
    if platform.machine() not in ("x86_64", "AMD64"):
        return f"{platform.machine()} is not x86-64: the pinned kernels are x86-64-v3"
    try:
        flags = next(
            line.split(":", 1)[1].split()
            for line in open("/proc/cpuinfo")  # noqa: SIM115
            if line.startswith("flags")
        )
    except (OSError, StopIteration):
        return None
    missing = [f for f in ("avx2", "fma", "bmi2") if f not in flags]
    return f"CPU lacks {' '.join(missing)} (x86-64-v3)" if missing else None


def pin_environment(environ=None):
    """Set ``PINNED`` in ``environ`` (default ``os.environ``); returns the previous values of
    the variables it changed."""
    environ = os.environ if environ is None else environ
    changed = {k: environ.get(k) for k, v in PINNED.items() if environ.get(k) != v}
    environ.update(PINNED)
    return changed


def _openblas_cores():
    cores = []
    try:
        with open("/proc/self/maps") as maps:
            libraries = sorted({line.split()[-1] for line in maps if "openblas" in line.lower()})
    except OSError:
        return cores
    for path in libraries:
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        for symbol in (
            "scipy_openblas_get_corename64_",
            "scipy_openblas_get_corename",
            "openblas_get_corename64_",
            "openblas_get_corename",
        ):
            function = getattr(library, symbol, None)
            if function is not None:
                function.restype = ctypes.c_char_p
                cores.append(function().decode())
                break
    return sorted(set(cores))


def effective():
    """Kernels and threads the loaded NumPy, SciPy (OpenBLAS) and torch use in this process."""
    import numpy as np
    import scipy.linalg  # noqa: F401  (loads SciPy's OpenBLAS)
    import torch
    from numpy._core._multiarray_umath import __cpu_features__ as features

    return {
        "numpy": np.__version__,
        "numpy_x86_v3": bool(features.get("X86_V3")),
        "numpy_x86_v4": bool(features.get("X86_V4")),
        "openblas_cores": _openblas_cores(),
        "torch": torch.__version__.split("+")[0],
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "environment": {k: os.environ.get(k) for k in PINNED},
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        # NumPy's x86-64-v3 exp/log/arctan2/power fall back to the C library's libm
        "libc": "-".join(platform.libc_ver()),
        "python": platform.python_version(),
    }


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as info:
            return next(
                (line.split(":", 1)[1].strip() for line in info if line.startswith("model name")),
                None,
            )
    except OSError:
        return None


def mismatches(state):
    """Entries of ``state`` (from :func:`effective`) that differ from the pin."""
    out = {k: state.get(k) for k, v in EXPECTED.items() if state.get(k) != v}
    env = {k: v for k, v in state.get("environment", {}).items() if v != PINNED[k]}
    if env:
        out["environment"] = env
    return out
