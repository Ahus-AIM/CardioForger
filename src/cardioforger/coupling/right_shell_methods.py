"""Adaptive integrators for the frozen-input tricuspid and pulmonary shell ODE."""

from pathlib import Path

import numpy as np

DEFAULT_RIGHT_SHELL_INTEGRATOR = "tsit5"
RIGHT_SHELL_INTEGRATORS = ("tsit5", "vern7", "esdirk547", "auto")
SHELL_RTOL = 1e-12
SHELL_SCALED_ATOL = 1e-14
_MOMENTUM_PREFIX = "Native I(Aeff), Borda(Aeff) and PulArtResist; "
DEFAULT_MOMENTUM = _MOMENTUM_PREFIX + "adaptive Tsit5 with joint volume/work stages"

_METHOD_IDENTITIES = {
    "vern7": "adaptive-cuda-vern7-endpoint-v1",
    "esdirk547": "adaptive-cuda-esdirk547-exact-stages-v1",
    "auto": "adaptive-cuda-tsit5-esdirk547-switch-v1",
}

_MOMENTUM_METHODS = {
    "vern7": "adaptive Vern7",
    "esdirk547": "adaptive ESDIRK547",
    "auto": "adaptive Tsit5/ESDIRK547 with stiffness switching",
}


def optional_identity(method):
    """Alternative method metadata. The default keeps its established checkpoint identity."""
    if method == DEFAULT_RIGHT_SHELL_INTEGRATOR:
        return {}
    return {
        "integrator": {
            "method": _METHOD_IDENTITIES[method],
            "rtol": SHELL_RTOL,
            "scaled_atol": SHELL_SCALED_ATOL,
        },
        "momentum": (
            f"{_MOMENTUM_PREFIX}{_MOMENTUM_METHODS[method]} with joint volume/work stages"
        ),
    }


# SUNDIALS v7.7.0 ARKODE_ESDIRK547L2SA2_7_4_5.
# https://sundials.readthedocs.io/en/v7.7.0/arkode/Butcher_link.html


def complete(times, tails, weights, embedded):
    rows = [(c - sum(row), *row) for c, row in zip(times, tails, strict=True)]
    n = len(weights)
    a = np.zeros((n, n))
    for i, row in enumerate((*rows, weights), 1):
        a[i, : len(row)] = row
    return a, np.array(weights), np.array(embedded)


def esdirk547():
    g = 23 / 125
    b = (
        -188593204321 / 4778616380481,
        2809310203510 / 10304234040467,
        1021729336898 / 2364210264653,
        870612361811 / 2470410392208,
        -1307970675534 / 8059683598661,
        g,
    )
    d = (
        -582099335757 / 7214068459310,
        615023338567 / 3362626566945,
        3192122436311 / 6174152374399,
        6156034052041 / 14430468657929,
        -1011318518279 / 9693750372484,
        1914490192573 / 13754262428401,
    )
    return complete(
        (
            46 / 125,
            7121331996143 / 11335814405378,
            49 / 353,
            3706679970760 / 5295570149437,
            347 / 382,
        ),
        (
            (g,),
            (791020047304 / 3561426431547, g),
            (-158159076358 / 11257294102345, -85517644447 / 5003708988389, g),
            (
                -1653327111580 / 4048416487981,
                1514767744496 / 9099671765375,
                14283835447591 / 12247432691556,
                g,
            ),
            (
                -4540011970825 / 8418487046959,
                -1790937573418 / 7393406387169,
                10819093665085 / 7266595846747,
                4109463131231 / 7386972500302,
                g,
            ),
        ),
        (1 - sum(b), *b),
        (1 - sum(d), *d),
    )


# Verner's 7(6) pair from OrdinaryDiffEqVerner, pinned at ace83e014.
# https://github.com/SciML/OrdinaryDiffEq.jl/blob/ace83e0140458338550e662329672dbba241dbd9/lib/OrdinaryDiffEqVerner/src/verner_tableaus.jl


VERN7_C = (
    0,
    0.005,
    0.10888888888888888,
    0.16333333333333333,
    0.4555,
    0.6095094489978381,
    0.884,
    0.925,
    1,
    1,
)


VERN7_A = (
    (),
    (0.005,),
    (-1.07679012345679, 1.185679012345679),
    (0.04083333333333333, 0, 0.1225),
    (0.6389139236255726, 0, -2.455672638223657, 2.272258714598084),
    (-2.6615773750187572, 0, 10.804513886456137, -8.3539146573962, 0.820487594956657),
    (
        6.067741434696772,
        0,
        -24.711273635911088,
        20.427517930788895,
        -1.9061579788166472,
        1.006172249242068,
    ),
    (
        12.054670076253203,
        0,
        -49.75478495046899,
        41.142888638604674,
        -4.461760149974004,
        2.042334822239175,
        -0.09834843665406107,
    ),
    (
        10.138146522881808,
        0,
        -42.6411360317175,
        35.76384003992257,
        -4.3480228403929075,
        2.0098622683770357,
        0.3487490460338272,
        -0.27143900510483127,
    ),
    (
        -45.030072034298676,
        0,
        187.3272437654589,
        -154.02882369350186,
        18.56465306347536,
        -7.141809679295079,
        1.3088085781613787,
        0,
        0,
    ),
)


VERN7_B = (
    0.04715561848627222,
    0,
    0,
    0.25750564298434153,
    0.26216653977412624,
    0.15216092656738558,
    0.4939969170032485,
    -0.29430311714032503,
    0.08131747232495111,
    0,
)


VERN7_ERROR = (
    0.002547011879931045,
    0,
    0,
    -0.00965839487279575,
    0.04206470975639691,
    -0.0666822437469301,
    0.2650097464621281,
    -0.29430311714032503,
    0.08131747232495111,
    -0.02029518466335628,
)


def _cuda_array(values):
    return "{" + ", ".join(format(value, ".17g") for value in values) + "}"


def _device_vector(name, values):
    return (
        f"    __device__ static double {name}(int i) {{\n"
        f"        const double coefficients[stages] = {_cuda_array(values)};\n"
        "        return coefficients[i];\n"
        "    }\n"
    )


def _device_matrix(rows):
    table = ",\n            ".join(_cuda_array(row or (0,)) for row in rows)
    return f"""    __device__ static double a(int i, int j) {{
        const double coefficients[stages][stages] = {{
            {table}
        }};
        return coefficients[i][j];
    }}
"""


def _vern7_device_source():
    return (
        "struct Vern7 {\n    static constexpr int stages = 10, order = 7;\n"
        + _device_matrix(VERN7_A)
        + _device_vector("c", VERN7_C)
        + _device_vector("b", VERN7_B)
        + _device_vector("e", VERN7_ERROR)
        + "};\n"
        + Path(__file__).with_name("right_shell_vern7.cuh").read_text()
    )


def _implicit_device_source():
    a, b, embedded = esdirk547()
    return (
        "struct ESDIRK547 {\n    static constexpr int stages = 7, order = 5;\n"
        f"    static constexpr double gamma = {a[1, 1]:.17g};\n"
        + _device_matrix(a.tolist())
        + _device_vector("e", b - embedded)
        + "};\n"
        + Path(__file__).with_name("right_shell_implicit.cuh").read_text()
        + Path(__file__).with_name("right_shell_adaptive.cuh").read_text()
    )


def cuda_source(method):
    """Compile the selected method into its own fused CUDA module."""
    header = (
        f"constexpr double shell_rtol = {SHELL_RTOL!r};\n"
        f"constexpr double shell_scaled_atol = {SHELL_SCALED_ATOL!r};\n"
    )
    if method == "tsit5":
        source = ""
        call = (
            "cardiac_rk::solve<cardiac_rk::Tsit5,N,double,true>(y,out,nullptr,duration,"
            "fmin(2e-6,max_step),max_step,shell_rtol,shell_scaled_atol,false,rhs,stats)"
        )
    else:
        args = "y,out,duration,max_step,shell_rtol,shell_scaled_atol,rhs,stats"
        if method == "vern7":
            source = _vern7_device_source()
            call = f"right_shell::solve_vern7<N>({args})"
        else:
            source = _implicit_device_source()
            auto_switch = "true" if method == "auto" else "false"
            call = f"right_shell::solve<N,{auto_switch}>({args})"
    return (
        header
        + source
        + f"""
template<int N, class Rhs>
__device__ void solve_right_shell(const double* y, double* out, double duration,
                                  double max_step, Rhs rhs, long long* stats) {{
    {call};
}}
"""
    )
