"""Conservation and donor admissibility, independently of upstream parity."""

from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.electrical.sr_release import (
    buffered_transfer,
    jsr_storage,
    subspace_storage,
)


@pytest.mark.parametrize("release", [0.0, 0.02, 2.0, -0.02, -2000.0])
def test_paired_buffered_storage_and_donor_limit(release):
    j, s, h, refill, external, ratio = 6.1857e-6, 0.009, 0.01, 0.01854, -0.002, 0.3
    a, b, transfer = buffered_transfer(j, s, h, refill, external, release, ratio)
    assert a >= 0 and b >= 0
    np.testing.assert_allclose(
        jsr_storage(a) + subspace_storage(b) / ratio,
        jsr_storage(j) + subspace_storage(s) / ratio + h * (refill + external / ratio),
        rtol=2e-14,
        atol=1e-16,
    )
    assert transfer <= jsr_storage(j) + h * refill
    assert transfer >= -(subspace_storage(s) + h * external) / ratio
    if release == 2.0:
        assert a == 0
    if release == -2000.0:
        assert b == 0


def test_invalid_storage_is_rejected_instead_of_repaired():
    with pytest.raises(ValueError, match="nonnegative"):
        buffered_transfer(-1e-5, 0.001, 0.01, 0.1, 0, 2, 0.3)
    with pytest.raises(ValueError, match="nonnegative"):
        buffered_transfer(0.01, 0.001, 0.01, -20, 0, 2, 0.3)


def test_constant_flux_refinement_preserves_same_storage_solution():
    # A fixed positive release depletes the donor within the interval. Refining
    # time partitions preserves the same nonnegative, conservative end state.
    results = []
    for count in (1, 2, 10, 100):
        j, s = 0.0002268, 0.009
        for _ in range(count):
            j, s, _ = buffered_transfer(j, s, 0.01 / count, 0.0185, 0.002, 2.0, 0.3)
        results.append((j, s))
    np.testing.assert_allclose(results, np.broadcast_to(results[0], (4, 2)), rtol=2e-12, atol=1e-15)


def test_cuda_buffer_inversion_against_independent_bracketed_oracle():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    import cupy as cp

    import cardioforger.electrical.sr_release as sr_release

    # Include near-empty stores, reverse release, and broad buffer saturation.
    rows = np.array(
        [
            [6.1857e-6, 0.009, 0.01, 0.01854, -0.002, 1.24448, 0.3],
            [0.0002268, 0.009, 0.01, 0.0185, 0.002, 2, 0.3],
            [0.01, 0.001, 0.01, 0.02, 0.002, -2000, 0.3],
            [1e-16, 1e-16, 0.01, 0, 0, 0, 0.3],
            [20.0, 15.0, 0.01, 0.02, 0.1, 5, 0.3],
        ],
        dtype=np.float64,
    )
    source = (
        Path(sr_release.__file__).with_suffix(".cuh").read_text()
        + """
extern "C" __global__ void test(double* x) {
 int i=threadIdx.x; double* p=x+7*i;
 sr_buffered_transfer(p[0],p[1],p[2],p[3],p[4],p[5],p[6]);
}"""
    )
    gpu = cp.asarray(rows)
    cp.RawModule(code=source, options=("--std=c++17", "--fmad=false")).get_function("test")(
        (1,), (len(rows),), (gpu,)
    )
    actual = cp.asnumpy(gpu)[:, :2]
    expected = np.array([buffered_transfer(*row)[:2] for row in rows])
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=1e-18)


@pytest.mark.parametrize("name", ("ohara_endo", "ohara_mid", "ohara_epi"))
def test_conservative_kernel_transfers_both_compartments_and_preserves_other_states(name):
    from cardioforger.electrical.ionic import CellData, IonicPopulation

    path = Path("/tmp/karlsruhe-mechanics/work/gpu-cells") / f"{name}.bin"
    if not torch.cuda.is_available() or not path.exists():
        pytest.skip("requires CUDA and pinned source fixture")
    data = CellData.load(path, "ohara")
    names = data.metadata["states"]
    jsr, ss, nsr = (names.index(n) for n in ("Ca_jsr", "Ca_ss", "Ca_nsr"))
    original, corrected = (
        IonicPopulation(data, 1),
        IonicPopulation(data, 1, sr_release_mode="conservative"),
    )
    for population in (original, corrected):
        population.state[jsr] = 0.0002268
        population.state[ss] = 0.009
        population.state[nsr] = 1.7
        population.state[names.index("J_rel_NP")] = 2
        population.state[names.index("J_rel_CaMK")] = 2
    before = original.state[:, 0].cpu().numpy().copy()
    old_voltage, voltage = original.step(), corrected.step()
    a, b = original.state[:, 0].cpu().numpy(), corrected.state[:, 0].cpu().numpy()
    assert a[jsr] < 0 and b[jsr] >= 0
    assert torch.equal(old_voltage, voltage)
    unchanged = [i for i in range(len(names)) if i not in (jsr, ss)]
    np.testing.assert_array_equal(a[unchanged], b[unchanged])
    camk = (
        0.05 * (1 - before[names.index("CaMK_trap")]) / (1 + 0.0015 / before[ss])
        + before[names.index("CaMK_trap")]
    ) * data.parameters[12]
    phi = 1 / (1 + 0.15 / camk)
    release = (1 - phi) * a[names.index("J_rel_NP")] + phi * a[names.index("J_rel_CaMK")]
    ratio, h = data.parameters[108] / data.parameters[111], 0.01
    beta = 1 / (
        1
        + 0.047 * 0.00087 / (0.00087 + before[ss]) ** 2
        + 1.124 * 0.0087 / (0.0087 + before[ss]) ** 2
    )
    external = (a[ss] - before[ss]) / h / beta - release * ratio
    expected = buffered_transfer(
        before[jsr], before[ss], h, (before[nsr] - before[jsr]) / 100, external, release, ratio
    )
    np.testing.assert_allclose(b[[jsr, ss]], expected[:2], rtol=3e-13, atol=1e-17)
