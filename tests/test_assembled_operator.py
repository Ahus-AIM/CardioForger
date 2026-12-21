import numpy as np
import pytest
import torch

from cardioforger.mechanics.assembled_operator import (
    AssembledElementOperator,
    csr_topology,
)


def test_csr_sums_shared_tetrahedral_coefficients_without_symmetry_assumption():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    offsets, columns, slots = csr_topology(cells, 5)
    rng = np.random.default_rng(3)
    elements = rng.normal(size=(2, 12, 12))
    assembled = np.zeros(len(columns))
    np.add.at(assembled, slots, elements.reshape(-1))
    dense = np.zeros((15, 15))
    for cell, element in zip(cells, elements, strict=True):
        ids = (3 * cell[:, None] + np.arange(3)).reshape(-1)
        dense[np.ix_(ids, ids)] += element
    rows = np.repeat(np.arange(15), np.diff(offsets))
    actual = np.zeros_like(dense)
    actual[rows, columns] = assembled
    np.testing.assert_allclose(actual, dense, rtol=0, atol=0)


def test_csr_rejects_invalid_connectivity():
    with pytest.raises(ValueError, match="connectivity"):
        csr_topology(np.array([[0, 1, 2, 5]]), 5)


def test_cuda_assembled_operator_refresh_and_graph_match_element_scatter():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.mechanics.kernels import Kernels

    device = torch.device("cuda", torch.cuda.current_device())
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    operator = AssembledElementOperator(cells, 5, device=device)
    indices = torch.as_tensor(cells, device=device)
    generator = torch.Generator(device=device).manual_seed(3)
    elements = torch.randn(2, 12, 12, device=device, dtype=torch.float64, generator=generator)
    vector = torch.randn(5, 3, device=device, dtype=torch.float64, generator=generator)
    kernels = Kernels()
    expected = torch.zeros_like(vector)
    kernels.call("apply_elements", 2, indices, elements, vector, expected)
    operator.prepare(elements)
    torch.testing.assert_close(operator(vector), expected, rtol=1e-12, atol=1e-12)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            operator(vector)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = operator(vector)
    # Updating values must refresh captured products, with topology held fixed.
    operator.prepare(elements * 2)
    graph.replay()
    torch.testing.assert_close(actual, expected * 2, rtol=1e-12, atol=1e-12)
