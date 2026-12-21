"""Small dense products used for coordinate frames of many points."""


def rows_matmul(points, matrix):
    """``points @ matrix`` for row vectors ``points`` (..., 3) and a (3, 3) ``matrix``.

    Evaluated as ``p0 m0 + p1 m1 + p2 m2`` (rows ``m_k`` of ``matrix``, summed in that order)
    with broadcast products instead of a GEMM: a matrix product with an inner dimension of 3
    is inefficient on GPUs, and for float64 points it runs on the consumer GPUs' slow FP64
    tensor path (most of the thorax painting time before this). Results agree with ``@`` to
    rounding in the summation order (an ulp or two).
    """
    m = matrix.to(points.dtype)
    return points[..., 0:1] * m[0] + points[..., 1:2] * m[1] + points[..., 2:3] * m[2]
