"""Zero-guess PCG on the fused kernels, optionally replayed from a CUDA graph.

A solve is a sequence of identical PCG iterations whose stopping state lives on the
device: once the residual meets the tolerance or the denominator breaks down, every
update is a masked no-op. Running a fixed block of iterations therefore gives the same
result as stopping exactly, and the host only polls the latched ``active`` flag after
each block. With ``graph=True`` a block is captured once and replayed: the operator
and preconditioner read persistent tensors, which each new solve refreshes in place.

The first attempt of a warm-started guarded solve (``solve_guarded``) runs its blocks as one
CUDA conditional WHILE graph: the host's start check and per-block stopping rule are evaluated
on the device, followed by the true regularized residual, and the host reads the outcome once.
Continuations of the host rule, verified and restarted attempts, and solvers that need the
host between blocks (spectral recycler, eager blocks, a budget that is not a whole number of
blocks) use the host-checked loop.
"""

import gc
import math

import numpy as np
import torch

from cardioforger.flow import vortical_kernels as kernels

BLOCK = 8

# Device side of the conditional PCG loop: the host-checked loop's decisions on the device.
_LOOP_SOURCE = r"""
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    unsigned long long handle, unsigned int value);
// Host rule before the first block: stop if float(rms) <= tolerance (an FP64 comparison).
extern "C" __global__ void pcg_loop_start(
    const float* rms, const double* tolerance, bool* active, int* done,
    unsigned long long handle) {
  const bool run = !((double)rms[0] <= tolerance[0]);
  if (run) active[0] = true;
  done[0] = 0;
  cudaGraphSetConditional(handle, run);
}
// Host rule after each block: continue while the latch is set and a whole block fits.
extern "C" __global__ void pcg_loop_next(
    const bool* active, int* done, const int block, const int maximum,
    unsigned long long handle) {
  const int value = done[0] + block;
  done[0] = value;
  cudaGraphSetConditional(handle, active[0] && value + block <= maximum);
}
"""


def _check(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA conditional graph operation failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


class FusedPcg:
    def __init__(
        self,
        operator,
        precondition,
        rhs,
        bindings,
        max_iterations,
        *,
        graph,
        block=BLOCK,
        key=(),
        recycler=None,
        fused_block=None,
    ):
        self.operator, self.precondition = operator, precondition
        # Optional SpectralRecycler: records this solve's Lanczos data inside the captured
        # block and turns it into Ritz vectors for the next solve's preconditioner.
        self.recycler = recycler
        # The closures read these tensors; later solves copy their new values in.
        self.bindings = tuple(bindings)
        self.signature = self.signature_of(rhs, bindings, max_iterations, graph, block, key)
        self.max_iterations, self.use_graph, self.block = max_iterations, graph, block
        self.tiny = torch.finfo(rhs.dtype).tiny
        like = torch.zeros((), device=rhs.device)
        self.solution, self.residual, self.direction = (torch.empty_like(rhs) for _ in range(3))
        self.inner, self.alpha, self.rms, self.tolerance = (like.clone() for _ in range(4))
        self.next_inner, self.mean_square = like.clone(), like.clone()
        blocks = kernels.dot_blocks(rhs.numel())
        self.partial = torch.zeros(blocks, device=rhs.device)
        self.partial2 = torch.zeros(2 * blocks, device=rhs.device)
        self.active = torch.ones((), dtype=torch.bool, device=rhs.device)
        self.broken = torch.zeros_like(self.active)
        self.iterations = torch.zeros((), dtype=torch.int32, device=rhs.device)
        self.graph = None
        self.warm = False
        # The conditional loop serves graph solvers whose host loop never needs the host
        # between blocks: no spectral recycler and a budget of whole blocks.
        self.device_loop = graph and recycler is None and max_iterations % block == 0
        self._loop = None
        self._loop_read = None
        # A speculatively accepted warm start's device scalars (residual RMS first, then the
        # acceptance quantities the caller sets in ``speculative``), read with the loop result.
        self.speculative = None
        self._guess_scalars = None
        self._guess_read = None
        # ``fused_block``: the cached normal-block preconditioner (vortical_transfer._NormalBlock)
        # whose apply is fused with the update; the scalar kernels finish in their last block.
        # None (other preconditioners, the spectral recycler) keeps the separate kernels.
        self.fused_block = fused_block if recycler is None else None
        if self.fused_block is not None:
            self.counter = torch.zeros((), dtype=torch.int32, device=rhs.device)
            self.preconditioned = torch.empty_like(rhs)

    @staticmethod
    def signature_of(rhs, bindings, max_iterations, graph, block, key=()):
        """Identity of a captured solver. ``key`` holds scalars baked into its kernels
        (e.g. the regularization): a change must rebuild rather than reuse the graph."""
        return (
            key,
            rhs.shape,
            rhs.dtype,
            rhs.device,
            max_iterations,
            graph,
            block,
            tuple((t.shape, t.dtype) for t in bindings),
        )

    def bind(self, bindings):
        for destination, source in zip(self.bindings, bindings, strict=True):
            if destination.data_ptr() != source.data_ptr():
                destination.copy_(source)

    def _iterate(self):
        residual, direction = self.residual, self.direction
        # Once the latch is clear the iteration is a masked no-op: the heavy operator kernels
        # return at once instead of spreading, projecting and interpolating a discarded product.
        with kernels.skip_inactive(self.active):
            product = self.operator(direction)
        if self.fused_block is not None:
            # Same arithmetic and reduction order as the unfused sequence below.
            kernels.pcg_step_fused(
                self.solution,
                residual,
                direction,
                product,
                self.inner,
                self.partial,
                self.active,
                self.broken,
                self.alpha,
                self.counter,
            )
            kernels.pcg_update_precondition(
                self.solution,
                residual,
                direction,
                product,
                self.preconditioned,
                self.alpha,
                self.active,
                self.fused_block,
            )
            kernels.pcg_dots_fused(
                residual,
                self.preconditioned,
                self.partial2,
                self.next_inner,
                self.mean_square,
                self.counter,
            )
            kernels.pcg_next_fused(
                direction,
                self.preconditioned,
                self.next_inner,
                self.inner,
                self.active,
                self.rms,
                self.iterations,
                self.mean_square,
                self.tiny,
                self.tolerance,
                self.counter,
            )
            return
        kernels.pcg_step(
            self.solution,
            residual,
            direction,
            product,
            self.inner,
            self.partial,
            self.active,
            self.broken,
            self.alpha,
        )
        preconditioned = self.precondition(residual)
        next_inner = self.next_inner
        kernels.pcg_dots(residual, preconditioned, self.partial2, next_inner, self.mean_square)
        if self.recycler is not None:
            self.recycler.record(
                self.iterations, self.active, self.alpha, preconditioned, next_inner
            )
        kernels.pcg_next(
            direction,
            preconditioned,
            next_inner,
            self.inner,
            self.active,
            self.rms,
            self.iterations,
            self.mean_square,
            self.tiny,
            self.tolerance,
        )

    def _capture(self):
        graph = torch.cuda.CUDAGraph()
        # A graph freed by the cyclic collector while another is capturing is refused by CUDA
        # (and would leak): collect first, then keep the collector off during capture.
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(graph, capture_error_mode=kernels.GRAPH_CAPTURE_MODE):
                for _ in range(self.block):
                    self._iterate()
        finally:
            if enabled:
                gc.enable()
        self.graph = graph

    def solve(self, rhs, tolerance, residual_rms):
        self.solution.zero_()
        self.residual.copy_(rhs)
        preconditioned = self.precondition(self.residual)
        self.direction.copy_(preconditioned)
        self.inner.copy_((self.residual * preconditioned).sum())
        if self.recycler is not None:
            self.recycler.start(preconditioned, self.inner)
        self.active.fill_(True)
        self.broken.zero_()
        self.iterations.zero_()
        self.alpha.zero_()
        self.rms.fill_(residual_rms)
        self.tolerance.fill_(tolerance)
        done = 0
        while done < self.max_iterations:
            if self.use_graph and self.warm and done + self.block <= self.max_iterations:
                if self.graph is None:
                    self._capture()
                self.graph.replay()
                done += self.block
            else:
                self._iterate()
                done += 1
                if done % self.block == 0:
                    self.warm = True
            if done % self.block == 0 and not bool(self.active):
                break
        if self.recycler is not None:
            self.recycler.harvest(int(self.iterations))
        return (
            self.solution.clone(),
            float(self.rms),
            int(self.iterations),
            bool(self.broken),
        )

    def _restart_direction(self, *, new_sequence=True):
        """Search direction, inner product and active latch from the current residual."""
        preconditioned = self.precondition(self.residual)
        self.direction.copy_(preconditioned)
        self.inner.copy_((self.residual * preconditioned).sum())
        self.alpha.zero_()
        if self.recycler is not None:
            if new_sequence:
                self.recycler.start(preconditioned, self.inner)
            else:
                self.recycler.mark_restart(int(self.iterations))

    def _advance(self, remaining):
        """Run until the device latch clears or ``remaining`` iterations were performed.

        Returns True if the latch cleared. While active every iteration counts, so the host
        tally is exact until then; masked no-op iterations after stopping are not counted.
        """
        done = 0
        while done < remaining:
            if self.use_graph and self.warm and done + self.block <= remaining:
                if self.graph is None:
                    self._capture()
                self.graph.replay()
                done += self.block
            else:
                self._iterate()
                done += 1
                if done % self.block == 0:
                    self.warm = True
            if (done % self.block == 0 or done >= remaining) and not bool(self.active):
                return True
        return not bool(self.active)

    def _build_loop(self):
        """Conditional WHILE graph: start check, captured blocks, true regularized residual.

        Like the block graph, it reads the persistent bound tensors (``bind``), so the
        constructor's operator equals the current call's operator."""
        import cupy as cp
        from cuda.bindings import runtime

        device = self.solution.device
        state = {
            "rhs": torch.empty_like(self.solution),
            "tolerance": torch.zeros((), dtype=torch.float64, device=device),
            "done": torch.zeros((), dtype=torch.int32, device=device),
            "regularized": torch.zeros((), dtype=self.solution.dtype, device=device),
            "children": [],
        }
        module = cp.RawModule(code=_LOOP_SOURCE, options=("--std=c++17",))
        start, step = module.get_function("pcg_loop_start"), module.get_function("pcg_loop_next")
        start.compile()
        step.compile()
        state["module"] = module
        graph = _check(runtime.cudaGraphCreate(0))
        state["graph"] = graph
        handle = _check(
            runtime.cudaGraphConditionalHandleCreate(
                graph, 0, runtime.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault
            )
        )
        # kernels.GRAPH_CAPTURE_MODE ("thread_local") for the body captured into the WHILE node.
        mode = runtime.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal

        def launch(kernel, args):
            stream = torch.cuda.current_stream(device).cuda_stream
            with cp.cuda.Device(device.index), cp.cuda.ExternalStream(stream):
                kernel((1,), (1,), args)

        def prefix():
            launch(
                start,
                (
                    np.uint64(self.rms.data_ptr()),
                    np.uint64(state["tolerance"].data_ptr()),
                    np.uint64(self.active.data_ptr()),
                    np.uint64(state["done"].data_ptr()),
                    np.uint64(int(handle)),
                ),
            )

        def body():
            for _ in range(self.block):
                self._iterate()
            launch(
                step,
                (
                    np.uint64(self.active.data_ptr()),
                    np.uint64(state["done"].data_ptr()),
                    np.int32(self.block),
                    np.int32(self.max_iterations),
                    np.uint64(int(handle)),
                ),
            )

        def suffix():
            residual = state["rhs"] - self.operator(self.solution)
            torch.sqrt(residual.square().mean(), out=state["regularized"])

        def child(function, stream):
            captured = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(
                captured, stream=stream, capture_error_mode=kernels.GRAPH_CAPTURE_MODE
            ):
                function()
            state["children"].append(captured)
            return runtime.cudaGraph_t(captured.raw_cuda_graph())

        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        # As in _capture: no cyclic collection of another graph during these captures.
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.device(device):
                prefix_node = _check(
                    runtime.cudaGraphAddChildGraphNode(graph, None, 0, child(prefix, stream))
                )
                params = runtime.cudaGraphNodeParams()
                params.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
                params.conditional.handle = handle
                params.conditional.type = (
                    runtime.cudaGraphConditionalNodeType.cudaGraphCondTypeWhile
                )
                params.conditional.size = 1
                loop_node = _check(runtime.cudaGraphAddNode(graph, [prefix_node], 1, params))
                body_graph = params.conditional.phGraph_out[0]
                # Nodes go directly into the body (no child graph inside a conditional body);
                # temporaries use a private pool owned with the graph.
                pool = torch.cuda.MemPool()
                with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
                    _check(
                        runtime.cudaStreamBeginCaptureToGraph(
                            stream.cuda_stream, body_graph, None, None, 0, mode
                        )
                    )
                    try:
                        body()
                    finally:
                        _check(runtime.cudaStreamEndCapture(stream.cuda_stream))
                state["children"].append(pool)
                _check(
                    runtime.cudaGraphAddChildGraphNode(graph, [loop_node], 1, child(suffix, stream))
                )
                state["exec"] = _check(runtime.cudaGraphInstantiate(graph, 0))
        finally:
            if enabled:
                gc.enable()
        current.wait_stream(stream)
        state["runtime"] = runtime
        self._loop = state

    def _device_advance(self, rhs, tolerance):
        """The host rule's first ``_advance(max_iterations)`` plus the regularized residual,
        on the device; returns host (rms, iterations, broken, regularized) from one read that
        also carries a speculative warm start's scalars."""
        if self._loop is None:
            self._build_loop()
        loop = self._loop
        loop["rhs"].copy_(rhs)
        loop["tolerance"].fill_(tolerance)
        stream = torch.cuda.current_stream(self.solution.device).cuda_stream
        runtime = loop["runtime"]
        _check(runtime.cudaGraphLaunch(loop["exec"], runtime.cudaStream_t(stream)))
        scalars = [
            self.rms.double(),
            self.iterations.double(),
            self.broken.double(),
            loop["regularized"].double(),
        ]
        if self._guess_scalars is not None:
            scalars += [value.double() for value in self._guess_scalars]
        values = torch.stack(scalars).tolist()
        if self._guess_scalars is not None:
            self._guess_read = values[4:]
        rms, iterations, broken, regularized = values[:4]
        return rms, int(iterations), bool(broken), regularized

    def _run(self, rhs, operator, tolerance, verify):
        """One guarded PCG attempt from the loaded state; mirrors the host-checked loop.

        With ``verify`` a claimed convergence is replaced by the true residual rhs - A x;
        if that fails, the direction restarts using only the remaining iteration budget.
        An unverified attempt of a captured solver runs its first pass on the device
        (``_device_advance``); the host loop resumes only where its rule would continue.
        """
        restarts, checked_rms, breakdown = 0, None, False
        self.iterations.zero_()
        self.broken.zero_()
        self._loop_read = None
        if self.device_loop and not verify and self.graph is not None and self.max_iterations:
            # Same blocks and stopping decisions as the first pass of the loop below.
            rms, performed, broken, regularized = self._device_advance(rhs, tolerance)
            if broken or rms <= tolerance or performed >= self.max_iterations:
                self._loop_read = regularized
                return performed, broken, rms, checked_rms, restarts
            # Rare: the host rule continues (the latch cleared without convergence or
            # breakdown); resume the host loop from the device state.
        while True:
            rms = float(self.rms)
            if rms <= tolerance:
                if not verify:
                    break
                checked = rhs - operator(self.solution)
                rms = float(checked.square().mean().sqrt())
                if math.isfinite(rms) and rms <= tolerance:
                    checked_rms = rms
                    break
                self.residual.copy_(checked)
                self.rms.fill_(rms)
                self._restart_direction(new_sequence=False)
                restarts += 1
            performed = int(self.iterations)
            if performed >= self.max_iterations:
                break
            self.active.fill_(True)
            self._advance(self.max_iterations - performed)
            if bool(self.broken):
                breakdown = True
                break
        return int(self.iterations), breakdown, float(self.rms), checked_rms, restarts

    def solve_guarded(self, rhs, operator, tolerance, initial_rms, guess):
        """Warm-start solve with the true-residual guard of ``previous-guarded``.

        ``guess`` is None or (candidate, candidate_residual, residual_rms). A warm attempt
        must pass the true residual or it is discarded and the zero-guess solve repeats
        with the complete budget.
        """
        spent, restarts_total, restarted = 0, 0, False
        guess_values = None
        self.tolerance.fill_(tolerance)
        for attempt in range(2 if guess is not None else 1):
            if guess is not None and attempt == 0:
                candidate, residual, rms = guess
                self.solution.copy_(candidate)
            else:
                self.solution.zero_()
                residual, rms = rhs, initial_rms
            self.residual.copy_(residual)
            speculative = isinstance(rms, torch.Tensor)
            if speculative:
                # Speculatively accepted warm start: its float32 residual RMS stays on the
                # device and is read, with ``self.speculative``, together with the result.
                self.rms.copy_(rms)
                self._guess_scalars = [rms, *(self.speculative or ())]
                self._guess_read = None
            else:
                self.rms.fill_(rms)
            self._restart_direction()
            verify = guess is None or attempt > 0
            iterations, breakdown, residual_rms, checked, restarts = self._run(
                rhs, operator, tolerance, verify
            )
            if speculative:
                guess_values = (
                    self._guess_read
                    if self._guess_read is not None
                    else torch.stack([v.double() for v in self._guess_scalars]).tolist()
                )
                self._guess_scalars = self._guess_read = None
            regularized_rms = (
                checked
                if checked is not None
                else self._loop_read
                if self._loop_read is not None
                else float((rhs - operator(self.solution)).square().mean().sqrt())
            )
            self._loop_read = None
            spent += iterations
            restarts_total += restarts
            if (
                guess is not None
                and attempt == 0
                and (breakdown or not math.isfinite(regularized_rms) or regularized_rms > tolerance)
            ):
                restarted = True
                continue
            break
        if self.recycler is not None:
            self.recycler.harvest(int(self.iterations))
        return {
            "solution": self.solution.clone(),
            "residual_rms": residual_rms,
            "iterations": spent,
            "breakdown": breakdown,
            "regularized_rms": regularized_rms,
            "restarted_zero": restarted,
            "reliable_restarts": restarts_total,
            # Host values of a speculative warm start's scalars ([rms, *speculative]), else None.
            "guess_values": guess_values,
        }
