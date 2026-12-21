"""Modality-neutral drifting fit: global loss over all clips, replayed in blocks, resumable.

``features(params, draws)`` maps generator outputs (n, controls) and ``n`` draw descriptors to
clip features (n, D) and is differentiable in ``params``. ``draw(step)`` returns the draws and
the generator inputs of one update. The ultrasound and MR replays differ only in ``features``.
"""

import json
import time
from pathlib import Path

import torch

from .loss import drifting_loss
from .optim import AdamMuon

WARMUP = 10


def global_backward(gen, z, draws, real, features, block, verify=False, objective=drifting_loss):
    """One global loss over all clips; only the last block's graph is kept, the others replayed.

    The gradient equals the one-pass gradient. Returns ``(loss, features)``.
    """
    slices = [slice(j, j + block) for j in range(0, len(z), block)]

    def encode(s):
        return features(gen(z[s]), draws[s])

    with torch.no_grad():
        bank = [encode(s) for s in slices[:-1]]
    last = encode(slices[-1])
    x = torch.cat([*bank, last.detach()]).requires_grad_()
    loss = objective(x, real)
    (grad,) = torch.autograd.grad(loss, x)
    last.backward(grad[slices[-1]])
    del last
    for s in slices[:-1]:
        v = encode(s)
        if verify:
            torch.testing.assert_close(v.detach(), x[s].detach(), atol=2e-5, rtol=1e-4)
        v.backward(grad[s])
    return loss.detach(), x.detach()


def one_pass_backward(gen, z, draws, real, features, objective=drifting_loss):
    """Reference: the whole batch in one graph (memory heavy; used by tests)."""
    x = features(gen(z), draws)
    loss = objective(x, real)
    loss.backward()
    return loss.detach(), x.detach()


def learning_rate(step, base=0.002):
    return base * min(1.0, step / WARMUP)


def new_optimizer(gen, adam_lr=0.002, weight_decay=0.01):
    return AdamMuon(
        list(gen.parameters()),
        lr=adam_lr,
        muon_momentum=0.95,
        betas=(0.9, 0.999),
        weight_decay=weight_decay,
    )


def save_checkpoint(folder, step, gen, opt, extra=None):
    """Atomic checkpoint ``<step>.pt`` with network, optimizer and RNG states."""
    dst = Path(folder) / f"{step:05}.pt"
    tmp = dst.with_suffix(".tmp")
    data = dict(
        step=step,
        gen=gen.state_dict(),
        opt=opt.state_dict(),
        rng=torch.get_rng_state(),
        **(extra or {}),
    )
    if torch.cuda.is_available():
        data["cuda"] = torch.cuda.get_rng_state()
    torch.save(data, tmp)
    tmp.replace(dst)
    return dst


def load_latest(folder, gen, opt):
    """Restore the newest checkpoint; returns its step (0 when the folder has none)."""
    snapshots = sorted(Path(folder).glob("[0-9]*.pt"))
    if not snapshots:
        return 0
    data = torch.load(snapshots[-1], map_location="cpu", weights_only=False)
    gen.load_state_dict(data["gen"])
    opt.load_state_dict(data["opt"])
    torch.set_rng_state(data["rng"])
    if "cuda" in data:
        torch.cuda.set_rng_state(data["cuda"])
    return int(data["step"])


def _trim_trace(trace, step):
    """Drop trace rows after ``step`` so a resumed run continues consistently."""
    if not trace.exists():
        return
    lines = trace.read_text().splitlines()[:step]
    if len(lines) != step or any(json.loads(s)["step"] != i for i, s in enumerate(lines, 1)):
        raise ValueError("Trace and checkpoint disagree")
    trace.write_text("".join(line + "\n" for line in lines))


def fit(
    gen, draw, features, real, steps, folder, *, block=10, checkpoint_every=100, on_step=None,
    objective=drifting_loss, adam_lr=0.002,
):  # fmt: skip
    """Run (or resume) the fit up to ``steps`` updates; returns the last step reached.

    ``on_step(step, gen, row)`` may evaluate and checkpoint extra things; it runs after the update.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    opt = new_optimizer(gen, adam_lr)
    step0 = load_latest(folder, gen, opt)
    trace = folder / "trace.jsonl"
    if step0 == 0:
        save_checkpoint(folder, 0, gen, opt)
        trace.write_text("")
    else:
        _trim_trace(trace, step0)
    for step in range(step0 + 1, steps + 1):
        t = time.monotonic()
        z, draws = draw(step)
        opt.set_lr(learning_rate(step, adam_lr))
        opt.zero_grad(set_to_none=True)
        loss, x = global_backward(
            gen, z, draws, real, features, block, verify=step == 1, objective=objective
        )
        grad = torch.stack([p.grad.square().sum() for p in gen.parameters()]).sum().sqrt()
        if not (loss.isfinite() and grad.isfinite() and grad > 0):
            raise ValueError("Divergent loss or gradients")
        opt.step()
        row = dict(step=step, loss=loss.item(), grad=grad.item(), seconds=time.monotonic() - t)
        row["gap"] = (x[::2] - x[1::2]).norm(dim=1).mean().item()
        with trace.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if step in (1, 10, steps) or step % checkpoint_every == 0:
            save_checkpoint(folder, step, gen, opt)
        if on_step is not None:
            on_step(step, gen, row)
    return steps
