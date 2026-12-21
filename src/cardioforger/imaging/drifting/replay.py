"""Modality-neutral clip features: one interface for the ultrasound and the MR replay.

A replay supplies ``render_clip(params, draw) -> frames (F, H, W)`` (differentiable in
``params``, already cropped for the encoder); the encoder supplies
``embed(frames) -> (F, D)``. For ultrasound ``render_clip`` renders one ``FixedView`` of the plane
renderer at the scanner controls; for MR it is ``mr.render`` plus the crop.
The result plugs into ``fit.fit`` as ``features``.
"""

import torch
import torch.nn.functional as F


def clip_feature(frame_embeddings, normalize_frames=True):
    """Mean of the (normalized) frame embeddings (F, D), normalized again."""
    e = F.normalize(frame_embeddings, dim=-1) if normalize_frames else frame_embeddings
    return F.normalize(e.mean(0), dim=-1)


def clip_features(render_clip, embed, params, draws, normalize_frames=True):
    """Clip features (n, D) of ``n`` generator outputs and their draw descriptors."""
    return torch.stack(
        [
            clip_feature(embed(render_clip(p, d)), normalize_frames)
            for p, d in zip(params, draws, strict=True)
        ]
    )
