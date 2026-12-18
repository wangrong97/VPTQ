# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Descending-curve knee-point detection.

Same two methods as vllm-ascend-vq2a8/tools/overthinking/
plot_target_knee.py (2026-12-09 conventions), copied here so the VPTQ
repo is self-contained:

  - max-distance: point with max perpendicular distance to the chord
    between curve endpoints (the p50c neuron-knee default);
  - curvature: argmax of |second difference|, optionally after a moving
    average — better for long shallow tails (p50c target-knee default).
"""

import torch


def knee_max_distance(y: torch.Tensor) -> int:
    """y: descending 1-D tensor. Returns 0-based knee index."""
    n = y.numel()
    if n <= 2:
        return max(n - 1, 0)
    pts = torch.stack([torch.arange(n, dtype=torch.float32), y], dim=1)
    p1, p2 = pts[0], pts[-1]
    d = p2 - p1
    length = d.norm()
    perp = (
        (pts - p1) - ((pts - p1) @ d / length)[:, None]
        * d[None, :] / length
    ).norm(dim=1)
    return int(torch.argmax(perp).item())


def knee_curvature(y: torch.Tensor, smooth: int = 1) -> int:
    """Curvature method. Returns 1-based rank (plot_target_knee
    convention). `smooth` is the moving-average window (1 = none)."""
    ys = y.clone().float()
    if smooth > 1:
        k = torch.ones(smooth) / smooth
        pad = smooth // 2
        ys = torch.nn.functional.conv1d(
            ys[None, None, :], k[None, None, :], padding=pad
        )[0, 0][: y.numel()]
    d2 = ys[2:] - 2 * ys[1:-1] + ys[:-2]
    return int(torch.argmax(d2.abs()).item()) + 2
