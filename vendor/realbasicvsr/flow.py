# Derived from OpenMMLab MMEditing (Apache-2.0), inference-only port.
# Optical-flow warping matches mmedit.models.common.flow_warp at v0.15.1.
"""Optical-flow warping used by SPyNet and BasicVSR."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    interpolation: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Warp ``x`` with unnormalized pixel offsets in ``flow``.

    Args:
        x: Image or feature map, shape ``(n, c, h, w)``.
        flow: Offsets, shape ``(n, h, w, 2)``. The last dimension is
            ``(offset_x, offset_y)`` in pixels, not normalized to [-1, 1].
        interpolation: ``nearest`` or ``bilinear``.
        padding_mode: ``zeros``, ``border``, or ``reflection``.
        align_corners: Passed through to ``grid_sample``. The official
            implementation uses ``True``.
    """
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(
            f"Spatial size mismatch: input {tuple(x.size()[-2:])}, "
            f"flow {tuple(flow.size()[1:3])}"
        )

    _, _, height, width = x.size()
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, height, device=flow.device, dtype=x.dtype),
        torch.arange(0, width, device=flow.device, dtype=x.dtype),
        indexing="ij",
    )
    grid = torch.stack((grid_x, grid_y), 2)
    grid_flow = grid.unsqueeze(0) + flow

    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(width - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(height - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    return F.grid_sample(
        x,
        grid_flow,
        mode=interpolation,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
