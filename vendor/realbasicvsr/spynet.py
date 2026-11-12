# Derived from OpenMMLab MMEditing (Apache-2.0), inference-only port.
# Module names match SPyNet in mmedit 0.15.1, including mmcv ConvModule keys.
"""SPyNet optical-flow network (six pyramid levels, no batch norm)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vendor.realbasicvsr.flow import flow_warp


class ConvModule(nn.Module):
    """Stand-in for ``mmcv.cnn.ConvModule`` with the same parameter names.

    Checkpoints store ``conv.weight`` and ``conv.bias``. A plain ``Conv2d``
    inside ``Sequential`` would not load those keys.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        activate: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        )
        self.activate = nn.ReLU(inplace=True) if activate else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.activate is not None:
            x = self.activate(x)
        return x


class SPyNetBasicModule(nn.Module):
    """One residual-flow estimator. Input is 8 channels, output is 2."""

    def __init__(self) -> None:
        super().__init__()
        self.basic_module = nn.Sequential(
            ConvModule(8, 32, kernel_size=7, stride=1, padding=3, activate=True),
            ConvModule(32, 64, kernel_size=7, stride=1, padding=3, activate=True),
            ConvModule(64, 32, kernel_size=7, stride=1, padding=3, activate=True),
            ConvModule(32, 16, kernel_size=7, stride=1, padding=3, activate=True),
            ConvModule(16, 2, kernel_size=7, stride=1, padding=3, activate=False),
        )

    def forward(self, tensor_input: torch.Tensor) -> torch.Tensor:
        return self.basic_module(tensor_input)


class SPyNet(nn.Module):
    """Spatial pyramid network used to align neighboring frames.

    ``forward(ref, supp)`` returns the flow from ``ref`` to ``supp``, which is
    the flow that backward-warps ``supp`` onto ``ref``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.basic_module = nn.ModuleList(
            [SPyNetBasicModule() for _ in range(6)]
        )
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def compute_flow(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        """Estimate flow. ``ref`` and ``supp`` are already multiples of 32."""
        batch, _, height, width = ref.size()

        ref_pyramid = [(ref - self.mean) / self.std]
        supp_pyramid = [(supp - self.mean) / self.std]
        for _level in range(5):
            ref_pyramid.append(
                F.avg_pool2d(
                    ref_pyramid[-1],
                    kernel_size=2,
                    stride=2,
                    count_include_pad=False,
                )
            )
            supp_pyramid.append(
                F.avg_pool2d(
                    supp_pyramid[-1],
                    kernel_size=2,
                    stride=2,
                    count_include_pad=False,
                )
            )
        ref_pyramid.reverse()
        supp_pyramid.reverse()

        flow = ref_pyramid[0].new_zeros(batch, 2, height // 32, width // 32)
        for level, (ref_level, supp_level) in enumerate(
            zip(ref_pyramid, supp_pyramid)
        ):
            if level == 0:
                flow_up = flow
            else:
                flow_up = (
                    F.interpolate(
                        flow,
                        scale_factor=2,
                        mode="bilinear",
                        align_corners=True,
                    )
                    * 2.0
                )
            warped_supp = flow_warp(
                supp_level,
                flow_up.permute(0, 2, 3, 1),
                padding_mode="border",
            )
            flow = flow_up + self.basic_module[level](
                torch.cat([ref_level, warped_supp, flow_up], dim=1)
            )
        return flow

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        _, _, height, width = ref.shape
        width_up = width if width % 32 == 0 else 32 * (width // 32 + 1)
        height_up = height if height % 32 == 0 else 32 * (height // 32 + 1)

        ref_up = F.interpolate(
            ref,
            size=(height_up, width_up),
            mode="bilinear",
            align_corners=False,
        )
        supp_up = F.interpolate(
            supp,
            size=(height_up, width_up),
            mode="bilinear",
            align_corners=False,
        )
        flow = F.interpolate(
            self.compute_flow(ref_up, supp_up),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        flow = flow.clone()
        flow[:, 0, :, :] *= float(width) / float(width_up)
        flow[:, 1, :, :] *= float(height) / float(height_up)
        return flow
