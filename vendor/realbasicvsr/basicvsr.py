# Derived from OpenMMLab MMEditing (Apache-2.0), inference-only port.
# Propagation and upsampling match BasicVSRNet in mmedit 0.15.1.
"""BasicVSR propagation trunk used inside RealBasicVSR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vendor.realbasicvsr.flow import flow_warp
from vendor.realbasicvsr.spynet import SPyNet


def make_layer(block: type[nn.Module], num_blocks: int, **kwargs) -> nn.Sequential:
    return nn.Sequential(*[block(**kwargs) for _ in range(num_blocks)])


class ResidualBlockNoBN(nn.Module):
    """Two 3x3 convolutions with a residual sum and no normalization."""

    def __init__(self, mid_channels: int = 64, res_scale: float = 1.0) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale


class ResidualBlocksWithInputConv(nn.Module):
    """Channel-matching convolution followed by a stack of residual blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 64,
        num_blocks: int = 30,
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            make_layer(ResidualBlockNoBN, num_blocks, mid_channels=out_channels),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.main(feat)


class PixelShufflePack(nn.Module):
    """Convolution that expands channels, then pixel-shuffle upsample."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int,
        upsample_kernel: int,
    ) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.upsample_conv = nn.Conv2d(
            in_channels,
            out_channels * scale_factor * scale_factor,
            upsample_kernel,
            padding=(upsample_kernel - 1) // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class BasicVSRNet(nn.Module):
    """Bidirectional first-order propagation with 4x upsampling.

    Module names (``spynet``, ``backward_resblocks``, ``forward_resblocks``,
    ``fusion``, ``upsample1``, ``upsample2``, ``conv_hr``, ``conv_last``) match
    the keys stored under ``basicvsr.`` in the official checkpoint.
    """

    def __init__(self, mid_channels: int = 64, num_blocks: int = 30) -> None:
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(
            mid_channels + 3, mid_channels, num_blocks
        )
        self.forward_resblocks = ResidualBlocksWithInputConv(
            mid_channels + 3, mid_channels, num_blocks
        )
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 1, 1, 0, bias=True)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.is_mirror_extended = False

    def check_if_mirror_extended(self, lrs: torch.Tensor) -> None:
        self.is_mirror_extended = False
        if lrs.size(1) % 2 == 0:
            first, second = torch.chunk(lrs, 2, dim=1)
            if torch.equal(first, second.flip(1)):
                self.is_mirror_extended = True

    def compute_flow(
        self, lrs: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return ``(flows_forward, flows_backward)``.

        ``flows_backward[:, i]`` warps frame ``i + 1`` toward frame ``i``.
        ``flows_forward`` is omitted when the clip is a mirrored extension,
        because it is then ``flows_backward`` flipped in time.
        """
        batch, time, channels, height, width = lrs.size()
        frame_prev = lrs[:, :-1].reshape(-1, channels, height, width)
        frame_next = lrs[:, 1:].reshape(-1, channels, height, width)
        flows_backward = self.spynet(frame_prev, frame_next).view(
            batch, time - 1, 2, height, width
        )
        if self.is_mirror_extended:
            return None, flows_backward
        flows_forward = self.spynet(frame_next, frame_prev).view(
            batch, time - 1, 2, height, width
        )
        return flows_forward, flows_backward

    def forward(self, lrs: torch.Tensor) -> torch.Tensor:
        """Restore a low-resolution sequence.

        Args:
            lrs: ``(n, t, 3, h, w)`` in RGB, roughly ``[0, 1]``.
                ``h`` and ``w`` must both be at least 64.

        Returns:
            ``(n, t, 3, 4h, 4w)``. Values are not clamped.
        """
        batch, time, _channels, height, width = lrs.size()
        if height < 64 or width < 64:
            raise ValueError(
                "BasicVSR expects both sides to be at least 64 pixels, "
                f"got {height}x{width}."
            )

        self.check_if_mirror_extended(lrs)
        flows_forward, flows_backward = self.compute_flow(lrs)

        outputs: list[torch.Tensor] = []
        feat_prop = lrs.new_zeros(batch, self.mid_channels, height, width)
        for index in range(time - 1, -1, -1):
            if index < time - 1:
                flow = flows_backward[:, index]
                feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
            feat_prop = torch.cat([lrs[:, index], feat_prop], dim=1)
            feat_prop = self.backward_resblocks(feat_prop)
            outputs.append(feat_prop)
        outputs.reverse()

        feat_prop = torch.zeros_like(feat_prop)
        for index in range(time):
            if index > 0:
                if flows_forward is not None:
                    flow = flows_forward[:, index - 1]
                else:
                    flow = flows_backward[:, -index]
                feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
            feat_prop = torch.cat([lrs[:, index], feat_prop], dim=1)
            feat_prop = self.forward_resblocks(feat_prop)

            out = torch.cat([outputs[index], feat_prop], dim=1)
            out = self.lrelu(self.fusion(out))
            out = self.lrelu(self.upsample1(out))
            out = self.lrelu(self.upsample2(out))
            out = self.lrelu(self.conv_hr(out))
            out = self.conv_last(out)
            out = out + self.img_upsample(lrs[:, index])
            outputs[index] = out

        return torch.stack(outputs, dim=1)
