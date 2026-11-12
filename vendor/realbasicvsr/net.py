# Derived from OpenMMLab MMEditing (Apache-2.0), inference-only port.
# Cleaning loop matches RealBasicVSRNet.forward in mmedit 0.15.1.
"""RealBasicVSR generator: image cleaning, then BasicVSR x4."""

from __future__ import annotations

import torch
import torch.nn as nn

from vendor.realbasicvsr.basicvsr import BasicVSRNet, ResidualBlocksWithInputConv


class RealBasicVSRNet(nn.Module):
    """Real-world video super-resolution network. Output scale is fixed at 4.

    The published inference config (``realbasicvsr_x4.py``) enables sequential
    cleaning. The training config tells users to set ``dynamic_refine_thres``
    to 5 at test time, so that is the default here. Pass 255 to reproduce the
    training-time threshold (one cleaning pass in practice).

    Args:
        mid_channels: Width of the residual trunks. The released model uses 64.
        num_propagation_blocks: Residual blocks in each temporal branch.
        num_cleaning_blocks: Residual blocks in the cleaning trunk.
        dynamic_refine_thres: Stop cleaning when the mean absolute residue
            drops below ``thres / 255``. Official test note: 5.
        is_sequential_cleaning: Clean one frame at a time. Same result as the
            batched path, with a lower activation peak.
    """

    def __init__(
        self,
        mid_channels: int = 64,
        num_propagation_blocks: int = 20,
        num_cleaning_blocks: int = 20,
        dynamic_refine_thres: float = 5,
        is_sequential_cleaning: bool = True,
    ) -> None:
        super().__init__()
        self.dynamic_refine_thres = float(dynamic_refine_thres) / 255.0
        self.is_sequential_cleaning = is_sequential_cleaning
        self.image_cleaning = nn.Sequential(
            ResidualBlocksWithInputConv(3, mid_channels, num_cleaning_blocks),
            nn.Conv2d(mid_channels, 3, 3, 1, 1, bias=True),
        )
        self.basicvsr = BasicVSRNet(mid_channels, num_propagation_blocks)

    def forward(
        self,
        lqs: torch.Tensor,
        return_lqs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Clean, then super-resolve.

        Args:
            lqs: ``(n, t, 3, h, w)`` RGB in approximately ``[0, 1]``.
                The tensor is cloned, so the caller's storage is left intact.
            return_lqs: Also return the cleaned low-resolution sequence.

        Returns:
            HR sequence ``(n, t, 3, 4h, 4w)``, or ``(hr, cleaned_lq)``.
        """
        if lqs.ndim != 5 or lqs.size(2) != 3:
            raise ValueError(
                "Expected lqs shaped (n, t, 3, h, w), "
                f"got {tuple(lqs.shape)}."
            )

        lqs = lqs.clone()
        batch, time, channels, height, width = lqs.size()

        for _ in range(3):
            if self.is_sequential_cleaning:
                residues = []
                for index in range(time):
                    residue = self.image_cleaning(lqs[:, index])
                    lqs[:, index] = lqs[:, index] + residue
                    residues.append(residue)
                residues_tensor = torch.stack(residues, dim=1)
            else:
                flat = lqs.view(-1, channels, height, width)
                residues_flat = self.image_cleaning(flat)
                lqs = (flat + residues_flat).view(batch, time, channels, height, width)
                residues_tensor = residues_flat

            if torch.mean(torch.abs(residues_tensor)) < self.dynamic_refine_thres:
                break

        outputs = self.basicvsr(lqs)
        if return_lqs:
            return outputs, lqs
        return outputs
