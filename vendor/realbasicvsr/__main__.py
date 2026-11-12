"""Verify that an official checkpoint loads into RealBasicVSRNet.

Usage:
    python -m vendor.realbasicvsr path\\to\\checkpoint.pth
"""

from __future__ import annotations

import sys

from vendor.realbasicvsr.checkpoint import load_generator_weights
from vendor.realbasicvsr.net import RealBasicVSRNet


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m vendor.realbasicvsr CHECKPOINT.pth", file=sys.stderr)
        return 2
    module = RealBasicVSRNet()
    prefix = load_generator_weights(module, argv[1])
    count = sum(tensor.numel() for tensor in module.state_dict().values())
    label = prefix if prefix else "(bare generator state dict)"
    print(f"weights-ok prefix={label} parameters={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
