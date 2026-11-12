"""MMCV-free RealBasicVSR inference network."""

from vendor.realbasicvsr.checkpoint import load_generator_weights
from vendor.realbasicvsr.net import RealBasicVSRNet

__all__ = ["RealBasicVSRNet", "load_generator_weights"]
