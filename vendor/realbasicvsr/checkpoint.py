# Derived from the MMEditing checkpoint layout (Apache-2.0 weights loader).
"""Load official RealBasicVSR checkpoints into :class:`RealBasicVSRNet`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# The released training run keeps an EMA copy. Inference in MMEditing reads it.
_GENERATOR_PREFIXES = ("generator_ema.", "generator.")


def _unwrap_state_dict(blob: Any) -> dict[str, torch.Tensor]:
    if not isinstance(blob, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(blob).__name__}.")

    state: Any = blob["state_dict"] if isinstance(blob.get("state_dict"), dict) else blob
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a state dict.")

    tensors: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            continue
        name = key
        while name.startswith("module."):
            name = name[len("module.") :]
        tensors[name] = value
    if not tensors:
        raise RuntimeError("Checkpoint state dict has no tensors.")
    return tensors


def extract_generator_state_dict(
    blob: Any,
) -> tuple[dict[str, torch.Tensor], str]:
    """Return generator weights and the prefix they were taken from.

    Preference order is ``generator_ema.`` (the weights official inference
    uses), then ``generator.``, then a dict that is already the bare net.
    """
    tensors = _unwrap_state_dict(blob)
    for prefix in _GENERATOR_PREFIXES:
        subset = {
            key[len(prefix) :]: value
            for key, value in tensors.items()
            if key.startswith(prefix)
        }
        if subset:
            return subset, prefix

    bare = {
        key: value
        for key, value in tensors.items()
        if key.startswith("image_cleaning.") or key.startswith("basicvsr.")
    }
    if bare:
        return bare, ""

    sample = ", ".join(list(tensors)[:8])
    raise RuntimeError(
        "No RealBasicVSR generator weights found. "
        f"First keys: {sample}"
    )


def load_checkpoint_blob(path: str | Path) -> Any:
    """Read a ``.pth`` on CPU. Falls back if ``weights_only`` rejects metadata."""
    source = str(path)
    try:
        return torch.load(source, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(source, map_location="cpu", weights_only=False)


def load_generator_weights(
    module: nn.Module,
    path: str | Path,
    *,
    strict: bool = True,
) -> str:
    """Load generator weights into ``module``.

    Returns the prefix that matched (``generator_ema.``, ``generator.``, or
    an empty string when the file is already a bare net state dict).
    """
    blob = load_checkpoint_blob(path)
    state, prefix = extract_generator_state_dict(blob)
    incompatible = module.load_state_dict(state, strict=strict)
    if not strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        missing = ", ".join(incompatible.missing_keys[:8])
        unexpected = ", ".join(incompatible.unexpected_keys[:8])
        raise RuntimeError(
            "Checkpoint did not line up with RealBasicVSRNet. "
            f"missing=[{missing}] unexpected=[{unexpected}]"
        )
    return prefix
