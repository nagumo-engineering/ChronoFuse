"""Locations shared by the GUI and the inference worker."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PYTHON = ROOT / "runtime" / "python.exe"
FFMPEG_DIR = ROOT / "third_party" / "ffmpeg"
LOGS = ROOT / "logs"
WEIGHTS = (
    ROOT
    / "models"
    / "realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth"
)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".m4v",
    ".mov",
    ".mkv",
    ".avi",
    ".wmv",
    ".flv",
    ".webm",
    ".mpg",
    ".mpeg",
    ".ts",
    ".3gp",
    ".3g2",
}


def tool(name: str) -> Path | None:
    """Resolve ffmpeg or ffprobe from the portable folder, then PATH."""
    local = FFMPEG_DIR / f"{name}.exe"
    if local.is_file():
        return local
    found = shutil.which(name)
    if found:
        return Path(found)
    return None
