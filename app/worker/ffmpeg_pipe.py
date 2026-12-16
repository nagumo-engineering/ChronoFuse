"""Probe a video and stream raw frames through two ffmpeg processes."""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from app.paths import tool

CREATE_NO_WINDOW = 0x08000000
# Codecs that can be remuxed into MP4 without a re-encode.
_MP4_COPY_CODECS = {"aac", "mp3", "mp2", "ac3", "eac3", "alac", "opus"}


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    coded_width: int
    coded_height: int
    display_width: int
    display_height: int
    model_width: int
    model_height: int
    output_width: int
    output_height: int
    resized: bool
    fps: Fraction
    frame_count: int
    audio_codec: str | None
    audio_copy: bool


@dataclass
class RunningFFmpeg:
    process: subprocess.Popen
    stderr_lines: list[str]
    _thread: threading.Thread

    def stderr_text(self) -> str:
        return "".join(self.stderr_lines).strip()

    def wait(self, timeout: float | None = None) -> int:
        code = self.process.wait(timeout=timeout)
        self._thread.join(timeout=2)
        return code

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self._thread.join(timeout=2)


def require_ffmpeg() -> tuple[Path, Path]:
    ffmpeg = tool("ffmpeg")
    ffprobe = tool("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise RuntimeError(
            "ffmpeg.exe / ffprobe.exe が見つかりません。"
            " third_party\\ffmpeg に置くか、PATH に追加してください。"
        )
    return ffmpeg, ffprobe


def fit_long_side(width: int, height: int, max_long_side: int) -> tuple[int, int, bool]:
    """Shrink so the long side is at most ``max_long_side``. Both sides stay even and >= 64.

    When ``max_long_side`` is ``0`` or negative, skip the long-side cap and keep the
    source resolution (aside from the even / minimum-size snap).
    """
    if width < 1 or height < 1:
        raise ValueError(f"Invalid frame size {width}x{height}.")
    resized = False
    if max_long_side > 0:
        long_side = max(width, height)
        resized = long_side > max_long_side
        if resized:
            scale = max_long_side / long_side
            width = int(width * scale)
            height = int(height * scale)
    width = max(64, width // 2 * 2)
    height = max(64, height // 2 * 2)
    return width, height, resized


def probe(path: Path, max_long_side: int) -> VideoInfo:
    _ffmpeg, ffprobe = require_ffmpeg()
    completed = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        check=False,
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffprobe が失敗しました: {detail or path.name}")

    payload = json.loads(completed.stdout.decode("utf-8"))
    streams = payload.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError("映像ストリームがありません。")

    coded_w = int(video["width"])
    coded_h = int(video["height"])
    rotation = _rotation_degrees(video)
    if rotation % 180 == 90:
        display_w, display_h = coded_h, coded_w
    else:
        display_w, display_h = coded_w, coded_h
    model_w, model_h, resized = fit_long_side(display_w, display_h, max_long_side)

    fps = _frame_rate(video)
    frame_count = _frame_count(video, payload.get("format") or {}, fps)
    if frame_count < 1:
        raise RuntimeError("フレーム数を決められません。")

    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    audio_codec = None if audio is None else str(audio.get("codec_name") or "")
    return VideoInfo(
        path=path,
        coded_width=coded_w,
        coded_height=coded_h,
        display_width=display_w,
        display_height=display_h,
        model_width=model_w,
        model_height=model_h,
        output_width=model_w * 4,
        output_height=model_h * 4,
        resized=resized,
        fps=fps,
        frame_count=frame_count,
        audio_codec=audio_codec or None,
        audio_copy=bool(audio_codec) and audio_codec in _MP4_COPY_CODECS,
    )


def nvenc_available(ffmpeg: Path) -> tuple[bool, str]:
    """Return whether h264_nvenc can actually open on this driver.

    A build can list the encoder and still fail when the installed driver is
    older than the NVENC API that build was compiled against.
    """
    listed = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-encoders"],
        check=False,
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if "h264_nvenc" not in listed.stdout.decode("utf-8", errors="replace"):
        return False, "この ffmpeg に h264_nvenc がありません。"
    probe = subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=256x256:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if probe.returncode == 0:
        return True, ""
    detail = probe.stderr.decode("utf-8", errors="replace").strip().splitlines()
    return False, detail[0] if detail else "h264_nvenc を開けませんでした。"


def open_decoder(info: VideoInfo) -> RunningFFmpeg:
    ffmpeg, _ffprobe = require_ffmpeg()
    video_filter = (
        f"scale={info.model_width}:{info.model_height}:flags=bicubic,"
        "setsar=1,format=rgb24"
    )
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-fflags",
        "+genpts",
        "-i",
        str(info.path),
        "-map",
        "0:v:0",
        "-vf",
        video_filter,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    return _spawn(command)


def open_encoder(info: VideoInfo, output: Path, use_nvenc: bool) -> RunningFFmpeg:
    ffmpeg, _ffprobe = require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)
    if use_nvenc:
        video_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-tune",
            "hq",
            "-rc",
            "constqp",
            "-qp",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        video_args = [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    command = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{info.output_width}x{info.output_height}",
        "-r",
        _fps_token(info.fps),
        "-i",
        "pipe:0",
    ]
    if info.audio_codec:
        command += ["-i", str(info.path), "-map", "0:v:0", "-map", "1:a:0"]
        if info.audio_copy:
            audio_args = ["-c:a", "copy"]
        else:
            audio_args = ["-c:a", "aac", "-b:a", "192k"]
    else:
        command += ["-map", "0:v:0"]
        audio_args = []
    command += video_args + audio_args + ["-shortest", "-movflags", "+faststart", str(output)]
    return _spawn(command, stdin=subprocess.PIPE)


class FrameReader:
    """Pull RGB frames from a decoder stdout without holding the whole video."""

    def __init__(self, decoder: RunningFFmpeg, info: VideoInfo) -> None:
        self.decoder = decoder
        self.width = info.model_width
        self.height = info.model_height
        self._frame_bytes = self.width * self.height * 3
        self._next = 0
        self._eof = False
        self._cache: dict[int, np.ndarray] = {}

    def take(self, start: int, end: int) -> list[np.ndarray]:
        frames = []
        for index in range(start, end):
            frames.append(self._get(index))
        return frames

    def release_before(self, index: int) -> None:
        for key in [key for key in self._cache if key < index]:
            del self._cache[key]

    def _get(self, index: int) -> np.ndarray:
        while index not in self._cache and not self._eof:
            self._read_one()
        frame = self._cache.get(index)
        if frame is None:
            detail = self.decoder.stderr_text()
            raise EOFError(
                f"フレーム {index} を読めませんでした。"
                + (f" ffmpeg: {detail}" if detail else "")
            )
        return frame

    def _read_one(self) -> None:
        raw = _read_exact(self.decoder.process.stdout, self._frame_bytes)
        if raw is None:
            self._eof = True
            code = self.decoder.process.poll()
            if code not in (None, 0):
                detail = self.decoder.stderr_text()
                raise RuntimeError(f"デコードが途中で止まりました。 {detail}")
            return
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        self._cache[self._next] = frame.copy()
        self._next += 1


def chunk_plan(total: int, step: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Plan windows as ``(start, end, keep_from, keep_count)``.

    ``keep_from`` is relative to ``start``. Concatenating the kept spans covers
    ``0 .. total`` once. The discarded edges are the overlap that the next
    window recomputes with temporal context.
    """
    if total < 1:
        raise ValueError("total must be positive")
    if step < 1:
        raise ValueError("chunk size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    plan: list[tuple[int, int, int, int]] = []
    produced = 0
    while produced < total:
        start = max(0, produced - overlap)
        end = min(total, produced + step + overlap)
        keep_from = produced - start
        keep_count = min(step, total - produced)
        plan.append((start, end, keep_from, keep_count))
        produced += keep_count
    return plan


def _spawn(command: list[str], stdin: int | None = None) -> RunningFFmpeg:
    process = subprocess.Popen(
        command,
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
        creationflags=CREATE_NO_WINDOW,
    )
    lines: list[str] = []
    thread = threading.Thread(
        target=_drain_stderr,
        args=(process.stderr, lines),
        name="ffmpeg-stderr",
        daemon=True,
    )
    thread.start()
    return RunningFFmpeg(process, lines, thread)


def _drain_stderr(pipe, sink: list[str]) -> None:
    if pipe is None:
        return
    for line in iter(pipe.readline, b""):
        sink.append(line.decode("utf-8", errors="replace"))


def _read_exact(stream, size: int) -> bytes | None:
    if stream is None:
        raise RuntimeError("ffmpeg の出力パイプがありません。")
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        block = stream.read(remaining)
        if not block:
            if not chunks:
                return None
            raise RuntimeError("フレームの途中でデコードが終わりました。")
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def _rotation_degrees(stream: dict) -> int:
    tags = stream.get("tags") or {}
    raw = tags.get("rotate")
    if raw is None:
        for side in stream.get("side_data_list") or []:
            if "rotation" in side:
                raw = side["rotation"]
                break
    if raw is None:
        return 0
    try:
        return int(round(float(raw))) % 360
    except (TypeError, ValueError):
        return 0


def _frame_rate(stream: dict) -> Fraction:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = stream.get(key) or "0/0"
        try:
            rate = Fraction(raw)
        except (ZeroDivisionError, ValueError):
            continue
        if rate > 0:
            return rate
    return Fraction(25, 1)


def _frame_count(stream: dict, fmt: dict, fps: Fraction) -> int:
    raw = stream.get("nb_frames")
    if raw not in (None, "", "N/A"):
        try:
            count = int(raw)
        except ValueError:
            count = 0
        if count > 0:
            return count
    duration_text = stream.get("duration") or fmt.get("duration")
    try:
        duration = float(duration_text)
    except (TypeError, ValueError):
        duration = 0.0
    if duration > 0 and fps > 0:
        return max(1, int(round(duration * float(fps))))
    return 0


def _fps_token(fps: Fraction) -> str:
    return f"{fps.numerator}/{fps.denominator}"
