"""Run RealBasicVSR on one video through ffmpeg pipes."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from app.paths import WEIGHTS
from app.worker.ffmpeg_pipe import (
    FrameReader,
    VideoInfo,
    chunk_plan,
    nvenc_available,
    open_decoder,
    open_encoder,
    probe,
    require_ffmpeg,
)
from vendor.realbasicvsr import RealBasicVSRNet, load_generator_weights

OVERLAP = 2


def emit(kind: str, message: str) -> None:
    print(f"{kind}: {message}", flush=True)


def format_eta(seconds: float) -> str:
    """Human-readable remaining-time label for STATUS lines."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"残り約 {total}秒"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        if secs == 0:
            return f"残り約 {minutes}分"
        return f"残り約 {minutes}分{secs}秒"
    hours, minutes = divmod(minutes, 60)
    if minutes == 0:
        return f"残り約 {hours}時間"
    return f"残り約 {hours}時間{minutes}分"


def restore_video(
    source: Path,
    output: Path,
    *,
    chunk_size: int = 4,
    overlap: int = OVERLAP,
    max_long_side: int = 720,
    weights: Path | None = None,
) -> None:
    if chunk_size not in (2, 4, 8):
        raise ValueError("チャンクサイズは 2、4、8 のいずれかです。")
    if not source.is_file():
        raise FileNotFoundError(source)
    weight_path = weights or WEIGHTS
    if not weight_path.is_file():
        raise FileNotFoundError(f"重みが見つかりません: {weight_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA が使えません。NVIDIA ドライバを確認してください。")

    ffmpeg, _ffprobe = require_ffmpeg()
    emit("STATUS", "入力を解析しています")
    info = probe(source, max_long_side)
    if info.resized:
        emit(
            "STATUS",
            f"長辺 {max(info.display_width, info.display_height)}px を "
            f"{max(info.model_width, info.model_height)}px に縮小します",
        )
    elif max_long_side <= 0:
        emit(
            "STATUS",
            f"解像度制限なし（{info.model_width}x{info.model_height}）で処理します",
        )
    use_nvenc, nvenc_reason = nvenc_available(ffmpeg)
    if not use_nvenc and nvenc_reason:
        print(nvenc_reason, file=sys.stderr, flush=True)
    if info.audio_codec and not info.audio_copy:
        emit("STATUS", f"音声 {info.audio_codec} は AAC に変換します")

    emit("STATUS", "モデルを読み込んでいます")
    model = RealBasicVSRNet().cuda().eval()
    load_generator_weights(model, weight_path)
    torch.backends.cudnn.benchmark = True
    encode_label = "NVENCエンコード中" if use_nvenc else "x264エンコード中"
    emit("STATUS", encode_label)

    output.parent.mkdir(parents=True, exist_ok=True)
    decoder = open_decoder(info)
    encoder = open_encoder(info, output, use_nvenc)
    written = 0
    finished = False
    try:
        reader = FrameReader(decoder, info)
        plan = chunk_plan(info.frame_count, chunk_size, overlap)
        chunk_times: list[float] = []
        for index, (start, end, keep_from, keep_count) in enumerate(plan):
            chunk_started = time.perf_counter()
            try:
                window = reader.take(start, end)
            except EOFError as exc:
                if written < 1:
                    raise RuntimeError(str(exc)) from exc
                emit("STATUS", "解析より早く映像が終わったため、そこまでを出力します")
                break
            kept = _infer_window(model, window, keep_from, keep_count, info)
            _write_frames(encoder, kept)
            written += int(kept.shape[0])
            reader.release_before(max(0, (start + keep_from + keep_count) - overlap))
            chunk_times.append(time.perf_counter() - chunk_started)
            remaining_chunks = len(plan) - (index + 1)
            if remaining_chunks > 0 and chunk_times:
                average = sum(chunk_times) / len(chunk_times)
                emit("STATUS", f"{encode_label}（{format_eta(average * remaining_chunks)}）")
            emit("PROGRESS", f"{written}/{info.frame_count}")
            if encoder.process.poll() not in (None, 0):
                raise RuntimeError("エンコードが止まりました。 " + encoder.stderr_text())
        _close_stdin(encoder)
        decoder.stop()
        encode_code = encoder.wait()
        if encode_code != 0:
            raise RuntimeError("ffmpeg が失敗しました。 " + encoder.stderr_text())
        if written < 1:
            raise RuntimeError("出力フレームがありません。")
        finished = True
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA のメモリが不足しました。チャンクを 2 にするか、"
            "入力上限解像度を下げるか、より短い辺の動画で試してください。 "
            f"{exc}"
        ) from exc
    finally:
        decoder.stop()
        if not finished:
            _close_stdin(encoder)
            encoder.stop()
            if output.exists():
                output.unlink()
    emit("PROGRESS", f"{written}/{written}")
    emit("STATUS", "完了")


def _infer_window(
    model: torch.nn.Module,
    frames: list[np.ndarray],
    keep_from: int,
    keep_count: int,
    info: VideoInfo,
) -> np.ndarray:
    stack = np.stack(frames, axis=0)
    batch = torch.from_numpy(stack).permute(0, 3, 1, 2).unsqueeze(0)
    batch = batch.to(device="cuda", dtype=torch.float32).div_(255.0)
    with torch.inference_mode():
        restored = model(batch)
    kept = restored[:, keep_from : keep_from + keep_count]
    image = (
        kept.clamp(0, 1)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .permute(0, 1, 3, 4, 2)
        .contiguous()
    )
    array = image[0].cpu().numpy()
    del batch, restored, kept, image
    torch.cuda.empty_cache()
    expected = (keep_count, info.output_height, info.output_width, 3)
    if array.shape != expected:
        raise RuntimeError(f"出力形状が {array.shape} です。想定は {expected}。")
    return array


def _write_frames(encoder, frames: np.ndarray) -> None:
    stdin = encoder.process.stdin
    if stdin is None:
        raise RuntimeError("エンコーダの入力パイプがありません。")
    try:
        for frame in frames:
            stdin.write(np.ascontiguousarray(frame).tobytes())
        stdin.flush()
    except OSError as exc:
        raise RuntimeError("エンコードが止まりました。 " + encoder.stderr_text()) from exc


def _close_stdin(encoder) -> None:
    stdin = encoder.process.stdin
    if stdin is None or stdin.closed:
        return
    try:
        stdin.close()
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="ChronoFuse streaming worker")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=4, choices=(2, 4, 8))
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--max-long-side", type=int, default=720)
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        _bind_child_cleanup()
        restore_video(
            args.input,
            args.output,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            max_long_side=args.max_long_side,
            weights=args.weights,
        )
    except Exception as exc:
        emit("ERROR", str(exc))
        print(exc, file=sys.stderr, flush=True)
        return 1
    return 0


def _bind_child_cleanup() -> None:
    """Kill ffmpeg children if this worker is terminated."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    job_limit_kill_on_close = 0x2000
    job_extended_limit = 9

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimit),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return
    info = ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = job_limit_kill_on_close
    if not kernel32.SetInformationJobObject(
        job,
        job_extended_limit,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        kernel32.CloseHandle(job)
        return
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        kernel32.CloseHandle(job)
        return
    # The handle must stay open for the life of the worker.
    _bind_child_cleanup.handle = job  # type: ignore[attr-defined]


if __name__ == "__main__":
    raise SystemExit(main())
