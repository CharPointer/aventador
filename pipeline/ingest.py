"""Stage 1: Download timestamped segments with yt-dlp and standardize audio."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from .manifest import SegmentSpec


def _run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc


def _check_tools() -> tuple[str, str]:
    ytdlp = shutil.which("yt-dlp")
    ffmpeg = shutil.which("ffmpeg")
    if not ytdlp:
        raise RuntimeError("yt-dlp not found on PATH.")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    return ytdlp, ffmpeg


def _fetch_video_title(ytdlp: str, url: str) -> str:
    try:
        proc = subprocess.run(
            [ytdlp, "--no-playlist", "--get-title", url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return ""


def _standardize_audio(
    raw_wav_path: Path,
    clean_wav_path: Path,
    highpass_hz: float,
) -> dict[str, Any]:
    """Apply DC removal and gentle zero-phase sub-sonic high-pass filtering."""
    audio, sr = sf.read(str(raw_wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)

    raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    raw_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
    dc_offset = float(np.mean(audio.astype(np.float64))) if audio.size else 0.0

    cleaned = audio.astype(np.float64) - dc_offset
    if highpass_hz > 0 and audio.size > 64:
        sos = butter(2, highpass_hz, btype="highpass", fs=sr, output="sos")
        cleaned = sosfiltfilt(sos, cleaned)

    peak_after = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    gain_applied = 1.0
    # Prevent filter overshoot clipping without touching dynamics otherwise.
    if peak_after > 0.99:
        gain_applied = 0.99 / peak_after
        cleaned = cleaned * gain_applied

    sf.write(str(clean_wav_path), cleaned.astype(np.float32), sr, subtype="FLOAT")

    return {
        "actual_sample_rate": int(sr),
        "num_samples": int(audio.size),
        "actual_duration_sec": float(audio.size / sr) if sr else 0.0,
        "raw_peak": raw_peak,
        "raw_rms": raw_rms,
        "raw_rms_dbfs": float(20.0 * np.log10(max(raw_rms, 1e-12))),
        "dc_offset": dc_offset,
        "highpass_hz": float(highpass_hz),
        "post_hp_peak": float(np.max(np.abs(cleaned))) if cleaned.size else 0.0,
        "safety_gain_applied": gain_applied,
    }


def _ytdlp_download_with_fallback(
    ytdlp: str,
    url: str,
    out_template: str,
    format_candidates: list[str],
) -> None:
    last_err: Exception | None = None
    for fmt in format_candidates:
        try:
            _run_cmd(
                [
                    ytdlp,
                    "--no-playlist",
                    "--no-warnings",
                    "-f",
                    fmt,
                    "-o",
                    out_template,
                    url,
                ]
            )
            return
        except RuntimeError as exc:
            last_err = exc
    raise RuntimeError(f"All yt-dlp format candidates failed for {url}: {last_err}")


def _ensure_source_cached(
    ytdlp: str,
    spec: SegmentSpec,
    cache_dir: Path,
    force: bool = False,
) -> tuple[Path, Path | None]:
    """Download source media once via yt-dlp's native downloader with HLS/m3u8 fallback."""
    src_dir = cache_dir / spec.source_id
    src_dir.mkdir(parents=True, exist_ok=True)

    def _find_prefix(prefix: str) -> Path | None:
        matches = sorted(p for p in src_dir.iterdir() if p.is_file() and p.name.startswith(prefix))
        return matches[0] if matches else None

    audio_src = _find_prefix("audio.")
    video_src = _find_prefix("video.") if spec.tach else None

    if force or audio_src is None:
        if audio_src is not None:
            audio_src.unlink(missing_ok=True)
        _ytdlp_download_with_fallback(
            ytdlp,
            spec.url,
            str(src_dir / "audio.%(ext)s"),
            [
                "bestaudio[protocol^=m3u8]/bestaudio/best",
                "bestaudio/best",
                "18/best",
            ],
        )
        audio_src = _find_prefix("audio.")
        if audio_src is None:
            raise RuntimeError(f"yt-dlp produced no cached audio for {spec.source_id}")

    if spec.tach and (force or video_src is None):
        if video_src is not None:
            video_src.unlink(missing_ok=True)
        _ytdlp_download_with_fallback(
            ytdlp,
            spec.url,
            str(src_dir / "video.%(ext)s"),
            [
                "bestvideo[height<=480][ext=mp4][protocol^=m3u8]/bestvideo[height<=720][ext=mp4][protocol^=m3u8]",
                "bestvideo[height<=720][protocol^=m3u8]/best[height<=720][protocol^=m3u8]",
                "bestvideo[height<=720][ext=mp4]/best[height<=720]/18",
            ],
        )
        video_src = _find_prefix("video.")

    return audio_src, video_src


def ingest_segment(
    spec: SegmentSpec,
    data_dir: Path,
    force: bool = False,
    title_cache: dict[str, str] | None = None,
) -> Path:
    """Download source via yt-dlp cache and slice exact timestamped segment with ffmpeg."""
    ytdlp, ffmpeg = _check_tools()

    clip_dir = data_dir / "clips" / spec.clip_key
    clip_dir.mkdir(parents=True, exist_ok=True)

    raw_wav = clip_dir / "raw.wav"
    clean_wav = clip_dir / "clean.wav"
    meta_path = clip_dir / "meta.json"
    video_mp4 = clip_dir / "video.mp4"

    if (
        not force
        and raw_wav.exists()
        and clean_wav.exists()
        and meta_path.exists()
        and (not spec.tach or video_mp4.exists())
    ):
        return clip_dir

    cache_dir = data_dir / "_cache"
    audio_src, video_src = _ensure_source_cached(ytdlp, spec, cache_dir, force=False)

    dur = max(0.1, spec.end_sec - spec.start_sec)

    # Slice exact audio segment to 48 kHz mono float32 WAV
    _run_cmd(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{spec.start_sec:.3f}",
            "-i",
            str(audio_src),
            "-t",
            f"{dur:.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(spec.sample_rate),
            "-c:a",
            "pcm_f32le",
            str(raw_wav),
        ]
    )

    # Slice exact synced video segment when tach=True
    has_video = False
    if spec.tach and video_src is not None and video_src.exists():
        _run_cmd(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{spec.start_sec:.3f}",
                "-i",
                str(video_src),
                "-t",
                f"{dur:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "22",
                str(video_mp4),
            ]
        )
        has_video = video_mp4.exists()

    audio_stats = _standardize_audio(raw_wav, clean_wav, spec.highpass_hz)

    title = ""
    if title_cache is not None and spec.url in title_cache:
        title = title_cache[spec.url]
    else:
        title = _fetch_video_title(ytdlp, spec.url)
        if title_cache is not None:
            title_cache[spec.url] = title

    meta = spec.to_metadata_dict()
    meta["video_title"] = title
    meta["has_video"] = has_video
    meta["audio_stats"] = audio_stats
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return clip_dir
