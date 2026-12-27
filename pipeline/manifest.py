"""Manifest parsing and validation for clips.json."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


def parse_timestamp(value: str | int | float) -> float:
    """Convert HH:MM:SS, MM:SS, or numeric seconds into float seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        raise ValueError("Empty timestamp")
    parts = text.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60.0 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)
    raise ValueError(f"Unsupported timestamp format: {value!r}")


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.s or HH:MM:SS.s for yt-dlp / display."""
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    rem = seconds - hours * 3600
    minutes = int(rem // 60)
    secs = rem - minutes * 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


@dataclass
class SegmentSpec:
    source_id: str
    segment_id: str
    url: str
    start_sec: float
    end_sec: float
    mic: str
    spec: str
    tach: bool
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    source_notes: str = ""
    sample_rate: int = 48000
    highpass_hz: float = 28.0
    rpm_min: float = 650.0
    rpm_max: float = 9000.0

    @property
    def clip_key(self) -> str:
        return f"{self.source_id}_{self.segment_id}"

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "clip_key": self.clip_key,
            "source_id": self.source_id,
            "segment_id": self.segment_id,
            "url": self.url,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "start_str": format_timestamp(self.start_sec),
            "end_str": format_timestamp(self.end_sec),
            "duration_sec": self.duration_sec,
            "mic": self.mic,
            "spec": self.spec,
            "tach": self.tach,
            "tags": self.tags,
            "notes": self.notes,
            "source_notes": self.source_notes,
            "sample_rate": self.sample_rate,
            "highpass_hz": self.highpass_hz,
            "rpm_min": self.rpm_min,
            "rpm_max": self.rpm_max,
        }


def load_manifest(
    manifest_path: Path,
    source_filter: str | None = None,
    segment_filter: str | None = None,
    include_disabled: bool = False,
) -> list[SegmentSpec]:
    """Load enabled segment specs from clips.json with optional filtering."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    default_sr = int(defaults.get("sample_rate", 48000))
    default_hp = float(defaults.get("highpass_hz", 28.0))
    default_rpm_min = float(defaults.get("rpm_min", 650.0))
    default_rpm_max = float(defaults.get("rpm_max", 9000.0))
    default_padding = float(defaults.get("padding_sec", 0.0))

    specs: list[SegmentSpec] = []
    for src in raw.get("sources", []):
        source_id = str(src["id"])
        enabled = bool(src.get("enabled", True))
        if not include_disabled and not enabled and source_filter != source_id:
            continue
        if source_filter and source_id != source_filter:
            continue

        src_padding = float(src.get("padding_sec", default_padding))
        for seg in src.get("segments", []):
            seg_enabled = bool(seg.get("enabled", True))
            seg_id = str(seg["id"])
            if not include_disabled and not seg_enabled and segment_filter != seg_id:
                continue
            if segment_filter and seg_id != segment_filter:
                continue

            padding = float(seg.get("padding_sec", src_padding))
            start_sec = max(0.0, parse_timestamp(seg["start"]) - padding)
            end_sec = parse_timestamp(seg["end"]) + padding
            if end_sec <= start_sec:
                raise ValueError(
                    f"Segment {source_id}/{seg_id} has end ({end_sec}) <= start ({start_sec})"
                )

            specs.append(
                SegmentSpec(
                    source_id=source_id,
                    segment_id=seg_id,
                    url=str(src["url"]),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    mic=str(src.get("mic", "unknown")),
                    spec=str(src.get("spec", "unknown")),
                    tach=bool(src.get("tach", False)),
                    tags=list(seg.get("tags", [])),
                    notes=str(seg.get("notes", "")),
                    source_notes=str(src.get("notes", "")),
                    sample_rate=int(seg.get("sample_rate", src.get("sample_rate", default_sr))),
                    highpass_hz=float(seg.get("highpass_hz", src.get("highpass_hz", default_hp))),
                    rpm_min=float(seg.get("rpm_min", src.get("rpm_min", default_rpm_min))),
                    rpm_max=float(seg.get("rpm_max", src.get("rpm_max", default_rpm_max))),
                )
            )
    return specs
