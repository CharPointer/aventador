"""CLI entrypoint for the Aventador audio data-gathering & inspection pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from pipeline.analyze import analyze_clip
from pipeline.ingest import ingest_segment
from pipeline.manifest import load_manifest
from pipeline.report import build_batch_dashboard, build_clip_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, standardize, analyze, and inspect Aventador engine clips."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("clips.json"),
        help="Path to clips manifest JSON (default: clips.json)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for clips and reports (default: data)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Filter to a single source ID (e.g. KgOA6axfxM8)",
    )
    parser.add_argument(
        "--segment",
        type=str,
        default=None,
        help="Filter to a single segment ID (e.g. seg01)",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Also process entries marked enabled=false in manifest",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="ingest,analyze,report",
        help="Comma-separated stages to run: ingest,analyze,report",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run selected stages even if outputs already exist",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    specs = load_manifest(
        args.manifest,
        source_filter=args.source,
        segment_filter=args.segment,
        include_disabled=args.include_disabled,
    )
    if not specs:
        print("No matching enabled segments found in manifest.")
        return

    reports_dir = args.data_dir / "reports"
    title_cache: dict[str, str] = {}

    print(f"Processing {len(specs)} segment(s) | stages={sorted(stages)}")
    for spec in specs:
        t0 = time.perf_counter()
        clip_dir = args.data_dir / "clips" / spec.clip_key
        print(f"\n=== {spec.clip_key} ({spec.start_sec:.1f}s -> {spec.end_sec:.1f}s) ===")

        if "ingest" in stages:
            print("  [1/3] Ingesting audio via yt-dlp + ffmpeg...")
            clip_dir = ingest_segment(
                spec, args.data_dir, force=args.force, title_cache=title_cache
            )

        if "analyze" in stages:
            print("  [2/3] Analyzing V12 RPM track, load proxy, pops & quality masks...")
            summary_path = analyze_clip(clip_dir, force=args.force)
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            print(
                f"        Usable: {s['usable_pct']:.1f}% ({s['usable_sec']:.1f}s/{s['duration_sec']:.1f}s) | "
                f"RPM(p05-p95): {int(s['rpm_p05'])}-{int(s['rpm_p95'])} (max {int(s['rpm_max'])}) | "
                f"Conf: {s['avg_usable_confidence']:.2f} | "
                f"Clip: {s['clipped_pct']:.1f}% | Speech: {s['speech_anomaly_pct']:.1f}% | "
                f"Wind: {s['wind_pct']:.1f}% | Pops: {s['pop_event_count']}"
            )

        if "report" in stages:
            print("  [3/3] Generating HTML inspection report & audio previews...")
            rep_path = build_clip_report(clip_dir, reports_dir, force=args.force)
            print(f"        Report: {rep_path.resolve()}")

        print(f"  Done in {time.perf_counter() - t0:.1f}s")

    if "report" in stages:
        idx_path = build_batch_dashboard(args.data_dir, reports_dir)
        print(f"\nBatch dashboard: {idx_path.resolve()}")


if __name__ == "__main__":
    main()
