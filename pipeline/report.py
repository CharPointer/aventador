"""Stage 3: Generate single-clip HTML inspection reports, audio previews, and batch dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft
import soundfile as sf


def _write_pcm16(path: Path, audio: np.ndarray, sr: int) -> None:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio * (0.98 / peak)
    sf.write(str(path), np.clip(audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")


def _synthesize_previews(
    clean_audio: np.ndarray,
    sr: int,
    times: np.ndarray,
    f6_hz: np.ndarray,
    confidence: np.ndarray,
    usable: np.ndarray,
    out_dir: Path,
) -> None:
    """Create browser-compatible PCM16 previews: original, pitch-guide mix, and kept-only."""
    n_samples = clean_audio.size
    sample_t = np.arange(n_samples, dtype=np.float64) / sr

    # 1. Browser-playable PCM16 copy of clean audio
    _write_pcm16(out_dir / "preview_original.wav", clean_audio, sr)

    # 2. Pitch-guide mix (clean audio + gentle phase-continuous sine at tracked f6 & 2*f6)
    f6_inst = np.interp(sample_t, times.astype(np.float64), f6_hz.astype(np.float64))
    conf_inst = np.interp(sample_t, times.astype(np.float64), confidence.astype(np.float64))
    phase = 2.0 * np.pi * np.cumsum(f6_inst) / sr
    guide_wave = 0.78 * np.sin(phase) + 0.22 * np.sin(2.0 * phase)

    # Match guide loudness gently to local audio envelope (~ -14 dB below engine)
    env = np.sqrt(uniform_filter1d(clean_audio.astype(np.float64) ** 2, size=max(1, int(0.05 * sr))) + 1e-10)
    gate = np.clip((conf_inst - 0.25) / 0.35, 0.0, 1.0)
    guide_scaled = guide_wave * env * 0.28 * gate
    mixed = 0.85 * clean_audio.astype(np.float64) + guide_scaled
    _write_pcm16(out_dir / "preview_pitch_guide.wav", mixed, sr)

    # 3. Kept-only audio (smooth 25 ms fade on usable mask)
    usable_f = np.interp(sample_t, times.astype(np.float64), usable.astype(np.float64))
    smooth_gate = uniform_filter1d(usable_f, size=max(1, int(0.025 * sr)))
    kept = clean_audio.astype(np.float64) * smooth_gate
    _write_pcm16(out_dir / "preview_kept_only.wav", kept, sr)


def _find_contiguous_spans(times: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Return [(t_start, t_end), ...] for contiguous True regions."""
    spans: list[tuple[float, float]] = []
    if mask.size == 0 or not np.any(mask):
        return spans
    dt = float(times[1] - times[0]) if times.size > 1 else 0.01
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    starts = np.where(padded[1:] & (~padded[:-1]))[0]
    ends = np.where((~padded[1:]) & padded[:-1])[0]
    for s, e in zip(starts, ends):
        t0 = float(times[s])
        t1 = float(times[min(e - 1, times.size - 1)] + dt)
        spans.append((t0, t1))
    return spans


def _render_inspection_plots(
    clean_audio: np.ndarray,
    sr: int,
    data: dict[str, np.ndarray],
    summary: dict[str, Any],
    assets_dir: Path,
) -> None:
    """Render full 3-panel inspection PNG and compact batch thumbnail PNG."""
    times = data["times"]
    rpm = data["rpm"]
    f6_hz = data["f6_hz"]
    confidence = data["confidence"]
    load_proxy = data["load_proxy"]
    clipped = data["clipped"].astype(bool)
    low_signal = data["low_signal"].astype(bool)
    wind = data["wind"].astype(bool)
    speech = data["speech_or_anomaly"].astype(bool)
    pops = data["pop_or_shift"].astype(bool)
    usable = data["usable"].astype(bool)

    duration = float(clean_audio.size / sr)

    # Spectrogram for visualization
    freqs, stft_t, zxx = stft(
        clean_audio,
        fs=sr,
        window="hann",
        nperseg=2048,
        noverlap=2048 - 480,
        nfft=4096,
        boundary="zeros",
        padded=True,
    )
    f_mask = (freqs >= 40.0) & (freqs <= 4500.0)
    f_vis = freqs[f_mask]
    s_db = 20.0 * np.log10(np.abs(zxx[f_mask, :]) + 1e-6)
    vmax = float(np.percentile(s_db, 99.5))
    vmin = vmax - 65.0

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#151923",
            "axes.edgecolor": "#2d3548",
            "axes.labelcolor": "#d8dee9",
            "xtick.color": "#9aa5b8",
            "ytick.color": "#9aa5b8",
            "text.color": "#e5e9f0",
            "grid.color": "#262d3d",
        }
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 9.5),
        dpi=130,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.4, 0.95], "hspace": 0.14},
    )

    # --- Panel 1: Log-frequency spectrogram + overlaid f6 & 2*f6 ---
    ax0 = axes[0]
    ax0.pcolormesh(stft_t, f_vis, s_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax0.set_yscale("log")
    ax0.set_ylim(45.0, 4500.0)
    ax0.set_ylabel("Freq (Hz)")
    ax0.set_title(
        f"{summary['clip_key']}  |  {summary.get('video_title', '')[:70]}  "
        f"[{summary['start_str']} - {summary['end_str']}]",
        fontsize=11,
        pad=8,
    )

    # Color-coded f6 track by confidence (cyan = confident, red = low confidence)
    pts = np.array([times, f6_hz]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    colors = np.where(confidence[:-1] >= 0.32, "#22d3ee", "#f87171")
    lc = LineCollection(segs, colors=colors, linewidths=1.8, alpha=0.92, label="Tracked f6 (6th order)")
    ax0.add_collection(lc)
    ax0.plot(times, f6_hz * 2.0, linestyle=":", linewidth=1.1, color="#7dd3fc", alpha=0.65, label="2× f6 (12th order)")
    ax0.legend(loc="upper right", fontsize=8, facecolor="#151923", edgecolor="#2d3548")
    ax0.grid(True, alpha=0.25)

    # --- Panel 2: Tracked RPM + Load Proxy + Shaded Anomaly Spans ---
    ax1 = axes[1]
    for mask_arr, color, label in [
        (clipped, "#ef4444", "Mic Clipping"),
        (speech, "#f59e0b", "Speech/Anomaly"),
        (wind, "#3b82f6", "Wind"),
        (low_signal, "#64748b", "Low Signal"),
    ]:
        spans = _find_contiguous_spans(times, mask_arr)
        for i, (t0, t1) in enumerate(spans):
            ax1.axvspan(t0, t1, color=color, alpha=0.25, label=label if i == 0 else None)

    for i, t_pop in enumerate(summary.get("pop_events_sec", [])):
        ax1.axvline(t_pop, color="#e879f9", alpha=0.65, linewidth=1.0, linestyle="--", label="Pop / Shift" if i == 0 else None)

    ax1.plot(times, rpm, color="#fbbf24", linewidth=1.7, label="Tracked RPM")
    ax1.set_ylabel("RPM", color="#fbbf24")
    ax1.set_ylim(0, max(9200.0, float(np.max(rpm)) * 1.06))
    ax1.grid(True, alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.plot(times, load_proxy, color="#34d399", linewidth=1.1, alpha=0.8, label="Load Proxy")
    ax1_r.set_ylabel("Load Proxy (0–1)", color="#34d399")
    ax1_r.set_ylim(-0.05, 1.15)
    ax1_r.tick_params(axis="y", colors="#34d399")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper right",
        ncol=4,
        fontsize=7.5,
        facecolor="#151923",
        edgecolor="#2d3548",
    )

    # --- Panel 3: Waveform + Confidence + Quality Ribbon ---
    ax2 = axes[2]
    # Downsample waveform envelope for clean fast plotting
    n_env = min(3000, clean_audio.size)
    if n_env > 10:
        chunks = np.array_split(clean_audio, n_env)
        wf_t = np.linspace(0.0, duration, n_env)
        wf_max = np.array([float(np.max(c)) for c in chunks])
        wf_min = np.array([float(np.min(c)) for c in chunks])
        ax2.fill_between(wf_t, wf_min, wf_max, color="#60a5fa", alpha=0.45, linewidth=0)
    ax2.plot(times, confidence * 0.9, color="#a7f3d0", linewidth=1.0, alpha=0.85, label="Tracking Conf.")

    # Quality ribbon along bottom (-1.18 to -1.0)
    ribbon = np.zeros((1, times.size, 3), dtype=np.float32)
    # Default: low confidence (slate)
    ribbon[0, :] = [0.35, 0.40, 0.48]
    ribbon[0, usable] = [0.13, 0.77, 0.45]       # green
    ribbon[0, pops & usable] = [0.85, 0.35, 0.90] # magenta
    ribbon[0, wind] = [0.23, 0.51, 0.96]         # blue
    ribbon[0, speech] = [0.96, 0.62, 0.04]       # amber/orange
    ribbon[0, clipped] = [0.94, 0.27, 0.27]      # red
    ax2.imshow(ribbon, aspect="auto", extent=[0.0, duration, -1.22, -1.0], interpolation="nearest")

    ax2.set_ylim(-1.25, 1.08)
    ax2.set_xlim(0.0, duration)
    ax2.set_ylabel("Wave / Mask")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8, facecolor="#151923", edgecolor="#2d3548")

    fig.savefig(str(assets_dir / "inspection.png"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Compact thumbnail for batch dashboard ---
    tfig, tax = plt.subplots(figsize=(3.4, 1.15), dpi=90)
    tax.pcolormesh(stft_t, f_vis, s_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    tax.set_yscale("log")
    tax.set_ylim(50.0, 4000.0)
    tax.plot(times, f6_hz, color="#22d3ee", linewidth=1.0, alpha=0.9)
    tax.axis("off")
    tfig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    tfig.savefig(str(assets_dir / "thumb.png"), facecolor="#0f1117")
    plt.close(tfig)


def _extract_tach_strip(
    video_path: Path,
    times: np.ndarray,
    rpm: np.ndarray,
    assets_dir: Path,
    n_frames_out: int = 8,
) -> list[dict[str, Any]]:
    """Extract evenly spaced video frames for visual tach cross-checking when tach=True."""
    if not video_path.exists():
        return []
    try:
        import cv2
    except ImportError:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return []

    items: list[dict[str, Any]] = []
    frame_indices = np.linspace(0, max(0, total - 1), min(n_frames_out, total), dtype=int)
    for i, fidx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok:
            continue
        t_sec = float(fidx / fps)
        rpm_val = float(np.interp(t_sec, times, rpm))
        fname = f"tach_{i:02d}.jpg"
        cv2.imwrite(str(assets_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        items.append({"file": fname, "time_sec": round(t_sec, 2), "rpm": int(round(rpm_val))})
    cap.release()
    return items


def build_clip_report(clip_dir: Path, reports_dir: Path, force: bool = False) -> Path:
    """Build single-clip HTML inspection report and audio previews."""
    summary = json.loads((clip_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    npz = np.load(str(clip_dir / "analysis.npz"))
    data = {k: npz[k] for k in npz.files}

    clip_key = summary["clip_key"]
    assets_dir = reports_dir / "assets" / clip_key
    assets_dir.mkdir(parents=True, exist_ok=True)
    report_html = reports_dir / f"{clip_key}.html"

    clean_audio, sr = sf.read(str(clip_dir / "clean.wav"), dtype="float32", always_2d=False)
    if clean_audio.ndim > 1:
        clean_audio = np.mean(clean_audio, axis=1, dtype=np.float32)

    if force or not (assets_dir / "preview_pitch_guide.wav").exists():
        _synthesize_previews(
            clean_audio,
            sr,
            data["times"],
            data["f6_hz"],
            data["confidence"],
            data["usable"].astype(bool),
            assets_dir,
        )

    if force or not (assets_dir / "inspection.png").exists():
        _render_inspection_plots(clean_audio, sr, data, summary, assets_dir)

    tach_frames = _extract_tach_strip(
        clip_dir / "video.mp4", data["times"], data["rpm"], assets_dir
    )

    # Collect quick-jump timestamps for anomalies & pops
    times = data["times"]
    jump_items: list[tuple[str, float, str]] = []
    for t_pop in summary.get("pop_events_sec", [])[:20]:
        jump_items.append(("Pop/Shift", t_pop, "badge-pop"))
    for label, key, css in [
        ("Mic Clipping", "clipped", "badge-red"),
        ("Speech/Anom", "speech_or_anomaly", "badge-orange"),
        ("Wind", "wind", "badge-blue"),
    ]:
        for t0, t1 in _find_contiguous_spans(times, data[key].astype(bool))[:8]:
            if t1 - t0 >= 0.03:
                jump_items.append((f"{label} ({t1 - t0:.1f}s)", round(t0, 2), css))
    jump_items.sort(key=lambda x: x[1])

    jumps_html = "".join(
        f'<button class="jump-btn {css}" onclick="jumpTo({t:.2f})">{html.escape(lbl)} @ {t:.1f}s</button>'
        for lbl, t, css in jump_items
    ) or '<span class="muted">No flagged anomalies or pop bursts detected.</span>'

    tach_html = ""
    if tach_frames:
        cards = "".join(
            f'<div class="tach-card" onclick="jumpTo({item["time_sec"]:.2f})">'
            f'<img src="assets/{clip_key}/{item["file"]}" />'
            f'<div>{item["time_sec"]:.2f}s &bull; <b>{item["rpm"]} RPM</b></div></div>'
            for item in tach_frames
        )
        tach_html = f"""
        <section class="card">
          <h2>Dash / Tach Visual Cross-Check</h2>
          <div class="tach-grid">{cards}</div>
        </section>
        """

    rel = f"assets/{clip_key}"
    usable_cls = "good" if summary["usable_pct"] >= 75 else ("warn" if summary["usable_pct"] >= 45 else "bad")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Inspect: {html.escape(clip_key)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0b0e14; color:#e5e9f0; margin:0; padding:24px; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; margin-bottom:20px; flex-wrap:wrap; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; }}
  h2 {{ margin:0 0 12px 0; font-size:15px; color:#cbd5e1; text-transform:uppercase; letter-spacing:.05em; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#141923; border:1px solid #263043; border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:#94a3b8; letter-spacing:.05em; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .good {{ color:#34d399; }} .warn {{ color:#fbbf24; }} .bad {{ color:#f87171; }}
  .card {{ background:#141923; border:1px solid #263043; border-radius:12px; padding:16px; margin-bottom:18px; }}
  .player-row {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:12px; }}
  .mode-btn {{ background:#1e2636; color:#e2e8f0; border:1px solid #334155; border-radius:8px; padding:8px 14px; cursor:pointer; font-weight:600; }}
  .mode-btn.active {{ background:#0284c7; border-color:#38bdf8; color:#fff; }}
  audio {{ width:100%; height:40px; }}
  .jumps {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
  .jump-btn {{ border:none; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; color:#fff; font-weight:600; }}
  .badge-pop {{ background:#9333ea; }}
  .badge-red {{ background:#dc2626; }}
  .badge-orange {{ background:#d97706; }}
  .badge-blue {{ background:#2563eb; }}
  .plot-img {{ width:100%; border-radius:8px; border:1px solid #263043; display:block; }}
  .tach-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(180px, 1fr)); gap:10px; }}
  .tach-card {{ background:#0f131c; border:1px solid #263043; border-radius:8px; padding:6px; cursor:pointer; text-align:center; font-size:12px; }}
  .tach-card img {{ width:100%; border-radius:5px; display:block; margin-bottom:5px; }}
  .pill {{ display:inline-block; background:#1e293b; border:1px solid #334155; border-radius:999px; padding:3px 10px; font-size:12px; margin-right:6px; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>{html.escape(clip_key)} &mdash; {html.escape(summary.get("video_title") or summary["source_id"])}</h1>
      <div class="muted">
        <span class="pill">mic: {html.escape(summary["mic"])}</span>
        <span class="pill">spec: {html.escape(summary["spec"])}</span>
        <span class="pill">window: {html.escape(summary["start_str"])} &ndash; {html.escape(summary["end_str"])}</span>
        <span class="pill"><a href="{html.escape(summary["url"])}" target="_blank">YouTube Source</a></span>
      </div>
      <div class="muted" style="margin-top:6px;">{html.escape(meta.get("source_notes", ""))} {html.escape(meta.get("notes", ""))}</div>
    </div>
    <div><a href="index.html">&larr; Batch Dashboard</a></div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Usable Audio</div><div class="val {usable_cls}">{summary["usable_pct"]:.1f}%</div><div class="muted">{summary["usable_sec"]:.1f}s / {summary["duration_sec"]:.1f}s</div></div>
    <div class="kpi"><div class="lbl">RPM Range (Usable)</div><div class="val">{int(summary["rpm_p05"])}&ndash;{int(summary["rpm_p95"])}</div><div class="muted">max {int(summary["rpm_max"])} &bull; med {int(summary["rpm_median"])}</div></div>
    <div class="kpi"><div class="lbl">Track Confidence</div><div class="val">{summary["avg_usable_confidence"]:.2f}</div><div class="muted">in-comb {summary["avg_in_comb_ratio"]*100:.0f}%</div></div>
    <div class="kpi"><div class="lbl">Mic Clipping</div><div class="val {'bad' if summary['clipped_pct'] > 2 else ''}">{summary["clipped_pct"]:.1f}%</div><div class="muted">raw peak {summary["raw_peak"]:.3f}</div></div>
    <div class="kpi"><div class="lbl">Speech / Anomaly</div><div class="val {'warn' if summary['speech_anomaly_pct'] > 5 else ''}">{summary["speech_anomaly_pct"]:.1f}%</div><div class="muted">wind {summary["wind_pct"]:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Pops / Shift Bangs</div><div class="val" style="color:#e879f9;">{summary["pop_event_count"]}</div><div class="muted">preserved events</div></div>
  </div>

  <section class="card">
    <h2>Synchronized A/B Audio Inspector</h2>
    <div class="player-row">
      <button id="btn-orig" class="mode-btn active" onclick="switchTrack('orig')">1. Original (Clean 48k)</button>
      <button id="btn-guide" class="mode-btn" onclick="switchTrack('guide')">2. Pitch-Guide Overlay (Verify RPM!)</button>
      <button id="btn-kept" class="mode-btn" onclick="switchTrack('kept')">3. Kept-Only (Anomalies Muted)</button>
      <span id="time-readout" class="muted" style="margin-left:auto;">0.00s</span>
    </div>
    <audio id="player" controls preload="auto" src="{rel}/preview_original.wav"></audio>
    <div class="jumps">{jumps_html}</div>
  </section>

  <section class="card">
    <h2>Spectrogram, RPM Track, Load Proxy &amp; Quality Masks</h2>
    <img class="plot-img" src="{rel}/inspection.png" alt="Inspection Plot" />
    <div class="muted" style="margin-top:8px;">
      Ribbon colors: <b style="color:#22c55e;">Green</b>=Usable, <b style="color:#e879f9;">Magenta</b>=Pop/Shift (kept),
      <b style="color:#ef4444;">Red</b>=Mic Clipping, <b style="color:#f59e0b;">Orange</b>=Speech/Anomaly,
      <b style="color:#3b82f6;">Blue</b>=Wind, <b style="color:#94a3b8;">Gray</b>=Low Signal / Low Conf.
    </div>
  </section>

  {tach_html}

<script>
  const tracks = {{
    orig: "{rel}/preview_original.wav",
    guide: "{rel}/preview_pitch_guide.wav",
    kept: "{rel}/preview_kept_only.wav"
  }};
  const player = document.getElementById("player");
  const readout = document.getElementById("time-readout");
  let currentMode = "orig";

  player.addEventListener("timeupdate", () => {{
    readout.textContent = player.currentTime.toFixed(2) + "s";
  }});

  function switchTrack(mode) {{
    if (mode === currentMode) return;
    const t = player.currentTime;
    const wasPlaying = !player.paused;
    currentMode = mode;
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    document.getElementById("btn-" + mode).classList.add("active");
    player.src = tracks[mode];
    player.addEventListener("loadedmetadata", function onMeta() {{
      player.removeEventListener("loadedmetadata", onMeta);
      player.currentTime = Math.min(t, player.duration || t);
      if (wasPlaying) player.play();
    }});
  }}

  function jumpTo(sec) {{
    player.currentTime = Math.max(0, sec - 0.5);
    player.play();
  }}
</script>
</body>
</html>
"""
    report_html.write_text(page, encoding="utf-8")
    return report_html


def build_batch_dashboard(data_dir: Path, reports_dir: Path) -> Path:
    """Build reports/index.html aggregating all analyzed clips, sorted worst-first."""
    clips_root = data_dir / "clips"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    all_usable_rpms: list[np.ndarray] = []

    if clips_root.exists():
        for clip_dir in sorted(clips_root.iterdir()):
            s_path = clip_dir / "analysis_summary.json"
            npz_path = clip_dir / "analysis.npz"
            if not s_path.exists():
                continue
            s = json.loads(s_path.read_text(encoding="utf-8"))
            summaries.append(s)
            if npz_path.exists():
                d = np.load(str(npz_path))
                u = d["usable"].astype(bool)
                if np.any(u):
                    all_usable_rpms.append(d["rpm"][u])

    # Sort worst usable % first so problematic clips stand out immediately
    summaries.sort(key=lambda x: (x.get("usable_pct", 0.0), x.get("avg_usable_confidence", 0.0)))

    total_dur = sum(s["duration_sec"] for s in summaries)
    total_usable = sum(s["usable_sec"] for s in summaries)
    total_pops = sum(s["pop_event_count"] for s in summaries)
    usable_pct_all = (100.0 * total_usable / total_dur) if total_dur > 0 else 0.0

    # Render combined RPM coverage histogram
    hist_path = reports_dir / "assets" / "rpm_histogram.png"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    if all_usable_rpms:
        rpms_cat = np.concatenate(all_usable_rpms)
        plt.rcParams.update(
            {
                "figure.facecolor": "#141923",
                "axes.facecolor": "#0f131c",
                "axes.edgecolor": "#2d3548",
                "axes.labelcolor": "#cbd5e1",
                "xtick.color": "#94a3b8",
                "ytick.color": "#94a3b8",
                "text.color": "#e5e9f0",
            }
        )
        fig, ax = plt.subplots(figsize=(10, 2.4), dpi=115)
        ax.hist(rpms_cat, bins=np.arange(500, 9250, 250), color="#38bdf8", edgecolor="#0f131c", alpha=0.88)
        ax.set_xlabel("RPM (Usable Frames)")
        ax.set_ylabel("Frames (100 Hz)")
        ax.set_title("Dataset RPM Coverage", fontsize=10)
        ax.grid(True, alpha=0.2)
        fig.savefig(str(hist_path), bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

    rows_html = ""
    for s in summaries:
        key = s["clip_key"]
        u_cls = "good" if s["usable_pct"] >= 75 else ("warn" if s["usable_pct"] >= 45 else "bad")
        rows_html += f"""
        <tr>
          <td><a href="{html.escape(key)}.html"><img class="thumb" src="assets/{html.escape(key)}/thumb.png" /></a></td>
          <td>
            <a href="{html.escape(key)}.html"><b>{html.escape(key)}</b></a><br/>
            <span class="muted">{html.escape(s.get("start_str", ""))}&ndash;{html.escape(s.get("end_str", ""))} &bull; {html.escape(s["mic"])} &bull; {html.escape(s["spec"])}</span>
          </td>
          <td class="{u_cls}"><b>{s["usable_pct"]:.1f}%</b><br/><span class="muted">{s["usable_sec"]:.1f}s / {s["duration_sec"]:.1f}s</span></td>
          <td>{int(s["rpm_p05"])}&ndash;{int(s["rpm_p95"])}<br/><span class="muted">max {int(s["rpm_max"])}</span></td>
          <td>{s["avg_usable_confidence"]:.2f}</td>
          <td class="{'bad' if s['clipped_pct'] > 2 else ''}">{s["clipped_pct"]:.1f}%</td>
          <td class="{'warn' if s['speech_anomaly_pct'] > 5 else ''}">{s["speech_anomaly_pct"]:.1f}%</td>
          <td>{s["wind_pct"]:.1f}%</td>
          <td style="color:#e879f9;"><b>{s["pop_event_count"]}</b></td>
        </tr>
        """

    hist_block = (
        '<section class="card"><h2>RPM Coverage Across All Usable Frames</h2>'
        '<img style="width:100%;max-width:960px;border-radius:8px;" src="assets/rpm_histogram.png" /></section>'
        if hist_path.exists()
        else ""
    )

    index_html = reports_dir / "index.html"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Aventador Dataset Inspection Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0b0e14; color:#e5e9f0; margin:0; padding:24px; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  h1 {{ margin:0 0 16px 0; font-size:24px; }}
  h2 {{ margin:0 0 12px 0; font-size:14px; color:#cbd5e1; text-transform:uppercase; letter-spacing:.05em; }}
  .muted {{ color:#94a3b8; font-size:12px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#141923; border:1px solid #263043; border-radius:10px; padding:14px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:#94a3b8; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .card {{ background:#141923; border:1px solid #263043; border-radius:12px; padding:16px; margin-bottom:18px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:10px 10px; border-bottom:1px solid #222b3c; text-align:left; vertical-align:middle; }}
  th {{ color:#94a3b8; font-size:11px; text-transform:uppercase; letter-spacing:.05em; }}
  .thumb {{ width:150px; height:52px; object-fit:cover; border-radius:5px; border:1px solid #2d3548; display:block; }}
  .good {{ color:#34d399; }} .warn {{ color:#fbbf24; }} .bad {{ color:#f87171; }}
</style>
</head>
<body>
  <h1>Aventador Audio Dataset &mdash; Batch Inspection Dashboard</h1>
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Clips Analyzed</div><div class="val">{len(summaries)}</div></div>
    <div class="kpi"><div class="lbl">Usable Audio</div><div class="val good">{total_usable:.1f}s</div><div class="muted">{usable_pct_all:.1f}% of {total_dur:.1f}s raw</div></div>
    <div class="kpi"><div class="lbl">Detected Pops/Shifts</div><div class="val" style="color:#e879f9;">{total_pops}</div></div>
  </div>
  {hist_block}
  <section class="card">
    <h2>Clips (Sorted Worst Usable % First)</h2>
    <table>
      <thead>
        <tr>
          <th>Spectrogram</th><th>Clip</th><th>Usable</th><th>RPM (p05&ndash;p95)</th>
          <th>Conf</th><th>Mic Clip</th><th>Speech/Anom</th><th>Wind</th><th>Pops</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </section>
</body>
</html>
"""
    index_html.write_text(page, encoding="utf-8")
    return index_html
