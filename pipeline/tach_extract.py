"""Visual tachometer arc RPM extractor + A/V sync & HTML verification report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import stft
import soundfile as sf

from pipeline.report import _write_pcm16


RPM_GRID = np.linspace(0.0, 10000.0, 401, dtype=np.float64)  # 25 RPM resolution
AUDIO_HOP = 480  # 100 Hz at 48 kHz


def _build_arc_geometry(
    profile: dict[str, Any],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dense arc centerline (N, 2) and unit normal vectors (N, 2) scaled to video size."""
    sx = width / float(profile.get("ref_width", width))
    sy = height / float(profile.get("ref_height", height))

    anchors = np.asarray(profile["anchors_rpm_xy"], dtype=np.float64)
    rpms = anchors[:, 0]
    xs = anchors[:, 1] * sx
    ys = anchors[:, 2] * sy

    cs_x = CubicSpline(rpms, xs)
    cs_y = CubicSpline(rpms, ys)

    rpm_eval = np.clip(RPM_GRID, float(rpms[0]), float(rpms[-1]))
    cx = cs_x(rpm_eval)
    cy = cs_y(rpm_eval)
    dx = cs_x(rpm_eval, 1)
    dy = cs_y(rpm_eval, 1)
    norm = np.hypot(dx, dy) + 1e-8
    # Normal vector perpendicular to arc
    nx = -dy / norm
    ny = dx / norm

    centers = np.stack([cx, cy], axis=-1)
    normals = np.stack([nx, ny], axis=-1)
    return centers, normals, np.stack([xs, ys], axis=-1)


def _build_sampling_coords(
    centers: np.ndarray,
    normals: np.ndarray,
    half_width: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute integer (N_rpm, N_strip) sampling coordinates for fast frame lookup."""
    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)  # (S,)
    px = centers[:, 0:1] + normals[:, 0:1] * offsets[None, :]
    py = centers[:, 1:2] + normals[:, 1:2] * offsets[None, :]
    ix = np.clip(np.round(px).astype(np.int32), 0, width - 1)
    iy = np.clip(np.round(py).astype(np.int32), 0, height - 1)
    return ix, iy


def _compute_presence_mask(
    cap: cv2.VideoCapture,
    profile: dict[str, Any],
    fps: float,
    n_frames: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read all frames once, compute cluster visibility mask and raw arc RGB strips."""
    sx = width / float(profile.get("ref_width", width))
    sy = height / float(profile.get("ref_height", height))
    y0, x0, y1, x1 = profile["presence_roi"]
    ry0, rx0 = int(round(y0 * sy)), int(round(x0 * sx))
    ry1, rx1 = int(round(y1 * sy)), int(round(x1 * sx))

    # Build reference grayscale template from a known-visible frame (downsampled for speed)
    ref_frame_idx = int(np.clip(round(float(profile["ref_visible_sec"]) * fps), 0, n_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame_idx)
    ok, ref_bgr = cap.read()
    if not ok:
        raise RuntimeError(f"Failed to read reference frame {ref_frame_idx}")
    ref_gray = cv2.cvtColor(ref_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
    tpl_size = (96, 64)
    ref_small = cv2.resize(ref_gray, tpl_size).astype(np.float32)
    ref_small -= np.mean(ref_small)
    ref_norm = float(np.linalg.norm(ref_small)) + 1e-6

    centers, normals, _ = _build_arc_geometry(profile, width, height)
    half_w = int(profile.get("strip_half_width_px", 5))
    ix, iy = _build_sampling_coords(centers, normals, half_w, width, height)

    # Stream video sequentially from frame 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n_rpm, n_strip = ix.shape
    arc_rgb = np.zeros((n_frames, n_rpm, 3), dtype=np.float32)
    arc_max_rgb = np.zeros((n_frames, n_rpm, 3), dtype=np.float32)
    ncc_scores = np.zeros(n_frames, dtype=np.float32)

    idx = 0
    while idx < n_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        # Visibility NCC check on static cluster ROI
        roi_g = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        sm = cv2.resize(roi_g, tpl_size).astype(np.float32)
        sm -= np.mean(sm)
        ncc_scores[idx] = float(np.dot(sm.ravel(), ref_small.ravel()) / (np.linalg.norm(sm) * ref_norm + 1e-6))

        # Sample RGB along arc strip (convert BGR -> RGB)
        strip_bgr = bgr[iy, ix]  # (n_rpm, n_strip, 3)
        strip_rgb = strip_bgr[..., ::-1].astype(np.float32)
        arc_rgb[idx] = np.mean(strip_rgb, axis=1)
        arc_max_rgb[idx] = np.percentile(strip_rgb, 85, axis=1)
        idx += 1

    if idx < n_frames:
        arc_rgb = arc_rgb[:idx]
        arc_max_rgb = arc_max_rgb[:idx]
        ncc_scores = ncc_scores[:idx]

    thresh = float(profile.get("presence_ncc_thresh", 0.60))
    # Smooth NCC slightly (5 frames = 0.16s) to avoid 1-frame compression blips
    ncc_smooth = median_filter(ncc_scores, size=5)
    visible = ncc_smooth >= thresh
    return visible, ncc_scores, np.stack([arc_rgb, arc_max_rgb], axis=0)


def _viterbi_needle_1d(
    needle_sharp: np.ndarray,
    k_min: int,
    k_max: int,
    max_step_bins: int = 85,
) -> np.ndarray:
    """Light 1D Viterbi over [k_min..k_max] to bridge 1-frame motion blur on shifts cleanly.

    At 30 fps (33 ms/frame) and 25 RPM/bin:
    - Normal revving (up to 10,000 RPM/s) = 13 bins/frame.
    - Hard ISR upshift (-2,000 RPM in 1-2 frames) = 40-80 bins/frame.
    """
    sub = needle_sharp[:, k_min : k_max + 1].astype(np.float32)  # (T, K)
    n_t, k_len = sub.shape
    if n_t == 0:
        return np.zeros(0, dtype=np.int32)

    idx = np.arange(k_len, dtype=np.int32)
    dist = np.abs(idx[:, None] - idx[None, :]).astype(np.float32)
    # Very gentle quadratic preference for nearby motion, capped so real shifts (<=85 bins = 2125 RPM/frame)
    # move freely while 1-frame noise spikes far away are rejected
    trans_pen = np.minimum(0.035 * (dist ** 2), 26.0).astype(np.float32)
    trans_pen[dist > max_step_bins] = 48.0

    dp = np.zeros((n_t, k_len), dtype=np.float32)
    backptr = np.zeros((n_t, k_len), dtype=np.int32)
    dp[0] = sub[0]

    for t in range(1, n_t):
        cand = dp[t - 1][:, None] - trans_pen
        best = np.argmax(cand, axis=0)
        dp[t] = sub[t] + cand[best, idx]
        backptr[t] = best

    path = np.zeros(n_t, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_t - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]
    return path + k_min


def _decode_rpm_from_arc(
    arc_pair: np.ndarray,
    visible: np.ndarray,
    style: str,
    rpm_min: float = 500.0,
    rpm_max: float = 8900.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode per-frame RPM and visual confidence (0..1) from sampled arc RGB."""
    arc_mean = arc_pair[0]  # (T, K, 3)
    arc_hi = arc_pair[1]    # (T, K, 3)
    n_frames, k_bins, _ = arc_mean.shape

    rpm_out = np.full(n_frames, np.nan, dtype=np.float32)
    conf_out = np.zeros(n_frames, dtype=np.float32)

    if np.sum(visible) < 10:
        return rpm_out, conf_out

    vis_mean = arc_mean[visible]
    vis_hi = arc_hi[visible]

    # Per-arc-bin dark baseline (10th percentile across visible frames) cancels static dial,
    # blue backlighting, tick marks, and the static dark-red redline band (>8.5k)!
    base_mean = np.percentile(vis_mean, 10, axis=0)  # (K, 3)
    base_hi = np.percentile(vis_hi, 10, axis=0)      # (K, 3)

    d_mean = np.maximum(0.0, arc_mean - base_mean[None, :, :])  # (T, K, 3)
    d_hi = np.maximum(0.0, arc_hi - base_hi[None, :, :])        # (T, K, 3)

    k_min = int(np.searchsorted(RPM_GRID, rpm_min))
    k_max = int(np.searchsorted(RPM_GRID, rpm_max))

    if style in ("red_needle", "needle_plus_trail", "bar_fill", "white_needle"):
        d_mix = 0.65 * d_mean + 0.35 * d_hi
        d_r = d_mix[:, :, 0]
        d_g = d_mix[:, :, 1]
        d_b = d_mix[:, :, 2]

        if style == "white_needle":
            # Blazing pure-white needle shaft sweeping over pitch-black inner moat (LP700-4)
            needle_raw = np.minimum(np.minimum(d_r, d_g), d_b)
        else:
            # Red/white radial needle over blue/dark dial (Aventador S / SVJ)
            white_core = np.minimum(np.minimum(d_r, d_g), d_b)
            blue_glare = np.maximum(0.0, d_b - d_r)
            needle_raw = np.maximum(0.0, d_r - 0.65 * blue_glare) + 1.15 * white_core

        # Narrow spatial high-pass along the arc (21 bins = 525 RPM)
        needle_bg = median_filter(needle_raw, size=(1, 21))
        needle_sharp = np.maximum(0.0, needle_raw - needle_bg)
        needle_sharp = uniform_filter1d(needle_sharp, size=3, axis=1)

        vis_idx = np.where(visible)[0]
        splits = np.where(np.diff(vis_idx) > 1)[0] + 1
        for span in np.split(vis_idx, splits):
            if span.size == 0:
                continue
            path_k = _viterbi_needle_1d(needle_sharp[span], k_min, k_max)
            for local_i, t in enumerate(span):
                pk = int(path_k[local_i])
                peak_val = float(needle_sharp[t, pk])
                rpm_val = float(RPM_GRID[pk])
                if k_min < pk < k_max:
                    ym = float(needle_sharp[t, pk - 1])
                    y0 = float(needle_sharp[t, pk])
                    yp = float(needle_sharp[t, pk + 1])
                    denom = ym - 2.0 * y0 + yp
                    if denom < -1e-4:
                        delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                        rpm_val = float(RPM_GRID[pk] + delta * (RPM_GRID[1] - RPM_GRID[0]))
                rpm_out[t] = rpm_val

                row = needle_sharp[t, k_min : k_max + 1].copy()
                rel_pk = pk - k_min
                row[max(0, rel_pk - 8) : min(row.size, rel_pk + 9)] = 0.0
                runner_up = float(np.max(row)) if row.size else 0.0
                margin = max(0.0, peak_val - runner_up)
                conf_out[t] = float(np.clip((0.55 * peak_val + 0.45 * margin) / 75.0, 0.0, 1.0))

    elif style == "cyan_fill":
        # Solid cyan fill bar from rpm_min up to current RPM, pitch black ahead (Aventador SV yellow dash)
        cyan = np.maximum(0.0, 0.55 * arc_mean[:, :, 2] + 0.45 * arc_mean[:, :, 1] - 0.50 * arc_mean[:, :, 0])
        cyan_scale = np.maximum(np.percentile(cyan[visible], 95, axis=0), 35.0)
        lit = np.clip(cyan / cyan_scale[None, :], 0.0, 1.2)
        lit_s = uniform_filter1d(lit, size=5, axis=1)

        th = 0.42
        centered = lit_s - th
        prefix = np.cumsum(centered, axis=1)
        step_score = 2.0 * prefix - prefix[:, -1:]
        best_k = k_min + np.argmax(step_score[:, k_min : k_max + 1], axis=1)

        for t in range(n_frames):
            if not visible[t]:
                continue
            k = int(best_k[t])
            rpm_val = float(RPM_GRID[k])
            if k_min < k < k_max:
                y0, y1 = float(lit_s[t, k]), float(lit_s[t, k + 1])
                if y0 > th >= y1 and (y0 - y1) > 1e-4:
                    frac = (y0 - th) / (y0 - y1)
                    rpm_val = float(RPM_GRID[k] + np.clip(frac, 0.0, 1.0) * (RPM_GRID[k + 1] - RPM_GRID[k]))
            rpm_out[t] = rpm_val
            behind = float(np.mean(lit_s[t, max(k_min, k - 25) : k + 1]))
            ahead = float(np.mean(lit_s[t, k + 3 : min(k_bins, k + 30)])) if k + 3 < k_bins else 0.0
            conf_out[t] = float(np.clip((behind - ahead) / 0.70, 0.0, 1.0))
    else:
        raise ValueError(f"Unsupported tach style: {style!r}")

    return rpm_out, conf_out


def _estimate_av_lag_ms(
    clean_audio: np.ndarray,
    sr: int,
    vid_times: np.ndarray,
    vid_rpm: np.ndarray,
    visible: np.ndarray,
    max_lag_ms: float = 250.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Measure exact TFT cluster lag vs. audio by maximizing V12 6th/12th-order spectrogram energy."""
    freqs, stft_t, zxx = stft(
        clean_audio,
        fs=sr,
        window="hann",
        nperseg=2048,
        noverlap=2048 - AUDIO_HOP,
        nfft=4096,
        boundary="zeros",
        padded=True,
    )
    # Only keep 0..4000 Hz (~342 bins instead of 4097 -> >10x faster and tiny RAM)
    f_keep = freqs <= 4000.0
    freqs = freqs[f_keep]
    mag = np.abs(zxx[f_keep, :]).astype(np.float32)
    s_db = 20.0 * np.log10(mag + 1e-7)
    bg_db = uniform_filter1d(s_db, size=19, axis=0)
    prom = np.clip(s_db - bg_db, 0.0, 32.0).astype(np.float32)
    prom_dil = maximum_filter1d(prom, size=3, axis=0)
    df = float(freqs[1] - freqs[0])

    # Evaluate physical TFT cluster lags from -50 ms to +120 ms in 10 ms steps
    # Convention: audio_rpm(t) = vid_rpm(t + lag_sec), so positive lag means video lags audio!
    lags_ms = np.arange(-50.0, 121.0, 10.0, dtype=np.float64)
    scores = np.zeros_like(lags_ms)

    valid_v = visible & np.isfinite(vid_rpm) & (vid_rpm >= 1200.0)
    if np.sum(valid_v) < 30:
        return 0.0, lags_ms, scores

    # Focus especially on high-slew / active moments (where lag shifts the ridge visibly!)
    vis_t = vid_times[valid_v]
    vis_r = vid_rpm[valid_v]
    dr = np.abs(np.gradient(vis_r, vis_t))
    weights_v = 1.0 + np.clip(dr / 800.0, 0.0, 4.0)

    # Pre-check which audio frames fall inside contiguous visible windows
    t_vis_mask = np.interp(stft_t, vid_times, valid_v.astype(np.float64)) > 0.99
    t_idx = np.where(t_vis_mask)[0]
    if t_idx.size < 20:
        return 0.0, lags_ms, scores

    t_eval = stft_t[t_idx]
    w_eval = np.interp(t_eval, vis_t, weights_v)
    w_eval /= np.sum(w_eval) + 1e-8

    mults = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float64)
    m_weights = np.array([0.35, 1.0, 0.9, 0.6], dtype=np.float64)

    for li, lag_ms in enumerate(lags_ms):
        q_t = t_eval + lag_ms / 1000.0
        r_eval = np.interp(q_t, vis_t, vis_r)
        f6 = r_eval / 10.0
        total = np.zeros_like(f6)
        for mult, mw in zip(mults, m_weights):
            f_idx = np.clip(np.round((f6 * mult) / df).astype(np.int32), 0, len(freqs) - 1)
            total += mw * prom_dil[f_idx, t_idx]
        scores[li] = float(np.sum(total * w_eval))

    best_lag_ms = float(lags_ms[int(np.argmax(scores))])
    return best_lag_ms, lags_ms, scores


def extract_tach_for_clip(
    clip_dir: Path,
    profile: dict[str, Any],
    reports_dir: Path,
    force: bool = False,
) -> Path:
    """Run visual tach extraction, A/V lag alignment, and build HTML verification report."""
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    clip_key = meta["clip_key"]
    video_path = clip_dir / "video.mp4"
    clean_wav = clip_dir / "clean.wav"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video.mp4 in {clip_dir}")

    tach_npz = clip_dir / "tach_gt.npz"
    tach_json = clip_dir / "tach_gt_summary.json"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 854)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    centers, _, anchor_xy = _build_arc_geometry(profile, width, height)

    if force or not tach_npz.exists():
        visible, ncc_scores, arc_pair = _compute_presence_mask(
            cap, profile, fps, n_frames, width, height
        )
        n_actual = visible.size
        vid_times = np.arange(n_actual, dtype=np.float64) / fps
        vid_rpm, vid_conf = _decode_rpm_from_arc(
            arc_pair,
            visible,
            str(profile["style"]),
            rpm_min=float(profile.get("rpm_min", 500.0)),
            rpm_max=float(profile.get("rpm_max", 8900.0)),
        )

        clean_audio, sr = sf.read(str(clean_wav), dtype="float32", always_2d=False)
        if clean_audio.ndim > 1:
            clean_audio = np.mean(clean_audio, axis=1, dtype=np.float32)

        lag_ms, lags_ms, lag_scores = _estimate_av_lag_ms(
            clean_audio, sr, vid_times, vid_rpm, visible
        )

        # Resample lag-corrected ground-truth RPM to 100 Hz audio frame grid
        duration = float(clean_audio.size / sr)
        n_audio_frames = int(np.floor(duration * 100.0)) + 1
        audio_times = np.arange(n_audio_frames, dtype=np.float64) * 0.01

        # Audio time t corresponds to video time (t + lag_ms/1000)
        q_t = audio_times + lag_ms / 1000.0
        vis_interp = np.interp(q_t, vid_times, visible.astype(np.float64), left=0.0, right=0.0) > 0.95
        valid_pts = visible & np.isfinite(vid_rpm)
        if np.any(valid_pts):
            rpm_100hz = np.interp(q_t, vid_times[valid_pts], vid_rpm[valid_pts]).astype(np.float32)
            conf_100hz = np.interp(q_t, vid_times[valid_pts], vid_conf[valid_pts]).astype(np.float32)
        else:
            rpm_100hz = np.zeros(n_audio_frames, dtype=np.float32)
            conf_100hz = np.zeros(n_audio_frames, dtype=np.float32)
        rpm_100hz[~vis_interp] = np.nan
        conf_100hz[~vis_interp] = 0.0

        np.savez_compressed(
            str(tach_npz),
            vid_times=vid_times.astype(np.float32),
            vid_rpm=vid_rpm.astype(np.float32),
            vid_conf=vid_conf.astype(np.float32),
            vid_visible=visible,
            vid_ncc=ncc_scores.astype(np.float32),
            audio_times=audio_times.astype(np.float32),
            rpm_100hz=rpm_100hz,
            conf_100hz=conf_100hz,
            visible_100hz=vis_interp,
            lag_ms=np.array([lag_ms], dtype=np.float32),
            lags_ms=lags_ms.astype(np.float32),
            lag_scores=lag_scores.astype(np.float32),
        )

        vis_rpms = rpm_100hz[vis_interp & np.isfinite(rpm_100hz)]
        summary = {
            "clip_key": clip_key,
            "source_id": meta["source_id"],
            "video_title": meta.get("video_title", ""),
            "style": profile["style"],
            "fps": fps,
            "duration_sec": duration,
            "visible_sec": float(np.sum(vis_interp) * 0.01),
            "visible_pct": float(100.0 * np.mean(vis_interp)),
            "lag_ms": lag_ms,
            "rpm_min": float(np.min(vis_rpms)) if vis_rpms.size else 0.0,
            "rpm_p05": float(np.percentile(vis_rpms, 5)) if vis_rpms.size else 0.0,
            "rpm_median": float(np.median(vis_rpms)) if vis_rpms.size else 0.0,
            "rpm_p95": float(np.percentile(vis_rpms, 95)) if vis_rpms.size else 0.0,
            "rpm_max": float(np.max(vis_rpms)) if vis_rpms.size else 0.0,
            "avg_visual_conf": float(np.mean(conf_100hz[vis_interp])) if np.any(vis_interp) else 0.0,
        }
        tach_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        summary = json.loads(tach_json.read_text(encoding="utf-8"))

    # --- Build visual & audio verification report ---
    d = np.load(str(tach_npz))
    vid_times = d["vid_times"]
    vid_rpm = d["vid_rpm"]
    vid_visible = d["vid_visible"].astype(bool)
    audio_times = d["audio_times"]
    rpm_100hz = d["rpm_100hz"]
    visible_100hz = d["visible_100hz"].astype(bool)
    lag_ms = float(d["lag_ms"][0])

    assets_dir = reports_dir / "assets" / f"{clip_key}_tach"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Crosshair verification grid: 12 frames spanning low -> mid -> high RPM!
    vis_f = np.where(vid_visible & np.isfinite(vid_rpm))[0]
    if vis_f.size >= 12:
        # Pick 12 stratified frames across the RPM distribution so we inspect idle, cruise, & redline!
        order = np.argsort(vid_rpm[vis_f])
        picks = vis_f[order[np.linspace(0, vis_f.size - 1, 12, dtype=int)]]
    else:
        picks = vis_f

    sx = width / float(profile.get("ref_width", width))
    sy = height / float(profile.get("ref_height", height))
    y0, x0, y1, x1 = profile["presence_roi"]
    ry0, rx0 = max(0, int(round(y0 * sy)) - 10), max(0, int(round(x0 * sx)) - 10)
    ry1, rx1 = min(height, int(round(y1 * sy)) + 10), min(width, int(round(x1 * sx)) + 10)

    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5), dpi=120)
    fig.patch.set_facecolor("#0f1117")
    for ax, fi in zip(axes.flat, picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, bgr = cap.read()
        if not ok:
            ax.axis("off")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb[ry0:ry1, rx0:rx1], extent=[rx0, rx1, ry1, ry0])
        # Draw calibrated arc centerline faintly
        ax.plot(centers[:, 0], centers[:, 1], color="#38bdf8", linewidth=0.9, alpha=0.55)
        ax.scatter(anchor_xy[:, 0], anchor_xy[:, 1], s=10, color="#fbbf24", alpha=0.6)
        r_val = float(vid_rpm[fi])
        k_pt = int(np.clip(round(r_val / 25.0), 0, centers.shape[0] - 1))
        px, py = centers[k_pt]
        ax.scatter([px], [py], s=95, facecolors="none", edgecolors="#22ff66", linewidths=2.2)
        ax.scatter([px], [py], s=18, color="#ff00ff")
        ax.set_title(
            f"t={vid_times[fi]:.2f}s  ->  {int(round(r_val))} RPM",
            color="#e5e9f0",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")
    fig.suptitle(
        f"{clip_key} — Visual Tach Crosshair Verification (12 RPM quantiles, low → redline)",
        color="#ffffff",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(str(assets_dir / "crosshair_grid.png"), facecolor=fig.get_facecolor(), dpi=120)
    plt.close(fig)
    cap.release()

    # 2. Spectrogram + lag-aligned ground-truth tach RPM overlay + pitch-guide preview WAV
    clean_audio, sr = sf.read(str(clean_wav), dtype="float32", always_2d=False)
    if clean_audio.ndim > 1:
        clean_audio = np.mean(clean_audio, axis=1, dtype=np.float32)

    # Focus spectrogram window on the active visible cluster span (up to 90s zoom + full view)
    vis_t_idx = np.where(visible_100hz & np.isfinite(rpm_100hz))[0]
    t_start = float(audio_times[vis_t_idx[0]]) if vis_t_idx.size else 0.0
    t_end = float(audio_times[vis_t_idx[-1]]) if vis_t_idx.size else float(clean_audio.size / sr)

    # Pick a high-action 60s zoom window (highest RPM variance) for crystal-clear visual inspection
    zoom_len = min(60.0, max(10.0, t_end - t_start))
    best_z0 = t_start
    best_var = -1.0
    for z0 in np.arange(t_start, max(t_start + 0.1, t_end - zoom_len + 0.1), 5.0):
        m = visible_100hz & (audio_times >= z0) & (audio_times <= z0 + zoom_len) & np.isfinite(rpm_100hz)
        if np.sum(m) >= int(zoom_len * 50):
            v = float(np.std(rpm_100hz[m]))
            if v > best_var:
                best_var = v
                best_z0 = float(z0)
    z0, z1 = best_z0, min(t_end, best_z0 + zoom_len)

    s0 = max(0, int(z0 * sr))
    s1 = min(clean_audio.size, int(z1 * sr))
    zoom_audio = clean_audio[s0:s1]

    freqs, stft_t, zxx = stft(
        zoom_audio,
        fs=sr,
        window="hann",
        nperseg=2048,
        noverlap=2048 - AUDIO_HOP,
        nfft=4096,
        boundary="zeros",
        padded=True,
    )
    stft_t_abs = stft_t + z0
    f_mask = (freqs >= 40.0) & (freqs <= 4500.0)
    f_vis = freqs[f_mask]
    s_db = 20.0 * np.log10(np.abs(zxx[f_mask, :]) + 1e-6)
    vmax = float(np.percentile(s_db, 99.5))
    vmin = vmax - 65.0

    zm = (audio_times >= z0) & (audio_times <= z1)
    zt = audio_times[zm]
    zrpm = rpm_100hz[zm]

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
        2, 1, figsize=(15, 7.8), dpi=130, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2], "hspace": 0.14}
    )
    ax0 = axes[0]
    ax0.pcolormesh(stft_t_abs, f_vis, s_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax0.set_yscale("log")
    ax0.set_ylim(45.0, 4500.0)
    ax0.set_ylabel("Freq (Hz)")
    ax0.set_title(
        f"{clip_key} — Lag-Aligned Visual Tach Ground Truth on Audio Spectrogram "
        f"(lag={lag_ms:+.0f} ms, zoom {z0:.0f}s–{z1:.0f}s)",
        fontsize=11,
    )
    ax0.plot(zt, zrpm / 10.0, color="#22ff66", linewidth=1.8, alpha=0.92, label="Tach f6 = RPM / 10 (6th order)")
    ax0.plot(zt, zrpm / 5.0, color="#7dd3fc", linewidth=1.0, linestyle=":", alpha=0.65, label="2× f6 (12th order)")
    ax0.plot(zt, zrpm / 20.0, color="#fbbf24", linewidth=0.9, linestyle="--", alpha=0.55, label="0.5× f6 (3rd order)")
    ax0.legend(loc="upper right", fontsize=8.5, facecolor="#151923", edgecolor="#2d3548")
    ax0.grid(True, alpha=0.25)

    ax1 = axes[1]
    ax1.plot(zt, zrpm, color="#22ff66", linewidth=1.8, label="Visual Ground-Truth RPM")
    ax1.set_ylabel("RPM")
    ax1.set_xlabel("Clip Time (s)")
    ax1.set_ylim(0, 9200)
    ax1.set_xlim(z0, z1)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5, facecolor="#151923", edgecolor="#2d3548")

    fig.savefig(str(assets_dir / "tach_spectrogram.png"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Synthesize synchronized 60s zoom previews (original + visual-tach pitch guide!)
    _write_pcm16(assets_dir / "zoom_original.wav", zoom_audio, sr)
    sample_t = z0 + np.arange(zoom_audio.size, dtype=np.float64) / sr
    valid_z = np.isfinite(zrpm)
    if np.any(valid_z):
        f6_inst = np.interp(sample_t, zt[valid_z], (zrpm[valid_z] / 10.0).astype(np.float64))
        vis_inst = np.interp(sample_t, zt, valid_z.astype(np.float64))
        phase = 2.0 * np.pi * np.cumsum(f6_inst) / sr
        guide = 0.78 * np.sin(phase) + 0.22 * np.sin(2.0 * phase)
        env = np.sqrt(uniform_filter1d(zoom_audio.astype(np.float64) ** 2, size=max(1, int(0.05 * sr))) + 1e-10)
        mixed = 0.85 * zoom_audio.astype(np.float64) + guide * env * 0.26 * vis_inst
        _write_pcm16(assets_dir / "zoom_pitch_guide.wav", mixed, sr)

    # 4. Write HTML report
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_html = reports_dir / f"{clip_key}_tach.html"
    rel = f"assets/{clip_key}_tach"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Tach Ground Truth: {html.escape(clip_key)}</title>
<style>
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0b0e14; color:#e5e9f0; margin:0; padding:24px; }}
  h1 {{ margin:0 0 8px 0; font-size:22px; }}
  h2 {{ margin:0 0 12px 0; font-size:15px; color:#cbd5e1; text-transform:uppercase; letter-spacing:.05em; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin:16px 0; }}
  .kpi {{ background:#141923; border:1px solid #263043; border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:#94a3b8; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; color:#34d399; }}
  .card {{ background:#141923; border:1px solid #263043; border-radius:12px; padding:16px; margin-bottom:18px; }}
  .plot-img {{ width:100%; border-radius:8px; border:1px solid #263043; display:block; }}
  .player-row {{ display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap; }}
  .mode-btn {{ background:#1e2636; color:#e2e8f0; border:1px solid #334155; border-radius:8px; padding:8px 14px; cursor:pointer; font-weight:600; }}
  .mode-btn.active {{ background:#0284c7; border-color:#38bdf8; color:#fff; }}
  audio {{ width:100%; height:40px; }}
</style>
</head>
<body>
  <h1>Tach Ground Truth: {html.escape(clip_key)} &mdash; {html.escape(summary.get("video_title", ""))}</h1>
  <div class="muted">Style: {html.escape(summary["style"])} &bull; Zoom audio preview: {z0:.1f}s &ndash; {z1:.1f}s</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Tach Visible</div><div class="val">{summary["visible_sec"]:.1f}s</div><div class="muted">{summary["visible_pct"]:.1f}% of {summary["duration_sec"]:.1f}s</div></div>
    <div class="kpi"><div class="lbl">RPM Range (p05&ndash;p95)</div><div class="val">{int(summary["rpm_p05"])}&ndash;{int(summary["rpm_p95"])}</div><div class="muted">max {int(summary["rpm_max"])} &bull; min {int(summary["rpm_min"])}</div></div>
    <div class="kpi"><div class="lbl">Measured TFT Lag</div><div class="val">{summary["lag_ms"]:+.0f} ms</div><div class="muted">auto-aligned to audio</div></div>
    <div class="kpi"><div class="lbl">Avg Visual Conf</div><div class="val">{summary["avg_visual_conf"]:.2f}</div><div class="muted">at {summary["fps"]:.2f} fps</div></div>
  </div>

  <section class="card">
    <h2>Synchronized A/B Audio Check (Zoom Window {z0:.0f}s&ndash;{z1:.0f}s)</h2>
    <div class="player-row">
      <button id="btn-orig" class="mode-btn active" onclick="switchTrack('orig')">1. Original Audio</button>
      <button id="btn-guide" class="mode-btn" onclick="switchTrack('guide')">2. Visual-Tach Pitch Guide (Verify Sync!)</button>
      <span id="time-readout" class="muted" style="margin-left:auto;">{z0:.2f}s</span>
    </div>
    <audio id="player" controls preload="auto" src="{rel}/zoom_original.wav"></audio>
  </section>

  <section class="card">
    <h2>Ground-Truth Tach RPM Overlaid on Audio Spectrogram</h2>
    <img class="plot-img" src="{rel}/tach_spectrogram.png" />
  </section>

  <section class="card">
    <h2>12-Frame Visual Crosshair Verification (Green Circle = Extracted RPM)</h2>
    <img class="plot-img" src="{rel}/crosshair_grid.png" />
  </section>

<script>
  const z0 = {z0:.3f};
  const tracks = {{ orig: "{rel}/zoom_original.wav", guide: "{rel}/zoom_pitch_guide.wav" }};
  const player = document.getElementById("player");
  const readout = document.getElementById("time-readout");
  let mode = "orig";
  player.addEventListener("timeupdate", () => {{ readout.textContent = (z0 + player.currentTime).toFixed(2) + "s"; }});
  function switchTrack(m) {{
    if (m === mode) return;
    const t = player.currentTime, playing = !player.paused;
    mode = m;
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
    document.getElementById("btn-" + m).classList.add("active");
    player.src = tracks[m];
    player.addEventListener("loadedmetadata", function onM() {{
      player.removeEventListener("loadedmetadata", onM);
      player.currentTime = Math.min(t, player.duration || t);
      if (playing) player.play();
    }});
  }}
</script>
</body>
</html>
"""
    report_html.write_text(page, encoding="utf-8")
    return report_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract visual ground-truth RPM from calibrated tach clips.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tach_seed"))
    parser.add_argument("--calibrations", type=Path, default=Path("tach_calibrations.json"))
    parser.add_argument("--clip", type=str, default=None, help="Optional single clip_key (e.g. YppGvdSV7Hg_full)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cals = json.loads(args.calibrations.read_text(encoding="utf-8"))["profiles"]
    clips_root = args.data_dir / "clips"
    reports_dir = args.data_dir / "reports"

    for clip_dir in sorted(clips_root.iterdir()):
        if not clip_dir.is_dir():
            continue
        if args.clip and clip_dir.name != args.clip:
            continue
        meta_path = clip_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src_id = meta["source_id"]
        if src_id not in cals:
            print(f"Skipping {clip_dir.name}: no calibration profile for {src_id}")
            continue
        print(f"\n=== Extracting visual tach RPM: {clip_dir.name} ===")
        rep = extract_tach_for_clip(clip_dir, cals[src_id], reports_dir, force=args.force)
        s = json.loads((clip_dir / "tach_gt_summary.json").read_text(encoding="utf-8"))
        print(
            f"  Visible: {s['visible_sec']:.1f}s ({s['visible_pct']:.1f}%) | "
            f"RPM(p05-p95): {int(s['rpm_p05'])}-{int(s['rpm_p95'])} (max {int(s['rpm_max'])}) | "
            f"TFT lag: {s['lag_ms']:+.0f} ms | Conf: {s['avg_visual_conf']:.2f}"
        )
        print(f"  Report: {rep.resolve()}")


if __name__ == "__main__":
    main()
