"""Package verified tach-labeled Aventador clips into a clean Kaggle-ready DDSP dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import stft
import soundfile as sf

from pipeline.analyze import _detect_clipping_frames


SAMPLE_RATE = 48000
HOP_LENGTH = 480  # 100 Hz control rate
WIN_LENGTH = 2048
N_FFT = 4096

# 9 verified high-confidence clips (excludes translucent _1H6oDr3tig_full)
VERIFIED_CLIPS: list[dict[str, Any]] = [
    {"clip_key": "JSg6Rttm5Cw_full", "car_id": 0, "car_name": "svj_f1_exhaust",    "split": "train", "min_conf": 0.50},
    {"clip_key": "jfIeSBvvKzI_full", "car_id": 1, "car_name": "lp700_stock",       "split": "train", "min_conf": 0.55},
    {"clip_key": "ysgPOwGicDg_full", "car_id": 2, "car_name": "aventador_s_stock", "split": "train", "min_conf": 0.45},
    {"clip_key": "uALFpyu_XtY_full", "car_id": 2, "car_name": "aventador_s_stock", "split": "train", "min_conf": 0.55},
    {"clip_key": "YppGvdSV7Hg_full", "car_id": 2, "car_name": "aventador_s_stock", "split": "train", "min_conf": 0.55},
    {"clip_key": "po10tKRjGAY_full", "car_id": 2, "car_name": "aventador_s_stock", "split": "train", "min_conf": 0.55},
    {"clip_key": "odly5F8jgTw_full", "car_id": 3, "car_name": "svj_stock",         "split": "train", "min_conf": 0.55},
    {"clip_key": "MG9TbhzmkLo_full", "car_id": 4, "car_name": "sv_stock",          "split": "train", "min_conf": 0.42},
    # Hold out 42YbTTK7ESc_full (clean full-screen SVJ 0-344) for A/B listening validation!
    {"clip_key": "42YbTTK7ESc_full", "car_id": 3, "car_name": "svj_stock",         "split": "val",   "min_conf": 0.55},
]


def _finelock_rpm_to_audio(
    mag: np.ndarray,
    freqs: np.ndarray,
    rpm_vis: np.ndarray,
    rpm_ok: np.ndarray,
    max_pct: float = 0.08,
    n_scales: int = 97,
) -> tuple[np.ndarray, float]:
    """Snap visual tach RPM to exact sub-Hz audio harmonic peaks strictly within +/-8%.

    Hard-clamped around the visual tach so octave errors are mathematically impossible,
    while eliminating +/-1-3% dial offsets, 30 fps stairsteps, and TFT lag jitter that
    otherwise cause DDSP harmonic collapse under MRSTFT loss.
    """
    n_frames = rpm_vis.size
    if n_frames < 5 or not np.any(rpm_ok):
        return rpm_vis.copy(), 0.0

    # Keep <= 5500 Hz for harmonic comb prominence
    fk = freqs <= 5500.0
    f_sub = freqs[fk]
    df = float(f_sub[1] - f_sub[0])
    s_db = 20.0 * np.log10(mag[fk, :] + 1e-7)
    bg_db = uniform_filter1d(s_db, size=25, axis=0)
    prom = np.clip(s_db - bg_db, 0.0, 32.0).astype(np.float32)

    scales = np.linspace(1.0 - max_pct, 1.0 + max_pct, n_scales, dtype=np.float64)
    # Gentle prior pulling toward 1.0 during low-SNR/wind moments
    prior = (-0.35 * ((scales - 1.0) / 0.04) ** 2).astype(np.float32)

    orders = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    weights = np.array([0.55, 1.30, 0.45, 1.15, 0.95, 0.80, 0.65, 0.55, 0.45, 0.35], dtype=np.float32)

    # Vectorized harmonic comb evaluation (n_scales, n_frames) in small time chunks for low RAM
    scores = np.zeros((n_scales, n_frames), dtype=np.float32)
    f_max_idx = f_sub.size - 1.001
    chunk_t = 1000
    for t0 in range(0, n_frames, chunk_t):
        t1 = min(n_frames, t0 + chunk_t)
        f6_base = (rpm_vis[t0:t1] / 10.0).astype(np.float64)  # (Tc,)
        sc_blk = np.broadcast_to(prior[:, None], (n_scales, t1 - t0)).copy()
        w_tot = np.zeros((n_scales, t1 - t0), dtype=np.float32)
        for mult, w in zip(orders, weights):
            target_f = scales[:, None] * (f6_base[None, :] * mult)  # (S, Tc)
            valid = (target_f >= f_sub[1]) & (target_f <= f_sub[-2])
            idx_f = np.clip(target_f / df, 0.0, f_max_idx)
            i0 = np.floor(idx_f).astype(np.int32)
            frac = (idx_f - i0).astype(np.float32)
            t_rel = np.arange(t1 - t0, dtype=np.int32)[None, :]
            v0 = prom[i0, t0 + t_rel]
            v1 = prom[i0 + 1, t0 + t_rel]
            val = (v0 * (1.0 - frac) + v1 * frac) * valid.astype(np.float32)
            sc_blk += w * val
            w_tot += w * valid.astype(np.float32)
        scores[:, t0:t1] = sc_blk / np.maximum(w_tot, 1.0)

    # Smooth 1D Viterbi over scale multiplier s(t) so fine-lock tracks seamlessly without jitter
    idx_s = np.arange(n_scales, dtype=np.int32)
    dist = np.abs(idx_s[:, None] - idx_s[None, :]).astype(np.float32)
    # Allow fast adjustment on shifts, prefer smooth scale evolution otherwise
    trans = np.minimum(0.45 * (dist ** 2), 6.0).astype(np.float32)

    dp = np.zeros((n_scales, n_frames), dtype=np.float32)
    back = np.zeros((n_scales, n_frames), dtype=np.int32)
    dp[:, 0] = scores[:, 0]
    for t in range(1, n_frames):
        cand = dp[:, t - 1][:, None] - trans
        best = np.argmax(cand, axis=0)
        dp[:, t] = scores[:, t] + cand[best, idx_s]
        back[:, t] = best

    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_frames - 2, -1, -1):
        path[t] = back[path[t + 1], t + 1]

    # Parabolic sub-bin refinement
    ref_scale = scales[path].copy()
    step_s = float(scales[1] - scales[0])
    for t in range(n_frames):
        k = int(path[t])
        if 0 < k < n_scales - 1:
            ym, y0, yp = float(scores[k - 1, t]), float(scores[k, t]), float(scores[k + 1, t])
            denom = ym - 2.0 * y0 + yp
            if denom < -1e-5:
                delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                ref_scale[t] = scales[k] + delta * step_s

    rpm_locked = (rpm_vis.astype(np.float64) * ref_scale).astype(np.float32)
    med_shift_pct = float(np.median(np.abs(ref_scale[rpm_ok] - 1.0)) * 100.0)
    return rpm_locked, med_shift_pct


def _process_verified_clip(
    clip_dir: Path,
    cfg: dict[str, Any],
    out_clips_dir: Path,
) -> dict[str, Any]:
    raw_audio, sr_raw = sf.read(str(clip_dir / "raw.wav"), dtype="float32", always_2d=False)
    clean_audio, sr = sf.read(str(clip_dir / "clean.wav"), dtype="float32", always_2d=False)
    if raw_audio.ndim > 1:
        raw_audio = np.mean(raw_audio, axis=1, dtype=np.float32)
    if clean_audio.ndim > 1:
        clean_audio = np.mean(clean_audio, axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sr}")

    d = np.load(str(clip_dir / "tach_gt.npz"))
    gt_t = d["audio_times"].astype(np.float64)
    gt_rpm = d["rpm_100hz"].astype(np.float64)
    gt_conf = d["conf_100hz"].astype(np.float64)
    gt_vis = d["visible_100hz"].astype(bool)

    # Exact 100 Hz control frame count aligned with 48 kHz audio (hop = 480)
    n_frames = clean_audio.size // HOP_LENGTH
    n_samples = n_frames * HOP_LENGTH
    clean_audio = clean_audio[:n_samples]
    raw_audio = raw_audio[:n_samples]
    times = (np.arange(n_frames, dtype=np.float64) + 0.5) * (HOP_LENGTH / sr)

    vis = np.interp(times, gt_t, gt_vis.astype(np.float64), left=0.0, right=0.0) > 0.95
    conf = np.interp(times, gt_t, gt_conf, left=0.0, right=0.0).astype(np.float32)
    valid_src = gt_vis & np.isfinite(gt_rpm)
    rpm = np.interp(times, gt_t[valid_src], gt_rpm[valid_src]).astype(np.float32)
    rpm_ok = vis & (conf >= float(cfg["min_conf"])) & np.isfinite(rpm) & (rpm >= 550.0) & (rpm <= 8950.0)

    # High-res STFT aligned with 100 Hz control frames (nfft=8192 -> 5.86 Hz bins for sub-Hz lock!)
    freqs, stft_t, zxx = stft(
        clean_audio,
        fs=sr,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=8192,
        boundary="zeros",
        padded=True,
    )
    zxx = zxx[:, :n_frames]
    f_keep = freqs <= 8000.0
    freqs = freqs[f_keep]
    mag = np.abs(zxx[f_keep, :]).astype(np.float32)
    power = mag ** 2
    df = float(freqs[1] - freqs[0])

    # Sub-Hz audio harmonic fine-locking strictly within +/-8% of visual tach RPM!
    rpm_visual = rpm.copy()
    rpm, med_finelock_pct = _finelock_rpm_to_audio(mag, freqs, rpm_visual, rpm_ok)
    rpm_ok = rpm_ok & np.isfinite(rpm) & (rpm >= 550.0) & (rpm <= 9100.0)

    # Frame RMS
    frames_2d = clean_audio.reshape(n_frames, HOP_LENGTH)
    rms = np.sqrt(np.mean(frames_2d.astype(np.float64) ** 2, axis=1) + 1e-12).astype(np.float32)
    rms_db = (20.0 * np.log10(np.maximum(rms, 1e-7))).astype(np.float32)

    # Pre-HPF mic clipping mask
    clipped = _detect_clipping_frames(raw_audio, HOP_LENGTH, n_frames)

    # Harmonic SNR using EXACT known visual RPM (much cleaner than blind audio!)
    f6 = rpm / 10.0
    eng_band = (freqs >= 60.0) & (freqs <= 5500.0)
    eng_pow_tot = np.sum(power[eng_band, :], axis=0) + 1e-12

    harm_mask = np.zeros_like(power, dtype=bool)
    orders = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    for mult in orders:
        c = f6 * mult
        bw = np.maximum(16.0, c * 0.045)
        lo = np.clip(np.floor((c - bw) / df).astype(np.int32), 0, freqs.size - 1)
        hi = np.clip(np.ceil((c + bw) / df).astype(np.int32), 0, freqs.size - 1)
        for t in range(n_frames):
            harm_mask[lo[t] : hi[t] + 1, t] = True

    in_harm_pow = np.sum(power * (harm_mask & eng_band[:, None]), axis=0)
    harm_ratio = (in_harm_pow / eng_pow_tot).astype(np.float32)

    # Wind / heavy non-engine rumble check (sub-220 Hz non-harmonic energy overwhelming engine)
    low_band = (freqs >= 28.0) & (freqs <= 220.0)
    mid_band = (freqs >= 220.0) & (freqs <= 4500.0)
    low_nonharm = np.sum(power * (low_band[:, None] & (~harm_mask)), axis=0)
    mid_harm = np.sum(power * (mid_band[:, None] & harm_mask), axis=0) + 1e-12
    wind_heavy = (low_nonharm / (low_nonharm + mid_harm) > 0.85) & (harm_ratio < 0.14)

    active_ref_db = float(np.percentile(rms_db[rpm_ok], 80)) if np.any(rpm_ok) else -25.0
    too_quiet = rms_db < max(-52.0, active_ref_db - 32.0)

    # Exact derivative dRPM/dt (smooth 50 ms gradient so 30 fps stairsteps don't add noise)
    rpm_smooth = uniform_filter1d(rpm.astype(np.float64), size=5)
    drpm_dt = np.gradient(rpm_smooth, 0.01).astype(np.float32)

    # Overrun pop / ISR shift-bang tagging (kept as metadata for Phase-2 transient modeling)
    flux_band = (freqs >= 300.0) & (freqs <= 7500.0)
    log_spec = np.log1p(mag[flux_band, :] * 20.0)
    pos_flux = np.sum(np.maximum(0.0, np.diff(log_spec, axis=1, prepend=log_spec[:, :1])), axis=0)
    flux_med = median_filter(pos_flux, size=31)
    flux_mad = median_filter(np.abs(pos_flux - flux_med), size=31) + 1e-6
    flux_z = (pos_flux - flux_med) / (1.4826 * flux_mad)
    rms_med = median_filter(rms, size=25) + 1e-7
    rms_spike_db = 20.0 * np.log10(np.maximum(rms, 1e-7) / rms_med)

    is_shift = (np.abs(drpm_dt) > 2500.0) & rpm_ok
    is_pop = rpm_ok & (~too_quiet) & (
        ((flux_z > 4.0) & (rms_spike_db > 3.0) & (drpm_dt < -120.0))
        | ((flux_z > 5.5) & (rms_spike_db > 5.0))
    )
    is_pop_or_shift = maximum_filter1d((is_pop | is_shift).astype(np.float32), size=7) > 0.5

    # Usable frame mask for continuous engine DDSP training
    usable = rpm_ok & (~clipped) & (~wind_heavy) & (~too_quiet) & ((harm_ratio >= 0.12) | is_pop_or_shift)

    # Per-recording loudness calibration: align 95th-pct active RMS to -12 dBFS (preserves full dynamics!)
    ref_mask = usable if np.sum(usable) >= 50 else rpm_ok
    p95_rms = float(np.percentile(rms[ref_mask], 95)) if np.any(ref_mask) else 0.1
    target_rms = float(10.0 ** (-12.0 / 20.0))  # ~0.2512
    gain = target_rms / max(p95_rms, 1e-5)
    norm_audio = clean_audio.astype(np.float64) * gain
    peak_val = float(np.max(np.abs(norm_audio))) if norm_audio.size else 0.0
    if peak_val > 0.98:
        norm_audio *= 0.98 / peak_val
        gain *= 0.98 / peak_val

    # Clean throttle/load proxy (0..1): loudness + harmonic brightness + acceleration
    hi_band = (freqs >= 900.0) & (freqs <= 5500.0)
    lo_band = (freqs >= 70.0) & (freqs <= 900.0)
    hi_harm = np.sum(power * (harm_mask & hi_band[:, None]), axis=0) + 1e-12
    lo_harm = np.sum(power * (harm_mask & lo_band[:, None]), axis=0) + 1e-12
    bright_db = (10.0 * np.log10(hi_harm / lo_harm)).astype(np.float32)

    rms_cal_db = rms_db + float(20.0 * np.log10(max(gain, 1e-6)))
    r_p10, r_p95 = np.percentile(rms_cal_db[ref_mask], [10, 95]) if np.any(ref_mask) else (-30.0, -12.0)
    b_p10, b_p95 = np.percentile(bright_db[ref_mask], [10, 95]) if np.any(ref_mask) else (-12.0, 2.0)

    rms_n = np.clip((rms_cal_db - r_p10) / max(r_p95 - r_p10, 6.0), 0.0, 1.0)
    br_n = np.clip((bright_db - b_p10) / max(b_p95 - b_p10, 4.0), 0.0, 1.0)
    acc_n = np.clip(0.5 + drpm_dt / 2000.0, 0.0, 1.0)
    load = uniform_filter1d((0.40 * rms_n + 0.35 * br_n + 0.25 * acc_n).astype(np.float32), size=7)
    load = np.clip(load, 0.0, 1.0).astype(np.float32)

    # Save compact PCM16 audio + float32 100 Hz control curves
    audio_i16 = np.clip(np.round(norm_audio * 32767.0), -32768, 32767).astype(np.int16)
    out_npz = out_clips_dir / f"{cfg['clip_key']}.npz"
    np.savez_compressed(
        str(out_npz),
        audio_i16=audio_i16,
        sample_rate=np.array([sr], dtype=np.int32),
        hop_length=np.array([HOP_LENGTH], dtype=np.int32),
        car_id=np.array([cfg["car_id"]], dtype=np.int32),
        rpm=rpm.astype(np.float32),
        rpm_visual=rpm_visual.astype(np.float32),
        drpm_dt=drpm_dt.astype(np.float32),
        load=load.astype(np.float32),
        rms_db=rms_cal_db.astype(np.float32),
        harm_ratio=harm_ratio.astype(np.float32),
        tach_conf=conf.astype(np.float32),
        usable=usable.astype(bool),
        is_pop_or_shift=is_pop_or_shift.astype(bool),
        clipped=clipped.astype(bool),
        wind_heavy=wind_heavy.astype(bool),
    )

    usable_rpms = rpm[usable] if np.any(usable) else rpm
    usable_loads = load[usable] if np.any(usable) else load
    return {
        "clip_key": cfg["clip_key"],
        "file": f"clips/{cfg['clip_key']}.npz",
        "car_id": cfg["car_id"],
        "car_name": cfg["car_name"],
        "split": cfg["split"],
        "duration_sec": float(n_samples / sr),
        "usable_sec": float(np.sum(usable) * 0.01),
        "usable_pct": float(100.0 * np.mean(usable)),
        "clipped_pct": float(100.0 * np.mean(clipped)),
        "wind_heavy_pct": float(100.0 * np.mean(wind_heavy)),
        "pop_shift_pct": float(100.0 * np.mean(is_pop_or_shift & usable)),
        "rpm_p05": float(np.percentile(usable_rpms, 5)) if usable_rpms.size else 0.0,
        "rpm_p95": float(np.percentile(usable_rpms, 95)) if usable_rpms.size else 0.0,
        "rpm_max": float(np.max(usable_rpms)) if usable_rpms.size else 0.0,
        "finelock_med_pct": round(med_finelock_pct, 2),
        "file_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "_rpms": usable_rpms,
        "_loads": usable_loads,
    }


def build_kaggle_bundle(data_dir: Path, out_dir: Path) -> None:
    out_clips_dir = out_dir / "clips"
    out_clips_dir.mkdir(parents=True, exist_ok=True)

    clip_entries: list[dict[str, Any]] = []
    all_rpms: list[np.ndarray] = []
    all_loads: list[np.ndarray] = []

    print(f"Packaging {len(VERIFIED_CLIPS)} verified tach clips into {out_dir}...")
    for cfg in VERIFIED_CLIPS:
        cdir = data_dir / "clips" / cfg["clip_key"]
        if not (cdir / "tach_gt.npz").exists():
            print(f"  SKIP {cfg['clip_key']} (missing tach_gt.npz)")
            continue
        info = _process_verified_clip(cdir, cfg, out_clips_dir)
        all_rpms.append(info.pop("_rpms"))
        all_loads.append(info.pop("_loads"))
        clip_entries.append(info)
        print(
            f"  [{info['split']:5s}] {info['clip_key']:18s} ({info['car_name']:17s}) | "
            f"Usable: {info['usable_sec']:5.1f}s ({info['usable_pct']:4.1f}%) | "
            f"RPM: {int(info['rpm_p05']):4d}-{int(info['rpm_p95']):4d} (max {int(info['rpm_max'])}) | "
            f"Clip:{info['clipped_pct']:4.1f}% Wind:{info['wind_heavy_pct']:4.1f}% | {info['file_mb']:.1f} MB"
        )

    tot_usable = sum(e["usable_sec"] for e in clip_entries)
    train_usable = sum(e["usable_sec"] for e in clip_entries if e["split"] == "train")
    val_usable = sum(e["usable_sec"] for e in clip_entries if e["split"] == "val")
    tot_mb = sum(e["file_mb"] for e in clip_entries)

    car_map = {cfg["car_id"]: cfg["car_name"] for cfg in VERIFIED_CLIPS}
    manifest = {
        "schema_version": 1,
        "sample_rate": SAMPLE_RATE,
        "control_rate_hz": SAMPLE_RATE // HOP_LENGTH,
        "hop_length": HOP_LENGTH,
        "car_id_map": car_map,
        "total_usable_sec": round(tot_usable, 2),
        "train_usable_sec": round(train_usable, 2),
        "val_usable_sec": round(val_usable, 2),
        "total_size_mb": round(tot_mb, 2),
        "clips": clip_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Render dataset coverage overview figure
    rpms_cat = np.concatenate(all_rpms)
    loads_cat = np.concatenate(all_loads)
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
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), dpi=130)

    # 1. RPM histogram
    axes[0].hist(rpms_cat, bins=np.arange(500, 9001, 250), color="#38bdf8", edgecolor="#0f1117", alpha=0.9)
    axes[0].set_title(f"RPM Coverage ({tot_usable/60:.1f} min usable)")
    axes[0].set_xlabel("Ground-Truth Visual RPM")
    axes[0].set_ylabel("Frames (100 Hz)")
    axes[0].grid(True, alpha=0.25)

    # 2. 2D RPM vs Load heatmap
    h2d = axes[1].hist2d(
        rpms_cat,
        loads_cat,
        bins=[np.linspace(600, 8800, 42), np.linspace(0.0, 1.0, 25)],
        cmap="inferno",
        norm=matplotlib.colors.LogNorm(),
    )
    axes[1].set_title("RPM vs. Throttle Load Coverage (log density)")
    axes[1].set_xlabel("RPM")
    axes[1].set_ylabel("Load Proxy (0–1)")
    fig.colorbar(h2d[3], ax=axes[1], label="Frames")

    # 3. Usable minutes per car / exhaust variant
    by_car: dict[str, float] = {}
    for e in clip_entries:
        by_car[e["car_name"]] = by_car.get(e["car_name"], 0.0) + e["usable_sec"] / 60.0
    names = list(by_car.keys())
    mins = [by_car[n] for n in names]
    axes[2].barh(names, mins, color=["#e879f9", "#38bdf8", "#34d399", "#fbbf24", "#f87171"][: len(names)])
    axes[2].set_title("Usable Minutes by Aventador Variant")
    axes[2].set_xlabel("Usable Minutes")
    axes[2].grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(str(out_dir / "dataset_overview.png"), facecolor=fig.get_facecolor(), dpi=130)
    plt.close(fig)

    print(
        f"\nBundle ready: {out_dir.resolve()}\n"
        f"  Total usable: {tot_usable/60:.2f} min ({train_usable/60:.2f} min train / {val_usable/60:.2f} min val)\n"
        f"  Bundle size:  {tot_mb:.1f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Package verified tach clips for Kaggle DDSP training.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tach_seed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/kaggle_bundle"))
    args = parser.parse_args()
    build_kaggle_bundle(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
