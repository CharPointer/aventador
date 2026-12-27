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

    # STFT aligned with 100 Hz control frames (restrict to <= 8 kHz for speed)
    freqs, stft_t, zxx = stft(
        clean_audio,
        fs=sr,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    zxx = zxx[:, :n_frames]
    f_keep = freqs <= 8000.0
    freqs = freqs[f_keep]
    mag = np.abs(zxx[f_keep, :]).astype(np.float32)
    power = mag ** 2
    df = float(freqs[1] - freqs[0])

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
