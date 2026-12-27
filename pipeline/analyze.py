"""Stage 2: Non-destructive V12 RPM tracking, load proxy, pop detection, and quality masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import savgol_filter, stft
import soundfile as sf


HOP_LENGTH = 480  # 10 ms at 48 kHz -> 100 Hz control rate
WIN_LENGTH = 2048  # 42.7 ms window
N_FFT = 8192  # 5.86 Hz bin spacing at 48 kHz


def _detect_clipping_frames(
    raw_audio: np.ndarray,
    hop_length: int,
    n_frames: int,
) -> np.ndarray:
    """Detect digital clipping & flat-top saturation on raw (pre-HPF) audio."""
    n_samples = raw_audio.size
    abs_x = np.abs(raw_audio)
    dx = np.abs(np.diff(raw_audio, prepend=raw_audio[0] if n_samples else 0.0))

    near_full = abs_x >= 0.992
    flat_high = (abs_x >= 0.85) & (dx <= 2e-4)

    # Require consecutive runs (>=3 samples for full-scale, >=4 for flat-top)
    clip_sample = np.zeros(n_samples, dtype=bool)
    if n_samples >= 3:
        run3 = near_full[:-2] & near_full[1:-1] & near_full[2:]
        clip_sample[1:-1] |= run3
    if n_samples >= 4:
        run4 = flat_high[:-3] & flat_high[1:-2] & flat_high[2:-1] & flat_high[3:]
        clip_sample[1:-2] |= run4

    clipped = np.zeros(n_frames, dtype=bool)
    for t in range(n_frames):
        s0 = t * hop_length
        s1 = min(n_samples, s0 + hop_length)
        if s1 > s0 and np.any(clip_sample[s0:s1]):
            clipped[t] = True
    return clipped


def _sample_prominence(
    prom_dil: np.ndarray,
    freqs: np.ndarray,
    target_freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized lookup of prominence at target_freqs (shape K x M) -> (K, M, T), valid_mask (K, M)."""
    df = freqs[1] - freqs[0]
    max_f = min(7500.0, freqs[-1] * 0.92)
    valid = (target_freqs >= freqs[1]) & (target_freqs <= max_f)
    idx_float = np.clip(target_freqs / df, 0.0, len(freqs) - 1.001)
    idx0 = np.floor(idx_float).astype(np.int32)
    frac = (idx_float - idx0).astype(np.float32)

    # Gather: prom_dil has shape (F, T)
    v0 = prom_dil[idx0]  # (K, M, T)
    v1 = prom_dil[idx0 + 1]
    vals = v0 * (1.0 - frac[..., None]) + v1 * frac[..., None]
    vals *= valid[..., None]
    return vals, valid


def _viterbi_rpm_track(
    score: np.ndarray,
    log_rpm_grid: np.ndarray,
    low_energy_mask: np.ndarray | None = None,
    max_cont_bins: int = 3,
    smooth_weight: float = 1.6,
    upshift_penalty: float = 75.0,
    min_upshift_ratio: float = 1.10,
    max_upshift_ratio: float = 1.55,
    forbidden_penalty: float = 4000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric gearbox-physics Viterbi DP.

    - Smooth continuous motion allowed up & down up to `max_cont_bins` per 10 ms frame
      (covers 1st-gear WOT pulls and aggressive downshift rev-match blips).
    - Sharp downward drops allowed within real Aventador ISR gear ratios (1.08x..1.62x).
    - Instantaneous upward teleports are forbidden during active audio (eliminates octave boxes).
    - Transition penalties relax during silent/low-energy frames so camera cuts can re-lock.
    """
    k_bins, n_frames = score.shape
    dp = np.zeros((k_bins, n_frames), dtype=np.float32)
    backptr = np.zeros((k_bins, n_frames), dtype=np.int32)

    idx = np.arange(k_bins, dtype=np.int32)
    # Signed step: diff_bins[i, j] = j - i (>0 means RPM going UP, <0 means RPM going DOWN)
    diff_bins = (idx[None, :] - idx[:, None]).astype(np.int32)
    abs_bins = np.abs(diff_bins).astype(np.float32)
    # Downward ratio: RPM_prev / RPM_curr (>1 when RPM drops on an upshift)
    down_ratio = np.exp(log_rpm_grid[:, None] - log_rpm_grid[None, :]).astype(np.float32)

    trans_pen = np.full((k_bins, k_bins), forbidden_penalty, dtype=np.float32)

    # 1. Continuous revving & downshift blips (up or down within physical slew rate)
    cont_mask = abs_bins <= max_cont_bins
    trans_pen[cont_mask] = smooth_weight * (abs_bins[cont_mask] ** 2)

    # 2. Real one-way downward upshift drops (RPM drops by 1.08x..1.62x)
    upshift_mask = (diff_bins < -max_cont_bins) & (down_ratio >= min_upshift_ratio) & (down_ratio <= max_upshift_ratio)
    trans_pen[upshift_mask] = upshift_penalty

    # Relaxed matrix used only when crossing genuine silence / dead-air gaps
    cut_pen = np.minimum(trans_pen, 18.0).astype(np.float32)

    score_f32 = score.astype(np.float32)
    dp[:, 0] = score_f32[:, 0]

    for t in range(1, n_frames):
        pen = cut_pen if (low_energy_mask is not None and (low_energy_mask[t - 1] or low_energy_mask[t])) else trans_pen
        cand = dp[:, t - 1][:, None] - pen  # (K_prev, K_curr)
        best_idx = np.argmax(cand, axis=0)
        dp[:, t] = score_f32[:, t] + cand[best_idx, idx]
        backptr[:, t] = best_idx

    path = np.zeros(n_frames, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_frames - 2, -1, -1):
        path[t] = backptr[path[t + 1], t + 1]

    # Parabolic sub-bin refinement along the chosen path
    refined = path.astype(np.float64)
    for t in range(n_frames):
        k = path[t]
        if 0 < k < k_bins - 1:
            y_m, y_0, y_p = score[k - 1, t], score[k, t], score[k + 1, t]
            denom = y_m - 2.0 * y_0 + y_p
            if denom < -1e-6:
                delta = 0.5 * (y_m - y_p) / denom
                refined[t] = k + float(np.clip(delta, -0.5, 0.5))

    return path, refined


def _global_octave_check(
    rpm_raw: np.ndarray,
    comb_score: np.ndarray,
    log_rpm_grid: np.ndarray,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Check whether globally scaling the entire smooth curve by 0.5x, 1.0x, or 2.0x fits better."""
    if not np.any(active_mask):
        return rpm_raw, 1.0

    best_mult = 1.0
    best_total = -1e18
    k_bins = log_rpm_grid.size
    t_idx = np.where(active_mask)[0]

    for mult in (0.5, 1.0, 2.0):
        cand_rpm = rpm_raw * mult
        cand_active = cand_rpm[active_mask]
        p02, p98 = np.percentile(cand_active, [2, 98])
        # Enforce Aventador physical engine bounds (idle ~750, redline ~8700)
        if p02 < 600.0 or p98 > 8950.0:
            continue
        cand_log = np.log(np.clip(cand_rpm[t_idx], np.exp(log_rpm_grid[0]), np.exp(log_rpm_grid[-1])))
        k_idx = np.clip(
            np.round(
                (cand_log - log_rpm_grid[0]) / (log_rpm_grid[-1] - log_rpm_grid[0]) * (k_bins - 1)
            ).astype(np.int32),
            0,
            k_bins - 1,
        )
        mean_score = float(np.mean(comb_score[k_idx, t_idx]))
        # Slight preference for staying at 1.0 unless another octave is clearly better
        if mult == 1.0:
            mean_score += 0.25
        if mean_score > best_total:
            best_total = mean_score
            best_mult = mult

    return rpm_raw * best_mult, best_mult


def _smooth_piecewise(values: np.ndarray, log_jump_thresh: float = 0.075) -> np.ndarray:
    """Apply Savitzky-Golay smoothing (~0.25s) between real gear-shift boundaries."""
    out = values.copy()
    n = values.size
    if n < 9:
        return out
    log_v = np.log(np.maximum(values, 1.0))
    jumps = np.where(np.abs(np.diff(log_v)) > log_jump_thresh)[0] + 1
    boundaries = np.concatenate(([0], jumps, [n]))
    for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
        seg_len = b1 - b0
        if seg_len >= 9:
            win = min(25, seg_len if seg_len % 2 == 1 else seg_len - 1)
            out[b0:b1] = savgol_filter(values[b0:b1], window_length=win, polyorder=2)
    return out


DEFAULT_RPM_CNN_CKPT = Path("models/rpm_cnn/rpm_cnn_best.pt")


def analyze_clip(
    clip_dir: Path,
    force: bool = False,
    rpm_cnn_ckpt: Path | None = DEFAULT_RPM_CNN_CKPT,
) -> Path:
    """Analyze clean.wav + raw.wav and write analysis.npz and analysis_summary.json."""
    analysis_npz = clip_dir / "analysis.npz"
    summary_json = clip_dir / "analysis_summary.json"
    meta_path = clip_dir / "meta.json"

    if not force and analysis_npz.exists() and summary_json.exists():
        return summary_json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_audio, sr_raw = sf.read(str(clip_dir / "raw.wav"), dtype="float32", always_2d=False)
    clean_audio, sr = sf.read(str(clip_dir / "clean.wav"), dtype="float32", always_2d=False)
    if raw_audio.ndim > 1:
        raw_audio = np.mean(raw_audio, axis=1, dtype=np.float32)
    if clean_audio.ndim > 1:
        clean_audio = np.mean(clean_audio, axis=1, dtype=np.float32)

    rpm_min = float(meta.get("rpm_min", 650.0))
    rpm_max = float(meta.get("rpm_max", 9000.0))

    # 1. STFT on standardized clean audio
    freqs, times, zxx = stft(
        clean_audio,
        fs=sr,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx).astype(np.float32)
    power = mag ** 2
    n_frames = mag.shape[1]
    dt = float(times[1] - times[0]) if n_frames > 1 else (HOP_LENGTH / sr)

    # Frame-aligned RMS on clean audio
    rms = np.zeros(n_frames, dtype=np.float32)
    half_w = WIN_LENGTH // 2
    padded = np.pad(clean_audio, (half_w, half_w), mode="constant")
    for t in range(n_frames):
        c = t * HOP_LENGTH + half_w
        seg = padded[c - half_w : c + half_w]
        rms[t] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))

    # 2. Energy-weighted spectral peak prominence
    # Combines local ridge sharpness (kills broadband wind/fan tilt) with
    # frame-relative loudness (prevents quiet subharmonics from beating the true 6th order).
    s_db = 20.0 * np.log10(mag + 1e-7)
    bg_db = median_filter(s_db, size=(35, 1))
    prom_raw = np.clip(s_db - bg_db, 0.0, 32.0).astype(np.float32)

    eng_ref_band = (freqs >= 60.0) & (freqs <= 5000.0)
    frame_ref_db = np.percentile(s_db[eng_ref_band, :], 98.5, axis=0, keepdims=True)
    # Peaks within ~32 dB of the loudest engine harmonic get strong weight; faint floor ridges fade out
    amp_weight = np.clip((s_db - (frame_ref_db - 32.0)) / 32.0, 0.0, 1.0).astype(np.float32)
    prom = (prom_raw * (0.20 + 0.80 * (amp_weight ** 1.3))).astype(np.float32)
    prom_dil = maximum_filter1d(prom, size=3, axis=0)

    # 3. Octave-disambiguated V12 harmonic comb score (6th order: f6 = RPM / 10)
    k_bins = 260
    log_rpm_grid = np.linspace(np.log(rpm_min), np.log(rpm_max), k_bins, dtype=np.float64)
    rpm_grid = np.exp(log_rpm_grid)
    f6_grid = rpm_grid / 10.0  # Aventador 60-deg V12 6th-order firing fundamental

    prim_mults = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    prim_weights = np.array([1.50, 1.25, 1.00, 0.85, 0.72, 0.60, 0.48, 0.38], dtype=np.float32)
    prim_vals, prim_valid = _sample_prominence(prom_dil, freqs, f6_grid[:, None] * prim_mults[None, :])
    w_eff = prim_weights[None, :] * prim_valid.astype(np.float32)
    w_sum = np.maximum(np.sum(w_eff, axis=1, keepdims=True), 1e-6)
    e_prim = np.sum(prim_vals * w_eff[..., None], axis=1) / w_sum  # (K, T)

    e_fund = prim_vals[:, 0, :]  # Fundamental (6th order) strength directly
    e_2nd = prim_vals[:, 1, :]   # 12th order strength

    odd_idx = [0, 2, 4, 6]
    even_idx = [1, 3, 5, 7]
    w_odd = w_eff[:, odd_idx]
    w_even = w_eff[:, even_idx]
    e_odd = np.sum(prim_vals[:, odd_idx, :] * w_odd[..., None], axis=1) / np.maximum(
        np.sum(w_odd, axis=1, keepdims=True), 1e-6
    )
    e_even = np.sum(prim_vals[:, even_idx, :] * w_even[..., None], axis=1) / np.maximum(
        np.sum(w_even, axis=1, keepdims=True), 1e-6
    )

    half_mults = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    half_weights = np.array([1.15, 0.90, 0.70, 0.55], dtype=np.float32)
    half_vals, half_valid = _sample_prominence(prom_dil, freqs, f6_grid[:, None] * half_mults[None, :])
    hw_eff = half_weights[None, :] * half_valid.astype(np.float32)
    e_half = np.sum(half_vals * hw_eff[..., None], axis=1) / np.maximum(
        np.sum(hw_eff, axis=1, keepdims=True), 1e-6
    )
    e_subhalf = half_vals[:, 0, :]  # 0.5 * f6 (3rd order bank harmonic)

    third_mults = np.array([1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0, 5.0 / 3.0], dtype=np.float64)
    third_vals, third_valid = _sample_prominence(
        prom_dil, freqs, f6_grid[:, None] * third_mults[None, :]
    )
    e_third = np.sum(third_vals, axis=1) / np.maximum(
        np.sum(third_valid, axis=1, keepdims=True), 1.0
    )

    # Half-RPM error (locking on 3rd order instead of 6th): even harmonics beat odd harmonics
    pen_half_rpm = 1.05 * np.maximum(0.0, e_even - e_odd) + 0.45 * np.maximum(0.0, e_2nd - e_fund)

    # Double-RPM error (locking on 12th order): half-harmonics equal or beat primary harmonics.
    # Crucially, do NOT penalize genuine V12 3rd-order subharmonics when weaker than 6th order!
    pen_double_rpm = (
        1.10 * np.maximum(0.0, e_half - 0.78 * e_prim)
        + 0.70 * np.maximum(0.0, e_subhalf - 0.85 * e_fund)
    )
    pen_third = 0.25 * np.maximum(0.0, e_third - 0.55 * e_prim)

    comb_score = (
        e_prim
        + 0.30 * e_fund
        + 0.30 * np.minimum(e_odd, e_even)
        - pen_half_rpm
        - pen_double_rpm
        - pen_third
    ).astype(np.float64)

    # 4. RPM Tracking: prefer trained AventadorRPMNet CNN when checkpoint exists, else DSP fallback
    active_rms_ref = float(np.percentile(rms_db, 75)) if n_frames else -30.0
    silent_gap_mask = rms_db < max(-50.0, active_rms_ref - 28.0)

    rpm_tracker_used = "dsp_comb"
    cnn_conf: np.ndarray | None = None
    if rpm_cnn_ckpt is not None and Path(rpm_cnn_ckpt).exists():
        from pipeline.rpm_cnn import load_rpm_cnn, predict_rpm_for_audio

        model = load_rpm_cnn(Path(rpm_cnn_ckpt), device="cpu")
        cnn_t, cnn_rpm, cnn_c = predict_rpm_for_audio(model, clean_audio, sr=sr, device="cpu")
        rpm_raw = np.interp(times, cnn_t, cnn_rpm).astype(np.float64)
        cnn_conf = np.interp(times, cnn_t, cnn_c).astype(np.float32)
        path_idx = np.clip(
            np.round(
                (np.log(np.clip(rpm_raw, rpm_min, rpm_max)) - log_rpm_grid[0])
                / (log_rpm_grid[-1] - log_rpm_grid[0])
                * (k_bins - 1)
            ).astype(np.int32),
            0,
            k_bins - 1,
        )
        # Light 7-frame (70 ms) smoothing only on non-shift runs preserves razor-sharp shifts & blips
        rpm = _smooth_piecewise(rpm_raw, log_jump_thresh=0.06).astype(np.float32)
        rpm_tracker_used = f"cnn:{Path(rpm_cnn_ckpt).name}"
    else:
        path_idx, refined_idx = _viterbi_rpm_track(
            comb_score, log_rpm_grid, low_energy_mask=silent_gap_mask
        )
        log_rpm_track = np.interp(refined_idx, np.arange(k_bins), log_rpm_grid)
        rpm_raw = np.exp(log_rpm_track)
        rpm_raw, _octave_mult = _global_octave_check(
            rpm_raw, comb_score, log_rpm_grid, active_mask=(~silent_gap_mask)
        )
        if _octave_mult != 1.0:
            path_idx = np.clip(
                np.round(
                    (np.log(np.clip(rpm_raw, rpm_min, rpm_max)) - log_rpm_grid[0])
                    / (log_rpm_grid[-1] - log_rpm_grid[0])
                    * (k_bins - 1)
                ).astype(np.int32),
                0,
                k_bins - 1,
            )
        rpm = _smooth_piecewise(rpm_raw, log_jump_thresh=0.075).astype(np.float32)

    f6_hz = (rpm / 10.0).astype(np.float32)
    drpm_dt = np.gradient(rpm, dt).astype(np.float32)

    # 5. Tracking confidence & harmonic-masked residual spectrum
    df = float(freqs[1] - freqs[0])
    eng_band = (freqs >= 60.0) & (freqs <= 5500.0)
    eng_power_total = np.sum(power[eng_band, :], axis=0) + 1e-12

    harm_mask = np.zeros_like(power, dtype=bool)
    all_orders = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    for mult in all_orders:
        center = f6_hz * mult  # (T,)
        bw = np.maximum(14.0, center * 0.04)  # +/-4% or 14 Hz
        lo_idx = np.clip(np.floor((center - bw) / df).astype(np.int32), 0, len(freqs) - 1)
        hi_idx = np.clip(np.ceil((center + bw) / df).astype(np.int32), 0, len(freqs) - 1)
        for t in range(n_frames):
            harm_mask[lo_idx[t] : hi_idx[t] + 1, t] = True

    in_comb_power = np.sum(power * (harm_mask & eng_band[:, None]), axis=0)
    in_comb_ratio = (in_comb_power / eng_power_total).astype(np.float32)

    tracked_prom = e_prim[path_idx, np.arange(n_frames)]
    tracked_score = comb_score[path_idx, np.arange(n_frames)]
    prom_conf = 1.0 / (1.0 + np.exp(-(tracked_prom - 4.5) / 2.2))
    comb_conf = np.clip(in_comb_ratio / 0.50, 0.0, 1.0)
    score_gate = np.clip((tracked_score - 1.0) / 5.0, 0.0, 1.0)
    if cnn_conf is not None:
        confidence = np.clip(
            0.55 * cnn_conf + 0.30 * comb_conf + 0.15 * prom_conf, 0.0, 1.0
        ).astype(np.float32)
    else:
        confidence = np.clip(
            (0.50 * prom_conf + 0.35 * comb_conf + 0.15 * score_gate), 0.0, 1.0
        ).astype(np.float32)

    # 6. Quality & anomaly masks
    clipped = _detect_clipping_frames(raw_audio, HOP_LENGTH, n_frames)

    low_signal = silent_gap_mask & (confidence < 0.35)

    # Wind detection: strong broadband non-harmonic sub-180 Hz rumble
    low_band = (freqs >= 28.0) & (freqs <= 180.0)
    mid_band = (freqs >= 180.0) & (freqs <= 3500.0)
    low_nonharm_pow = np.sum(power * (low_band[:, None] & (~harm_mask)), axis=0)
    mid_harm_pow = np.sum(power * (mid_band[:, None] & harm_mask), axis=0) + 1e-12
    low_pow_slice = power[low_band, :] + 1e-12
    low_flatness = np.exp(np.mean(np.log(low_pow_slice), axis=0)) / np.mean(low_pow_slice, axis=0)
    wind_ratio = low_nonharm_pow / (low_nonharm_pow + mid_harm_pow)
    wind = (
        (wind_ratio > 0.65)
        & (low_flatness > 0.25)
        & (confidence < 0.50)
        & (~low_signal)
    )

    # Overrun pop / ISR shift-bang detection (EVENTS TO KEEP!)
    flux_band = (freqs >= 250.0) & (freqs <= 8000.0)
    log_flux_spec = np.log1p(mag[flux_band, :] * 20.0)
    pos_flux = np.sum(np.maximum(0.0, np.diff(log_flux_spec, axis=1, prepend=log_flux_spec[:, :1])), axis=0)
    flux_med = median_filter(pos_flux, size=31)
    flux_mad = median_filter(np.abs(pos_flux - flux_med), size=31) + 1e-6
    flux_z = (pos_flux - flux_med) / (1.4826 * flux_mad)

    rms_med = median_filter(rms, size=25) + 1e-7
    rms_spike_db = 20.0 * np.log10(np.maximum(rms, 1e-7) / rms_med)

    # Engine context: confident V12 activity within +/-0.5 s
    engine_nearby = maximum_filter1d((confidence >= 0.38).astype(np.float32), size=101) > 0.5
    decel_or_shift = (drpm_dt < -120.0) | (np.abs(drpm_dt) > 1200.0)
    rpm_shift_jump = np.abs(np.diff(rpm_raw, prepend=rpm_raw[0])) > 350.0

    pop_raw = (
        engine_nearby
        & (~low_signal)
        & (
            ((flux_z > 4.2) & (rms_spike_db > 3.5) & decel_or_shift)
            | ((flux_z > 5.5) & (rms_spike_db > 5.5))
            | (rpm_shift_jump & (rms_spike_db > 2.5))
        )
    )
    # Dilate pop window slightly (+/-30 ms) so full transient attack+body is protected
    pop_or_shift = maximum_filter1d(pop_raw.astype(np.float32), size=7) > 0.5

    # Group pop frames into discrete event timestamps
    pop_events_sec: list[float] = []
    if np.any(pop_raw):
        idx_pop = np.where(pop_raw)[0]
        group_start = idx_pop[0]
        group_best = idx_pop[0]
        for idx in idx_pop[1:]:
            if idx - group_start > 10:  # >100 ms apart -> new event
                pop_events_sec.append(float(times[group_best]))
                group_start = idx
                group_best = idx
            elif flux_z[idx] > flux_z[group_best]:
                group_best = idx
        pop_events_sec.append(float(times[group_best]))

    # Speech / cough / non-engine anomaly detection via harmonic-masked residual
    speech_band = (freqs >= 300.0) & (freqs <= 3400.0)
    # Only subtract harmonics where engine is actually present
    eff_harm_mask = harm_mask & (confidence[None, :] >= 0.30)
    res_power = power * (~eff_harm_mask)
    res_speech_pow = np.sum(res_power[speech_band, :], axis=0)
    tot_pow = np.sum(power[eng_band, :], axis=0) + 1e-12
    res_speech_ratio = res_speech_pow / tot_pow

    # Speech spectral flatness in residual (voiced speech has formants -> lower flatness than white/fan noise)
    res_sp_slice = res_power[speech_band, :] + 1e-12
    res_sp_flatness = np.exp(np.mean(np.log(res_sp_slice), axis=0)) / np.mean(res_sp_slice, axis=0)

    # Syllabic modulation (variance of speech-band residual RMS over 0.4 s window)
    res_sp_env = np.sqrt(res_speech_pow)
    env_mean = uniform_filter1d(res_sp_env, size=41) + 1e-9
    env_var = uniform_filter1d((res_sp_env - env_mean) ** 2, size=41)
    mod_index = np.sqrt(np.maximum(env_var, 0.0)) / env_mean

    speech_like = (
        (res_speech_ratio > 0.58)
        & (res_sp_flatness < 0.28)
        & (mod_index > 0.28)
        & (confidence < 0.38)
        & (~low_signal)
        & (~pop_or_shift)
    )
    # Require sustained speech (~120 ms) or sharp isolated non-engine cough/thump
    speech_sustained = uniform_filter1d(speech_like.astype(np.float32), size=15) > 0.55
    isolated_cough = (
        (confidence < 0.30)
        & (~engine_nearby | (confidence < 0.22))
        & (~low_signal)
        & (~pop_or_shift)
        & (flux_z > 5.0)
        & (rms_spike_db > 6.0)
    )
    speech_or_anomaly = (
        maximum_filter1d((speech_sustained | isolated_cough).astype(np.float32), size=11) > 0.5
    ) & (~pop_or_shift)

    # Usable frame mask
    usable = (
        (~clipped)
        & (~low_signal)
        & (~wind)
        & (~speech_or_anomaly)
        & ((confidence >= 0.32) | pop_or_shift)
    )

    # 7. Load proxy (0..1): combines relative loudness, high-freq harmonic brightness, and acceleration
    hi_band = (freqs >= 1000.0) & (freqs <= 6000.0)
    lo_eng_band = (freqs >= 70.0) & (freqs <= 1000.0)
    hi_pow = np.sum(power[hi_band, :], axis=0) + 1e-12
    lo_pow = np.sum(power[lo_eng_band, :], axis=0) + 1e-12
    brightness_db = 10.0 * np.log10(hi_pow / lo_pow)

    ref_mask = usable if np.sum(usable) >= 20 else np.ones(n_frames, dtype=bool)
    rms_p10, rms_p95 = np.percentile(rms_db[ref_mask], [10, 95])
    br_p10, br_p95 = np.percentile(brightness_db[ref_mask], [10, 95])

    rms_norm = np.clip((rms_db - rms_p10) / max(rms_p95 - rms_p10, 6.0), 0.0, 1.0)
    br_norm = np.clip((brightness_db - br_p10) / max(br_p95 - br_p10, 4.0), 0.0, 1.0)
    accel_norm = np.clip(0.5 + drpm_dt / 2400.0, 0.0, 1.0)
    load_proxy = uniform_filter1d(
        (0.45 * rms_norm + 0.35 * br_norm + 0.20 * accel_norm).astype(np.float32), size=9
    )
    load_proxy = np.clip(load_proxy, 0.0, 1.0).astype(np.float32)

    # Save frame-level arrays
    np.savez_compressed(
        str(analysis_npz),
        times=times.astype(np.float32),
        rpm=rpm,
        rpm_raw=rpm_raw.astype(np.float32),
        f6_hz=f6_hz,
        drpm_dt=drpm_dt,
        confidence=confidence,
        in_comb_ratio=in_comb_ratio,
        rms_db=rms_db.astype(np.float32),
        load_proxy=load_proxy,
        clipped=clipped,
        low_signal=low_signal,
        wind=wind,
        speech_or_anomaly=speech_or_anomaly,
        pop_or_shift=pop_or_shift,
        usable=usable,
    )

    # Build summary stats
    usable_rpms = rpm[usable] if np.any(usable) else rpm
    usable_conf = confidence[usable] if np.any(usable) else confidence

    summary: dict[str, Any] = {
        "clip_key": meta["clip_key"],
        "rpm_tracker": rpm_tracker_used,
        "source_id": meta["source_id"],
        "segment_id": meta["segment_id"],
        "url": meta["url"],
        "video_title": meta.get("video_title", ""),
        "mic": meta.get("mic", "unknown"),
        "spec": meta.get("spec", "unknown"),
        "tach": bool(meta.get("tach", False)),
        "start_str": meta.get("start_str", ""),
        "end_str": meta.get("end_str", ""),
        "duration_sec": float(clean_audio.size / sr),
        "n_frames": int(n_frames),
        "frame_rate_hz": float(1.0 / dt),
        "usable_sec": float(np.sum(usable) * dt),
        "usable_pct": float(100.0 * np.mean(usable)),
        "clipped_pct": float(100.0 * np.mean(clipped)),
        "low_signal_pct": float(100.0 * np.mean(low_signal)),
        "wind_pct": float(100.0 * np.mean(wind)),
        "speech_anomaly_pct": float(100.0 * np.mean(speech_or_anomaly)),
        "pop_shift_frames_pct": float(100.0 * np.mean(pop_or_shift)),
        "pop_event_count": len(pop_events_sec),
        "pop_events_sec": [round(x, 3) for x in pop_events_sec],
        "rpm_min": float(np.min(usable_rpms)) if usable_rpms.size else 0.0,
        "rpm_p05": float(np.percentile(usable_rpms, 5)) if usable_rpms.size else 0.0,
        "rpm_median": float(np.median(usable_rpms)) if usable_rpms.size else 0.0,
        "rpm_p95": float(np.percentile(usable_rpms, 95)) if usable_rpms.size else 0.0,
        "rpm_max": float(np.max(usable_rpms)) if usable_rpms.size else 0.0,
        "avg_confidence": float(np.mean(confidence)),
        "avg_usable_confidence": float(np.mean(usable_conf)) if usable_conf.size else 0.0,
        "avg_in_comb_ratio": float(np.mean(in_comb_ratio[usable])) if np.any(usable) else float(np.mean(in_comb_ratio)),
        "raw_peak": float(meta.get("audio_stats", {}).get("raw_peak", 0.0)),
        "raw_rms_dbfs": float(meta.get("audio_stats", {}).get("raw_rms_dbfs", -60.0)),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_json
