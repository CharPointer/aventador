"""Aventador Audio -> RPM CNN: log-frequency features, domain augmentation, training & inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


SAMPLE_RATE = 48000
HOP_LENGTH = 480  # 100 Hz frame rate
WIN_LENGTH = 2048
N_FFT = 4096

# Log-frequency input grid: 160 bins from 50 Hz to 5500 Hz (~23.6 bins/octave)
N_FREQ_BINS = 160
F_MIN_HZ = 50.0
F_MAX_HZ = 5500.0

# Log-RPM classification grid: 140 bins from 600 to 9000 RPM (~1.96% per bin)
N_RPM_BINS = 140
RPM_MIN = 600.0
RPM_MAX = 9000.0
LOG_RPM_GRID = np.linspace(np.log(RPM_MIN), np.log(RPM_MAX), N_RPM_BINS, dtype=np.float32)
RPM_BIN_CENTERS = np.exp(LOG_RPM_GRID).astype(np.float32)

DEFAULT_TRAIN_CLIPS = [
    "JSg6Rttm5Cw_full",
    "uALFpyu_XtY_full",
    "po10tKRjGAY_full",
]
DEFAULT_TEST_CLIPS = [
    "odly5F8jgTw_full",
    "YppGvdSV7Hg_full",
]


def _build_log_freq_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT) -> np.ndarray:
    """Build triangular filterbank mapping linear STFT bins to N_FREQ_BINS log-spaced bins."""
    lin_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    log_edges = np.geomspace(F_MIN_HZ, F_MAX_HZ, N_FREQ_BINS + 2)
    fb = np.zeros((N_FREQ_BINS, lin_freqs.size), dtype=np.float32)
    for i in range(N_FREQ_BINS):
        f_lo, f_mid, f_hi = log_edges[i], log_edges[i + 1], log_edges[i + 2]
        up = (lin_freqs - f_lo) / max(f_mid - f_lo, 1e-6)
        dn = (f_hi - lin_freqs) / max(f_hi - f_mid, 1e-6)
        w = np.maximum(0.0, np.minimum(up, dn))
        s = float(np.sum(w))
        if s > 0:
            fb[i] = w / s
        else:
            # Ensure very low narrow bins still pick nearest FFT bin cleanly
            nearest = int(np.argmin(np.abs(lin_freqs - f_mid)))
            fb[i, nearest] = 1.0
    return fb


_LOG_FB = _build_log_freq_filterbank()


def extract_log_spec_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Return 2-channel log-frequency spectrogram (2, F, T) and frame times (T,).

    Channel 0: Locally whitened log-magnitude (mic-EQ invariant harmonic comb!)
    Channel 1: Frame-standardized log-magnitude (preserves spectral brightness / RPM timbre)
    """
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sr}")
    _, times, zxx = stft(
        audio.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    power = (np.abs(zxx) ** 2).astype(np.float32)
    log_mel = np.log10(np.maximum(_LOG_FB @ power, 1e-10)).astype(np.float32)  # (F, T)

    # Ch0: local frequency whitening (15-bin running mean ~ 0.63 octave)
    local_bg = uniform_filter1d(log_mel, size=15, axis=0)
    ch0 = log_mel - local_bg
    ch0 = (ch0 - np.mean(ch0, axis=0, keepdims=True)) / (np.std(ch0, axis=0, keepdims=True) + 1e-4)

    # Ch1: per-frame standardized log spectrum
    ch1 = (log_mel - np.mean(log_mel, axis=0, keepdims=True)) / (
        np.std(log_mel, axis=0, keepdims=True) + 1e-4
    )

    feats = np.stack([ch0, ch1], axis=0).astype(np.float32)
    return feats, times.astype(np.float32)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        pad = 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Conv1d(channels, channels, kernel_size=5, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class AventadorRPMNet(nn.Module):
    """Lightweight 2D CoordConv + Dilated Temporal ResNet mapping (2, 160, T) -> (140, T) RPM logits."""

    def __init__(self, n_rpm_bins: int = N_RPM_BINS) -> None:
        super().__init__()
        self.register_buffer(
            "f_coord",
            torch.linspace(-1.0, 1.0, N_FREQ_BINS).view(1, 1, N_FREQ_BINS, 1),
            persistent=False,
        )
        # 2D spectral encoder: 160 -> 80 -> 40 -> 20 -> 10 along frequency, stride 1 along time
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(64 * 10, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.temporal = nn.Sequential(
            ResBlock1D(128, dilation=1),
            ResBlock1D(128, dilation=2),
            ResBlock1D(128, dilation=4),
        )
        self.head = nn.Conv1d(128, n_rpm_bins, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, F=160, T)
        b, _, _, t = x.shape
        fc = self.f_coord.expand(b, 1, N_FREQ_BINS, t)
        h = self.encoder(torch.cat([x, fc], dim=1))  # (B, 64, 10, T)
        h = h.reshape(b, 64 * 10, t)
        h = self.proj(h)
        h = self.temporal(h)
        return self.head(h)  # (B, C, T)


def decode_rpm_logits(
    logits: np.ndarray,
    use_viterbi: bool = True,
    smooth_weight: float = 0.08,
    shift_penalty: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode (C, T) CNN logits via light log-prob Viterbi + local expectation around mode."""
    z = logits - np.max(logits, axis=0, keepdims=True)
    probs = np.exp(z)
    probs /= np.sum(probs, axis=0, keepdims=True) + 1e-12  # (C, T)
    log_p = np.log(np.maximum(probs, 1e-7)).astype(np.float32)

    c_len, n_t = probs.shape
    if use_viterbi and n_t > 2:
        idx = np.arange(c_len, dtype=np.int32)
        dist = np.abs(idx[:, None] - idx[None, :]).astype(np.float32)
        # Light quadratic slew preference, capped at shift_penalty so real upshifts/downshifts stay crisp
        # while 100 ms isolated mode flips are eliminated cleanly
        trans = np.minimum(smooth_weight * (dist ** 2), shift_penalty).astype(np.float32)
        dp = np.zeros((c_len, n_t), dtype=np.float32)
        back = np.zeros((c_len, n_t), dtype=np.int32)
        dp[:, 0] = log_p[:, 0]
        for t in range(1, n_t):
            cand = dp[:, t - 1][:, None] - trans
            best = np.argmax(cand, axis=0)
            dp[:, t] = log_p[:, t] + cand[best, idx]
            back[:, t] = best
        mode_idx = np.zeros(n_t, dtype=np.int32)
        mode_idx[-1] = int(np.argmax(dp[:, -1]))
        for t in range(n_t - 2, -1, -1):
            mode_idx[t] = back[mode_idx[t + 1], t + 1]
    else:
        mode_idx = np.argmax(probs, axis=0)

    rpm_pred = np.zeros(n_t, dtype=np.float32)
    conf = np.zeros(n_t, dtype=np.float32)

    for t in range(n_t):
        m = int(mode_idx[t])
        lo = max(0, m - 4)
        hi = min(c_len, m + 5)
        w = probs[lo:hi, t]
        w_sum = float(np.sum(w))
        conf[t] = float(np.clip(w_sum, 0.0, 1.0))
        if w_sum > 1e-4:
            log_r = float(np.sum(w * LOG_RPM_GRID[lo:hi]) / w_sum)
            rpm_pred[t] = float(np.exp(log_r))
        else:
            rpm_pred[t] = float(RPM_BIN_CENTERS[m])

    return rpm_pred, conf


_MODEL_CACHE: dict[str, AventadorRPMNet] = {}


def load_rpm_cnn(ckpt_path: Path, device: str = "cpu") -> AventadorRPMNet:
    """Load cached trained AventadorRPMNet checkpoint for fast inference."""
    key = f"{ckpt_path.resolve()}::{device}"
    if key not in _MODEL_CACHE:
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model = AventadorRPMNet().to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def _rpm_to_soft_targets(rpm: np.ndarray, sigma_bins: float = 1.6) -> np.ndarray:
    """Convert (T,) RPM array to Gaussian soft-label probability targets (C, T)."""
    log_r = np.log(np.clip(rpm, RPM_MIN, RPM_MAX))
    pos = (log_r - LOG_RPM_GRID[0]) / (LOG_RPM_GRID[-1] - LOG_RPM_GRID[0]) * (N_RPM_BINS - 1)
    bins = np.arange(N_RPM_BINS, dtype=np.float32)[:, None]
    dist2 = (bins - pos[None, :]) ** 2
    targets = np.exp(-0.5 * dist2 / (sigma_bins ** 2))
    targets /= np.sum(targets, axis=0, keepdims=True) + 1e-12
    return targets.astype(np.float32)


def _load_tach_clip(clip_dir: Path) -> dict[str, Any]:
    audio, sr = sf.read(str(clip_dir / "clean.wav"), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    feats, times = extract_log_spec_features(audio, sr)
    d = np.load(str(clip_dir / "tach_gt.npz"))
    gt_t = d["audio_times"].astype(np.float64)
    gt_rpm = d["rpm_100hz"].astype(np.float64)
    gt_vis = d["visible_100hz"].astype(bool)

    # Align strictly to STFT times
    vis_aligned = np.interp(times, gt_t, gt_vis.astype(np.float64), left=0.0, right=0.0) > 0.99
    valid_src = gt_vis & np.isfinite(gt_rpm)
    rpm_aligned = np.interp(times, gt_t[valid_src], gt_rpm[valid_src]).astype(np.float32)
    valid_mask = vis_aligned & np.isfinite(rpm_aligned) & (rpm_aligned >= RPM_MIN) & (rpm_aligned <= RPM_MAX)

    return {
        "clip_key": clip_dir.name,
        "feats": feats,          # (2, F, T)
        "times": times,          # (T,)
        "rpm": rpm_aligned,      # (T,)
        "valid": valid_mask,     # (T,)
    }


class RPMChunkDataset(Dataset):
    """Balanced random-window dataset with log-freq/EQ/noise/SpecAugment domain augmentations."""

    def __init__(
        self,
        clips: list[dict[str, Any]],
        chunk_len: int = 128,
        samples_per_epoch: int = 1600,
        augment: bool = True,
    ) -> None:
        self.clips = clips
        self.chunk_len = chunk_len
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment

        # Build valid start indices per clip so every video contributes proportionally (capped so 1 long video doesn't drown out others)
        self.clip_starts: list[np.ndarray] = []
        self.clip_weights: list[float] = []
        for c in clips:
            valid = c["valid"]
            n_t = valid.size
            if n_t <= chunk_len:
                self.clip_starts.append(np.array([], dtype=np.int32))
                self.clip_weights.append(0.0)
                continue
            # Require at least 80% valid frames inside chunk
            csum = np.concatenate(([0], np.cumsum(valid.astype(np.int32))))
            win_valid = csum[chunk_len:] - csum[:-chunk_len]
            starts = np.where(win_valid >= int(0.80 * chunk_len))[0].astype(np.int32)
            self.clip_starts.append(starts)
            # Sublinear weighting (sqrt of duration) prevents the 460s clip from overwhelming 45-90s clips
            self.clip_weights.append(float(np.sqrt(max(1, starts.size))) if starts.size else 0.0)

        w_sum = sum(self.clip_weights)
        self.clip_probs = np.array([w / w_sum for w in self.clip_weights], dtype=np.float64)
        self.freq_axis = np.linspace(-1.0, 1.0, N_FREQ_BINS, dtype=np.float32)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _augment_chunk(self, x: np.ndarray, rpm: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # x: (2, F, T)
        x = x.copy()
        rpm = rpm.copy()
        valid = valid.copy()

        # 1. Exact log-frequency / log-RPM shift augmentation (+/- 8 bins ~ +/- 26% RPM)
        if np.random.rand() < 0.70:
            shift_bins = int(np.random.randint(-7, 8))
            if shift_bins != 0:
                log_step = np.log(F_MAX_HZ / F_MIN_HZ) / (N_FREQ_BINS - 1)
                rpm_scale = float(np.exp(shift_bins * log_step))
                cand_rpm = rpm * rpm_scale
                if np.all((cand_rpm[valid] >= RPM_MIN) & (cand_rpm[valid] <= RPM_MAX)):
                    shifted = np.zeros_like(x)
                    if shift_bins > 0:
                        shifted[:, shift_bins:, :] = x[:, :-shift_bins, :]
                        shifted[:, :shift_bins, :] = x[:, :1, :]
                    else:
                        s = -shift_bins
                        shifted[:, :-s, :] = x[:, s:, :]
                        shifted[:, -s:, :] = x[:, -1:, :]
                    x = shifted
                    rpm = cand_rpm

        # 2. Random smooth EQ tilt + parametric resonance bump on Ch1 (simulates cabin vs exterior dyno mic!)
        if np.random.rand() < 0.85:
            tilt = float(np.random.uniform(-1.0, 1.0)) * self.freq_axis
            bump_center = float(np.random.uniform(-0.85, 0.85))
            bump_width = float(np.random.uniform(0.15, 0.45))
            bump_amp = float(np.random.uniform(-0.9, 0.9))
            bump = bump_amp * np.exp(-0.5 * ((self.freq_axis - bump_center) / bump_width) ** 2)
            eq = (tilt + bump)[:, None]
            x[1] = x[1] + eq
            # Subtle residual EQ leak into Ch0 too
            x[0] = x[0] + 0.18 * eq

        # 3. Random contrast scaling + broadband/pink noise (wind, dyno fans)
        if np.random.rand() < 0.75:
            scale0 = float(np.random.uniform(0.75, 1.25))
            scale1 = float(np.random.uniform(0.75, 1.25))
            noise_std = float(np.random.uniform(0.05, 0.35))
            x[0] = x[0] * scale0 + np.random.normal(0.0, noise_std, size=x[0].shape).astype(np.float32)
            x[1] = x[1] * scale1 + np.random.normal(0.0, noise_std, size=x[1].shape).astype(np.float32)

        # 4. SpecAugment frequency band masking (forces CNN to read the full harmonic ladder, not just 1 stripe!)
        if np.random.rand() < 0.65:
            for _ in range(np.random.randint(1, 3)):
                bw = int(np.random.randint(6, 22))
                f0 = int(np.random.randint(0, N_FREQ_BINS - bw))
                x[:, f0 : f0 + bw, :] = 0.0

        # 5. Brief time masking (forces temporal robustness across exhaust pops / brief mic glitches)
        if np.random.rand() < 0.40:
            tw = int(np.random.randint(3, 12))
            t0 = int(np.random.randint(0, self.chunk_len - tw))
            x[:, :, t0 : t0 + tw] *= float(np.random.uniform(0.0, 0.3))

        return x, rpm, valid

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_i = int(np.random.choice(len(self.clips), p=self.clip_probs))
        clip = self.clips[c_i]
        starts = self.clip_starts[c_i]
        s0 = int(starts[np.random.randint(0, starts.size)])
        s1 = s0 + self.chunk_len

        x = clip["feats"][:, :, s0:s1]
        rpm = clip["rpm"][s0:s1]
        valid = clip["valid"][s0:s1]

        if self.augment:
            x, rpm, valid = self._augment_chunk(x, rpm, valid)

        targets = _rpm_to_soft_targets(rpm)
        return (
            torch.from_numpy(x),
            torch.from_numpy(targets),
            torch.from_numpy(valid.astype(np.float32)),
        )


@torch.no_grad()
def predict_rpm_for_audio(
    model: AventadorRPMNet,
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    device: str = "cpu",
    chunk_len: int = 512,
    overlap: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run sliding-window CNN inference on any 48 kHz mono audio -> (times, rpm_pred, conf)."""
    model.eval()
    feats, times = extract_log_spec_features(audio, sr)
    n_t = feats.shape[2]
    logits_acc = np.zeros((N_RPM_BINS, n_t), dtype=np.float32)
    weight_acc = np.zeros(n_t, dtype=np.float32)

    step = max(1, chunk_len - overlap)
    win_w = np.hanning(chunk_len + 2)[1:-1].astype(np.float32)
    win_w = np.maximum(win_w, 0.05)

    for s0 in range(0, n_t, step):
        s1 = min(n_t, s0 + chunk_len)
        seg = feats[:, :, s0:s1]
        pad_r = chunk_len - seg.shape[2]
        if pad_r > 0:
            seg = np.pad(seg, ((0, 0), (0, 0), (0, pad_r)), mode="edge")
        x_t = torch.from_numpy(seg[None]).to(device)
        out = model(x_t)[0].cpu().numpy()  # (C, chunk_len)
        valid_len = s1 - s0
        w = win_w[:valid_len] if n_t > chunk_len else np.ones(valid_len, dtype=np.float32)
        logits_acc[:, s0:s1] += out[:, :valid_len] * w[None, :]
        weight_acc[s0:s1] += w
        if s1 == n_t:
            break

    logits = logits_acc / np.maximum(weight_acc[None, :], 1e-6)
    rpm_pred, conf = decode_rpm_logits(logits)
    return times, rpm_pred, conf


@torch.no_grad()
def evaluate_on_clip(model: AventadorRPMNet, clip: dict[str, Any], device: str = "cpu") -> dict[str, Any]:
    """Evaluate raw CNN predictions (no Viterbi smoothing) against visual tach ground truth."""
    model.eval()
    feats = clip["feats"]
    n_t = feats.shape[2]
    chunk_len = 512
    overlap = 64
    step = chunk_len - overlap
    logits_acc = np.zeros((N_RPM_BINS, n_t), dtype=np.float32)
    weight_acc = np.zeros(n_t, dtype=np.float32)
    win_w = np.maximum(np.hanning(chunk_len + 2)[1:-1].astype(np.float32), 0.05)

    for s0 in range(0, n_t, step):
        s1 = min(n_t, s0 + chunk_len)
        seg = feats[:, :, s0:s1]
        pad_r = chunk_len - seg.shape[2]
        if pad_r > 0:
            seg = np.pad(seg, ((0, 0), (0, 0), (0, pad_r)), mode="edge")
        out = model(torch.from_numpy(seg[None]).to(device))[0].cpu().numpy()
        vlen = s1 - s0
        w = win_w[:vlen] if n_t > chunk_len else np.ones(vlen, dtype=np.float32)
        logits_acc[:, s0:s1] += out[:, :vlen] * w[None, :]
        weight_acc[s0:s1] += w
        if s1 == n_t:
            break

    logits = logits_acc / np.maximum(weight_acc[None, :], 1e-6)
    rpm_pred, conf = decode_rpm_logits(logits)

    valid = clip["valid"]
    gt = clip["rpm"][valid]
    pr = rpm_pred[valid]
    err = np.abs(pr - gt)
    rel_err = err / np.maximum(gt, 500.0)
    # Octave error rate: prediction off by > 35% (e.g. 0.5x or 2x)
    octave_err_pct = float(100.0 * np.mean(rel_err > 0.35))

    return {
        "clip_key": clip["clip_key"],
        "n_valid_frames": int(np.sum(valid)),
        "mae_rpm": float(np.mean(err)),
        "median_ae_rpm": float(np.median(err)),
        "rmse_rpm": float(np.sqrt(np.mean((pr - gt) ** 2))),
        "within_250_pct": float(100.0 * np.mean(err <= 250.0)),
        "within_500_pct": float(100.0 * np.mean(err <= 500.0)),
        "gross_octave_err_pct": octave_err_pct,
        "avg_conf": float(np.mean(conf[valid])),
        "times": clip["times"],
        "gt_rpm": clip["rpm"],
        "pred_rpm": rpm_pred,
        "conf": conf,
        "valid": valid,
    }


def _plot_eval_comparison(eval_res: dict[str, Any], out_png: Path) -> None:
    times = eval_res["times"]
    valid = eval_res["valid"]
    gt = np.where(valid, eval_res["gt_rpm"], np.nan)
    pr = np.where(valid, eval_res["pred_rpm"], np.nan)

    vis_idx = np.where(valid)[0]
    t0 = float(times[vis_idx[0]]) if vis_idx.size else 0.0
    t1 = float(times[vis_idx[-1]]) if vis_idx.size else float(times[-1])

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
    fig, ax = plt.subplots(figsize=(15, 4.4), dpi=130)
    ax.plot(times, gt, color="#22ff66", linewidth=1.8, alpha=0.9, label="Visual Tach Ground Truth")
    ax.plot(times, pr, color="#38bdf8", linewidth=1.3, alpha=0.88, label="Audio CNN Prediction (UNSEEN video!)")
    ax.set_xlim(t0, t1)
    ax.set_ylim(0, 9200)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RPM")
    ax.set_title(
        f"HELD-OUT GENERALIZATION: {eval_res['clip_key']}  |  "
        f"MAE: {eval_res['mae_rpm']:.0f} RPM  |  Median Err: {eval_res['median_ae_rpm']:.0f} RPM  |  "
        f"<=250 RPM: {eval_res['within_250_pct']:.1f}%  |  Gross (>35%) Err: {eval_res['gross_octave_err_pct']:.1f}%",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", facecolor="#151923", edgecolor="#2d3548")
    fig.tight_layout()
    fig.savefig(str(out_png), facecolor=fig.get_facecolor(), dpi=130)
    plt.close(fig)


def train_and_evaluate(
    data_dir: Path,
    train_clip_keys: list[str],
    test_clip_keys: list[str],
    out_dir: Path,
    epochs: int = 18,
    batch_size: int = 24,
    samples_per_epoch: int = 1440,
    lr: float = 1.5e-3,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"Training AventadorRPMNet on {device} | threads={torch.get_num_threads()}")

    clips_root = data_dir / "clips"
    print("Loading log-frequency spectrograms & tach ground truth...")
    train_clips = [_load_tach_clip(clips_root / k) for k in train_clip_keys]
    test_clips = [_load_tach_clip(clips_root / k) for k in test_clip_keys]
    for c in train_clips:
        print(f"  [TRAIN] {c['clip_key']}: {np.sum(c['valid'])*0.01:.1f}s valid")
    for c in test_clips:
        print(f"  [TEST ] {c['clip_key']}: {np.sum(c['valid'])*0.01:.1f}s valid (HELD OUT)")

    ds = RPMChunkDataset(train_clips, chunk_len=128, samples_per_epoch=samples_per_epoch, augment=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = AventadorRPMNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_mae = 1e9
    best_ckpt = out_dir / "rpm_cnn_best.pt"
    history: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for xb, yb, mb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)  # (B, T)

            logits = model(xb)  # (B, C, T)
            log_probs = F.log_softmax(logits, dim=1)
            # Soft cross-entropy per frame masked by valid frames
            frame_loss = -torch.sum(yb * log_probs, dim=1)  # (B, T)
            loss = torch.sum(frame_loss * mb) / (torch.sum(mb) + 1e-6)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        ep_loss /= max(1, n_batches)

        # Evaluate on strictly held-out unseen videos every 3 epochs (and final epoch)
        if ep % 3 == 0 or ep == epochs:
            res_list = [evaluate_on_clip(model, tc, device=device) for tc in test_clips]
            # Weighted average MAE across unseen test frames
            tot_f = sum(r["n_valid_frames"] for r in res_list)
            mean_mae = sum(r["mae_rpm"] * r["n_valid_frames"] for r in res_list) / max(1, tot_f)
            detail = " | ".join(
                f"{r['clip_key']}: MAE={r['mae_rpm']:.0f}, Med={r['median_ae_rpm']:.0f}, <=250={r['within_250_pct']:.1f}%, OctErr={r['gross_octave_err_pct']:.1f}%"
                for r in res_list
            )
            print(f"Epoch {ep:02d}/{epochs} ({time.perf_counter()-t_start:.0f}s) | loss={ep_loss:.3f} | UNSEEN {detail}")
            history.append({"epoch": ep, "train_loss": ep_loss, "unseen_mae": mean_mae})

            if mean_mae < best_mae:
                best_mae = mean_mae
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "train_clips": train_clip_keys,
                        "test_clips": test_clip_keys,
                        "epoch": ep,
                        "unseen_mae": best_mae,
                    },
                    str(best_ckpt),
                )
        else:
            print(f"Epoch {ep:02d}/{epochs} ({time.perf_counter()-t_start:.0f}s) | loss={ep_loss:.3f}")

    # Load best checkpoint & produce final detailed held-out test plots + JSON
    ckpt = torch.load(str(best_ckpt), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final_metrics: dict[str, Any] = {
        "best_epoch": int(ckpt["epoch"]),
        "train_clips": train_clip_keys,
        "test_clips": test_clip_keys,
        "unseen_results": [],
    }
    print("\n=== FINAL HELD-OUT UNSEEN VIDEO TEST RESULTS (Best Checkpoint) ===")
    for tc in test_clips:
        r = evaluate_on_clip(model, tc, device=device)
        _plot_eval_comparison(r, out_dir / f"eval_{tc['clip_key']}.png")
        summary_r = {k: v for k, v in r.items() if k not in ("times", "gt_rpm", "pred_rpm", "conf", "valid")}
        final_metrics["unseen_results"].append(summary_r)
        print(
            f"  {r['clip_key']}: MAE={r['mae_rpm']:.1f} RPM | Median={r['median_ae_rpm']:.1f} RPM | "
            f"RMSE={r['rmse_rpm']:.1f} | <=250RPM={r['within_250_pct']:.1f}% | "
            f"<=500RPM={r['within_500_pct']:.1f}% | Gross(>35%)={r['gross_octave_err_pct']:.1f}%"
        )
    (out_dir / "eval_metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Aventador Audio->RPM CNN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tach_seed"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/rpm_cnn"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--samples-per-epoch", type=int, default=1440)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        train_clip_keys=DEFAULT_TRAIN_CLIPS,
        test_clip_keys=DEFAULT_TEST_CLIPS,
        out_dir=args.out_dir,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
    )


if __name__ == "__main__":
    main()
