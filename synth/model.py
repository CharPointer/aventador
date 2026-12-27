"""Real-time Aventador V12 DDSP + Causal Neural Waveshaper (PyTorch).

Architecture designed for:
  - Fast GPU training on Kaggle (T4 / P100) with Multi-Resolution STFT loss
  - Comfortable real-time streaming inference (48 kHz, 10 ms blocks) on laptop CPU (Ryzen 7 5700U)

Signal chain:
  1. ControlNet (100 Hz causal GRU):
       (RPM, load, dRPM/dt, car_id) -> 96 V12 harmonic amps (3rd + 6th order series),
       64-band noise filter gains, and 16-dim waveshaper conditioning.
  2. Harmonic + Filtered Noise DDSP Core (48 kHz):
       Phase-continuous V12 additive bank (f_base = RPM / 20 -> covers 3rd, 6th, 9th, 12th... orders
       with automatic Nyquist anti-aliasing + learnable harmonic phases) + causal FIR-filtered noise.
  3. Causal Exhaust Waveshaper (48 kHz, lightweight 4-layer FiLM-conditioned dilated WaveNet/TCN):
       Adds raw V12 combustion bark, phase-locked grit, and nonlinear saturation.
  4. Per-Car Learnable Exhaust Resonance FIR (256 taps = 5.3 ms causal Conv1d):
       Models header/exhaust pipe resonances & mic coloration per Aventador variant.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


SAMPLE_RATE = 48000
HOP_LENGTH = 480  # 10 ms control frame -> 100 Hz
N_HARMONICS = 96  # Multiples 1..96 of 3rd-order base (RPM / 20) -> covers 3rd, 6th, 9th, 12th...
N_NOISE_BANDS = 64
NOISE_IR_LEN = 65  # Odd causal FIR length for filtered broadband noise
EXHAUST_IR_LEN = 256  # 5.33 ms learnable per-car exhaust/mic resonance FIR


def exp_sigmoid(x: torch.Tensor, exponent: float = 10.0, max_value: float = 2.0, threshold: float = 1e-7) -> torch.Tensor:
    """Standard DDSP exponential sigmoid for smooth positive log-scale amplitudes."""
    return max_value * torch.sigmoid(x) ** math.log(exponent) + threshold


def _normalize_controls(
    rpm: torch.Tensor,
    load: torch.Tensor,
    drpm_dt: torch.Tensor,
) -> torch.Tensor:
    """Normalize (B, T) control curves into (B, T, 4) network input."""
    rpm_c = torch.clamp(rpm, 500.0, 9500.0)
    log_rpm = (torch.log(rpm_c) - math.log(600.0)) / (math.log(9000.0) - math.log(600.0))
    lin_rpm = (rpm_c - 600.0) / (9000.0 - 600.0)
    load_c = torch.clamp(load, 0.0, 1.0)
    drpm_n = torch.tanh(drpm_dt / 2500.0)
    return torch.stack([log_rpm, lin_rpm, load_c, drpm_n], dim=-1)


class CausalWaveNetBlock(nn.Module):
    """Lightweight causal gated dilated Conv1d block with FiLM conditioning."""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size=kernel_size, dilation=dilation)
        self.cond_proj = nn.Conv1d(cond_dim, channels * 2, kernel_size=1)
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N), cond: (B, cond_dim, N)
        h = F.pad(x, (self.pad, 0))
        h = self.conv(h) + self.cond_proj(cond)
        h_f, h_g = h.chunk(2, dim=1)
        z = torch.tanh(h_f) * torch.sigmoid(h_g)
        return x + self.out_proj(z)

    def forward_stream(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal streaming block using a rolling history buffer of length `self.pad`."""
        x_cat = torch.cat([buf, x], dim=-1)  # (B, C, pad + N)
        next_buf = x_cat[:, :, -self.pad :] if self.pad > 0 else buf
        h = self.conv(x_cat) + self.cond_proj(cond)
        h_f, h_g = h.chunk(2, dim=1)
        z = torch.tanh(h_f) * torch.sigmoid(h_g)
        return x + self.out_proj(z), next_buf


class CausalExhaustShaper(nn.Module):
    """Lightweight 48 kHz causal neural waveshaper (~16 ch, 4 dilated layers)."""

    def __init__(self, channels: int = 16, cond_dim: int = 16, dilations: tuple[int, ...] = (1, 2, 4, 8)) -> None:
        super().__init__()
        self.channels = channels
        self.dilations = dilations
        self.in_conv = nn.Conv1d(1, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [CausalWaveNetBlock(channels, cond_dim, kernel_size=3, dilation=d) for d in dilations]
        )
        self.out_conv = nn.Conv1d(channels, 1, kernel_size=1)
        # Start near identity so DDSP harmonic core converges cleanly first
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, audio: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # audio: (B, N), cond: (B, cond_dim, N)
        h = self.in_conv(audio.unsqueeze(1))
        for blk in self.blocks:
            h = blk(h, cond)
        delta = torch.tanh(self.out_conv(h).squeeze(1))
        return audio + self.res_scale * delta

    def init_buffers(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        return [
            torch.zeros(batch_size, self.channels, blk.pad, device=device) for blk in self.blocks
        ]

    def forward_stream(
        self,
        audio: torch.Tensor,
        cond: torch.Tensor,
        buffers: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.in_conv(audio.unsqueeze(1))
        next_bufs: list[torch.Tensor] = []
        for blk, buf in zip(self.blocks, buffers):
            h, nb = blk.forward_stream(h, cond, buf)
            next_bufs.append(nb)
        delta = torch.tanh(self.out_conv(h).squeeze(1))
        return audio + self.res_scale * delta, next_bufs


@dataclass
class SynthStreamState:
    gru_hidden: torch.Tensor
    phase: torch.Tensor             # (B,) current base oscillator phase in [0, 2*pi)
    noise_buf: torch.Tensor         # (B, NOISE_IR_LEN - 1)
    shaper_bufs: list[torch.Tensor]
    exhaust_buf: torch.Tensor       # (B, EXHAUST_IR_LEN - 1)


class AventadorDDSP(nn.Module):
    """Real-time Aventador V12 DDSP + Causal Neural Waveshaper."""

    def __init__(
        self,
        n_cars: int = 5,
        n_harmonics: int = N_HARMONICS,
        n_noise_bands: int = N_NOISE_BANDS,
        hidden_dim: int = 128,
        car_emb_dim: int = 16,
        cond_dim: int = 16,
        shaper_channels: int = 16,
        sample_rate: int = SAMPLE_RATE,
        hop_length: int = HOP_LENGTH,
    ) -> None:
        super().__init__()
        self.n_cars = n_cars
        self.n_harmonics = n_harmonics
        self.n_noise_bands = n_noise_bands
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.sample_rate = sample_rate
        self.hop_length = hop_length

        self.car_emb = nn.Embedding(n_cars, car_emb_dim)

        # Control-rate causal encoder (100 Hz)
        self.ctrl_in = nn.Sequential(
            nn.Linear(4 + car_emb_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.ctrl_norm = nn.LayerNorm(hidden_dim)

        # Synthesizer parameter heads (100 Hz)
        # Independent per-harmonic amplitudes initialized with a natural 1/k^1.4 roll-off bias
        # so upper harmonics start quiet and NEVER drag down the V12 fundamentals on Step 1!
        self.head_harm_amps = nn.Linear(hidden_dim, n_harmonics)
        nn.init.zeros_(self.head_harm_amps.weight)
        k_idx = torch.arange(1, n_harmonics + 1, dtype=torch.float32)
        init_harm_bias = -2.2 - 1.5 * torch.log(k_idx)
        with torch.no_grad():
            self.head_harm_amps.bias.copy_(init_harm_bias)

        self.head_noise_mags = nn.Linear(hidden_dim, n_noise_bands)
        nn.init.zeros_(self.head_noise_mags.weight)
        nn.init.constant_(self.head_noise_mags.bias, -3.5)

        self.head_shaper_cond = nn.Linear(hidden_dim, cond_dim)

        # Learnable per-car static harmonic phase offsets (models asymmetric combustion pulse shape!)
        self.harm_phases = nn.Parameter(torch.zeros(n_cars, n_harmonics))

        # Harmonic multipliers 1..N of f_base = RPM / 20 (3rd order -> even k = 6th/12th/18th orders!)
        self.register_buffer(
            "harm_mults",
            torch.arange(1, n_harmonics + 1, dtype=torch.float32),
            persistent=False,
        )
        # Hann window for causal noise FIR kernel synthesis
        self.register_buffer(
            "noise_win",
            torch.hann_window(NOISE_IR_LEN, periodic=False),
            persistent=False,
        )

        # Audio-rate causal waveshaper (48 kHz)
        self.shaper = CausalExhaustShaper(channels=shaper_channels, cond_dim=cond_dim)

        # Learnable short per-car causal exhaust/mic resonance FIR (256 taps = 5.3 ms)
        # Initialized as a clean unit impulse (passthrough at epoch 0)
        init_ir = torch.zeros(n_cars, EXHAUST_IR_LEN)
        init_ir[:, 0] = 1.0
        self.exhaust_ir = nn.Parameter(init_ir)

    def _control_step(
        self,
        rpm: torch.Tensor,
        load: torch.Tensor,
        drpm_dt: torch.Tensor,
        car_id: torch.Tensor,
        gru_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 100 Hz ControlNet -> (harm_amps, noise_mags, shaper_cond, next_hidden)."""
        b, t = rpm.shape
        x_ctrl = _normalize_controls(rpm, load, drpm_dt)  # (B, T, 4)
        emb = self.car_emb(car_id).unsqueeze(1).expand(b, t, -1)  # (B, T, E)
        h = self.ctrl_in(torch.cat([x_ctrl, emb], dim=-1))
        h, next_h = self.gru(h, gru_hidden)
        h = self.ctrl_norm(h)

        # Independent non-dying per-harmonic amplitudes (softplus -> log-linear headroom, never dead!)
        harm_amps = 0.35 * F.softplus(self.head_harm_amps(h))                # (B, T, H)

        # Capped broadband noise filter (adds air/intake fizz without hijacking V12 harmonics)
        noise_mags = 0.08 * torch.sigmoid(self.head_noise_mags(h))           # (B, T, 64)
        shaper_cond = self.head_shaper_cond(h)                               # (B, T, C)
        return harm_amps, noise_mags, shaper_cond, next_h

    def _noise_mags_to_ir(self, noise_mags: torch.Tensor) -> torch.Tensor:
        """Convert (B, T, 64) band magnitudes -> causal linear-phase FIR kernels (B, T, NOISE_IR_LEN)."""
        # Pad from 64 bands to (NOISE_IR_LEN // 2 + 1) = 33 FFT bins cleanly via interpolation
        b, t, n_b = noise_mags.shape
        n_fft_bins = NOISE_IR_LEN // 2 + 1
        mags = F.interpolate(
            noise_mags.reshape(b * t, 1, n_b),
            size=n_fft_bins,
            mode="linear",
            align_corners=True,
        ).squeeze(1)  # (B*T, 33)
        # Zero-phase symmetric IR shifted to causal [0..NOISE_IR_LEN-1] and Hann-windowed
        ir = torch.fft.irfft(mags.to(torch.complex64), n=NOISE_IR_LEN, dim=-1).real
        ir = torch.roll(ir, shifts=NOISE_IR_LEN // 2, dims=-1) * self.noise_win[None, :]
        return ir.reshape(b, t, NOISE_IR_LEN)

    def _synthesize_filtered_noise_batch(self, noise_mags: torch.Tensor) -> torch.Tensor:
        """Synthesize time-varying filtered broadband noise for full sequence (B, T*hop)."""
        b, t, _ = noise_mags.shape
        n_samples = t * self.hop_length
        # White noise in [-1, 1]
        white = torch.empty(b, n_samples + NOISE_IR_LEN - 1, device=noise_mags.device).uniform_(-1.0, 1.0)
        # Overlap-add frame filtering (fast vectorized matmul via unfold!)
        # Unfold into T frames of length (hop + ir_len - 1)
        irs = self._noise_mags_to_ir(noise_mags)  # (B, T, L)
        # Apply per-frame causal FIR via grouped FFT conv or unfolded dot products
        # Using FFT conv per frame of size N_fft = 1024 (super fast on GPU & CPU!)
        frame_in_len = self.hop_length + NOISE_IR_LEN - 1
        n_fft = 1024
        # Slice each frame's causal input window: white[:, f*hop : f*hop + hop + L - 1]
        frames = white.unfold(dimension=1, size=frame_in_len, step=self.hop_length)  # (B, T, frame_in_len)
        # Flip IR? No, linear convolution in frequency domain = RFFT(x) * RFFT(ir)
        x_f = torch.fft.rfft(frames, n=n_fft, dim=-1)
        h_f = torch.fft.rfft(irs, n=n_fft, dim=-1)
        y_frames = torch.fft.irfft(x_f * h_f, n=n_fft, dim=-1)
        # Valid causal outputs sit at indices [NOISE_IR_LEN - 1 : NOISE_IR_LEN - 1 + hop]
        valid = y_frames[:, :, NOISE_IR_LEN - 1 : NOISE_IR_LEN - 1 + self.hop_length]
        return valid.reshape(b, n_samples)

    def _apply_exhaust_ir_batch(self, audio: torch.Tensor, car_id: torch.Tensor) -> torch.Tensor:
        """Apply per-car causal 256-tap exhaust resonance FIR filter."""
        b, n = audio.shape
        # Gather each batch item's IR (B, 1, L) and flip for causal conv1d
        ir = self.exhaust_ir[car_id]  # (B, L)
        ir_flip = torch.flip(ir, dims=[-1]).unsqueeze(1)  # (B, 1, L)
        x_pad = F.pad(audio, (EXHAUST_IR_LEN - 1, 0)).unsqueeze(0)  # (1, B, N + L - 1)
        y = F.conv1d(x_pad, ir_flip, groups=b)  # (1, B, N)
        return y.squeeze(0)

    def forward(
        self,
        rpm: torch.Tensor,
        load: torch.Tensor,
        drpm_dt: torch.Tensor,
        car_id: torch.Tensor,
        return_components: bool = False,
        noise_scale: float = 1.0,
        shaper_scale: float = 1.0,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Full batch forward pass for GPU training.

        Inputs:
          rpm, load, drpm_dt: (B, T) at 100 Hz
          car_id: (B,) integer variant index in [0..n_cars-1]
          noise_scale, shaper_scale: staged warmup multipliers in [0, 1]
        Returns:
          audio: (B, T * hop_length) at 48 kHz (or dict if return_components=True)
        """
        b, t = rpm.shape
        n_samples = t * self.hop_length

        harm_amps, noise_mags, shaper_cond, _ = self._control_step(rpm, load, drpm_dt, car_id)

        # 1. Upsample RPM & harmonic amps linearly from 100 Hz -> 48 kHz
        rpm_audio = F.interpolate(
            rpm.unsqueeze(1), size=n_samples, mode="linear", align_corners=False
        ).squeeze(1)  # (B, N)
        # Base oscillator frequency = 3rd order = RPM / 20
        f_base = torch.clamp(rpm_audio, 400.0, 9500.0) / 20.0  # (B, N)

        # Nyquist anti-aliasing mask at control rate (zeros any harmonic > 0.45 * sr)
        f_base_ctrl = torch.clamp(rpm, 400.0, 9500.0) / 20.0  # (B, T)
        harm_freqs_ctrl = f_base_ctrl.unsqueeze(-1) * self.harm_mults[None, None, :]  # (B, T, H)
        nyq_mask = (harm_freqs_ctrl < (0.45 * self.sample_rate)).to(harm_amps.dtype)
        harm_amps_masked = harm_amps * nyq_mask  # (B, T, H)

        amps_audio = F.interpolate(
            harm_amps_masked.transpose(1, 2), size=n_samples, mode="linear", align_corners=False
        )  # (B, H, N)

        # Phase-continuous integration in float64 to avoid precision drift over long clips
        phase_base = (
            2.0 * math.pi * torch.cumsum(f_base.double() / self.sample_rate, dim=-1)
        ) % (2.0 * math.pi)
        phase_base = phase_base.float()  # (B, N)

        # Additive V12 oscillator bank: sum_k a_k(t) * sin(k * phase(t) + phi_{car,k})
        phi = self.harm_phases[car_id].unsqueeze(-1)  # (B, H, 1)
        phases = phase_base.unsqueeze(1) * self.harm_mults[None, :, None] + phi  # (B, H, N)
        harm_audio = torch.sum(amps_audio * torch.sin(phases), dim=1)  # (B, N)

        # 2. Time-varying filtered broadband noise (scaled by warmup schedule)
        if noise_scale > 0.0:
            noise_audio = self._synthesize_filtered_noise_batch(noise_mags) * float(noise_scale)
        else:
            noise_audio = torch.zeros_like(harm_audio)
        ddsp_audio = harm_audio + noise_audio

        # 3. Audio-rate causal neural waveshaper (scaled by warmup schedule)
        if shaper_scale > 0.0:
            cond_audio = F.interpolate(
                shaper_cond.transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            )  # (B, cond_dim, N)
            shaped_full = self.shaper(ddsp_audio, cond_audio)
            shaped_audio = ddsp_audio + float(shaper_scale) * (shaped_full - ddsp_audio)
        else:
            shaped_audio = ddsp_audio

        # 4. Per-car causal exhaust resonance FIR
        final_audio = self._apply_exhaust_ir_batch(shaped_audio, car_id)
        final_audio = torch.tanh(final_audio * 1.1) / 1.1  # Gentle soft limiter protecting against overshoot

        if return_components:
            return {
                "audio": final_audio,
                "ddsp": ddsp_audio,
                "harm": harm_audio,
                "noise": noise_audio,
                "noise_mags": noise_mags,
            }
        return final_audio

    def init_stream_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> SynthStreamState:
        dev = torch.device(device)
        return SynthStreamState(
            gru_hidden=torch.zeros(1, batch_size, self.hidden_dim, device=dev),
            phase=torch.zeros(batch_size, device=dev, dtype=torch.float64),
            noise_buf=torch.zeros(batch_size, NOISE_IR_LEN - 1, device=dev),
            shaper_bufs=self.shaper.init_buffers(batch_size, dev),
            exhaust_buf=torch.zeros(batch_size, EXHAUST_IR_LEN - 1, device=dev),
        )

    @torch.no_grad()
    def render_block(
        self,
        rpm: float | torch.Tensor,
        load: float | torch.Tensor,
        drpm_dt: float | torch.Tensor,
        car_id: int | torch.Tensor,
        state: SynthStreamState,
        prev_rpm: float | None = None,
    ) -> tuple[torch.Tensor, SynthStreamState]:
        """Render one real-time 10 ms audio block (480 samples at 48 kHz) with zero clicks."""
        dev = state.gru_hidden.device
        b = state.gru_hidden.shape[1]

        def _to_bt(v: float | torch.Tensor) -> torch.Tensor:
            if isinstance(v, torch.Tensor):
                return v.to(dev).reshape(b, 1).float()
            return torch.full((b, 1), float(v), device=dev, dtype=torch.float32)

        rpm_t = _to_bt(rpm)
        load_t = _to_bt(load)
        drpm_t = _to_bt(drpm_dt)
        cid_t = (
            car_id.to(dev).reshape(b).long()
            if isinstance(car_id, torch.Tensor)
            else torch.full((b,), int(car_id), device=dev, dtype=torch.long)
        )

        harm_amps, noise_mags, shaper_cond, next_h = self._control_step(
            rpm_t, load_t, drpm_t, cid_t, state.gru_hidden
        )

        # Linearly ramp RPM across the 10 ms block for click-free continuous pitch glide
        n = self.hop_length
        r0 = float(prev_rpm) if prev_rpm is not None else float(rpm_t[0, 0].item())
        r1 = float(rpm_t[0, 0].item())
        rpm_ramp = torch.linspace(r0, r1, n, device=dev, dtype=torch.float64).unsqueeze(0).expand(b, n)
        f_base = torch.clamp(rpm_ramp, 400.0, 9500.0) / 20.0

        dphi = 2.0 * math.pi * f_base / self.sample_rate
        phase_block = state.phase.unsqueeze(-1) + torch.cumsum(dphi, dim=-1)
        next_phase = phase_block[:, -1] % (2.0 * math.pi)
        phase_f32 = (phase_block % (2.0 * math.pi)).float()  # (B, N)

        # Nyquist mask
        harm_freqs = (torch.clamp(rpm_t, 400.0, 9500.0) / 20.0).unsqueeze(-1) * self.harm_mults[None, None, :]
        amps = (harm_amps * (harm_freqs < 0.45 * self.sample_rate).float()).squeeze(1)  # (B, H)
        phi = self.harm_phases[cid_t].unsqueeze(-1)  # (B, H, 1)
        phases = phase_f32.unsqueeze(1) * self.harm_mults[None, :, None] + phi
        harm_audio = torch.sum(amps.unsqueeze(-1) * torch.sin(phases), dim=1)  # (B, N)

        # Streaming causal filtered noise
        ir = self._noise_mags_to_ir(noise_mags).squeeze(1)  # (B, NOISE_IR_LEN)
        white_new = torch.empty(b, n, device=dev).uniform_(-1.0, 1.0)
        white_cat = torch.cat([state.noise_buf, white_new], dim=-1)  # (B, L-1+N)
        next_noise_buf = white_cat[:, -(NOISE_IR_LEN - 1) :]
        ir_flip = torch.flip(ir, dims=[-1]).unsqueeze(1)
        noise_audio = F.conv1d(white_cat.unsqueeze(0), ir_flip, groups=b).squeeze(0)  # (B, N)

        ddsp_audio = harm_audio + noise_audio

        # Streaming causal waveshaper
        cond_audio = shaper_cond.transpose(1, 2).expand(b, self.cond_dim, n)
        shaped_audio, next_shaper_bufs = self.shaper.forward_stream(
            ddsp_audio, cond_audio, state.shaper_bufs
        )

        # Streaming causal exhaust resonance FIR
        ex_cat = torch.cat([state.exhaust_buf, shaped_audio], dim=-1)
        next_ex_buf = ex_cat[:, -(EXHAUST_IR_LEN - 1) :]
        ex_ir_flip = torch.flip(self.exhaust_ir[cid_t], dims=[-1]).unsqueeze(1)
        final_audio = F.conv1d(ex_cat.unsqueeze(0), ex_ir_flip, groups=b).squeeze(0)
        final_audio = torch.tanh(final_audio * 1.1) / 1.1

        next_state = SynthStreamState(
            gru_hidden=next_h,
            phase=next_phase,
            noise_buf=next_noise_buf,
            shaper_bufs=next_shaper_bufs,
            exhaust_buf=next_ex_buf,
        )
        return final_audio, next_state


class MultiResolutionSTFTLoss(nn.Module):
    """6-scale Multi-Resolution STFT Loss + high-frequency pre-emphasis for realistic V12 rasp."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096),
        pre_emph: float = 0.85,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.pre_emph = pre_emph
        for n in fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def _stft_mag(self, x: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = n_fft // 4
        win = getattr(self, f"win_{n_fft}")
        spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            return_complex=True,
            center=True,
        )
        return torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-7)

    def _mrstft(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_tensor(0.0)
        for n_fft in self.fft_sizes:
            if pred.shape[-1] < n_fft:
                continue
            mp = self._stft_mag(pred, n_fft)
            mt = self._stft_mag(target, n_fft)
            sc = torch.norm(mt - mp, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-5)
            log_l1 = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
            total = total + sc.mean() + log_l1
        return total / len(self.fft_sizes)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, sample_mask: torch.Tensor | None = None) -> torch.Tensor:
        if sample_mask is not None:
            pred = pred * sample_mask
            target = target * sample_mask
        base_loss = self._mrstft(pred, target)
        # Pre-emphasized MRSTFT ensures crisp upper V12 harmonics & exhaust sizzle (2-12 kHz)
        if self.pre_emph > 0.0 and pred.shape[-1] > 2:
            p_pe = pred[:, 1:] - self.pre_emph * pred[:, :-1]
            t_pe = target[:, 1:] - self.pre_emph * target[:, :-1]
            pe_loss = self._mrstft(p_pe, t_pe)
            return base_loss + 0.5 * pe_loss
        return base_loss
