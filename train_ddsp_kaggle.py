"""Train AventadorDDSP on Kaggle GPU (or locally) and export A/B validation WAVs + checkpoint."""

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
from scipy.signal import stft
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from synth.model import AventadorDDSP, HOP_LENGTH, MultiResolutionSTFTLoss, SAMPLE_RATE


def _find_bundle_dir(user_dir: Path | None) -> Path:
    if user_dir is not None and (user_dir / "manifest.json").exists():
        return user_dir
    # Auto-discover inside Kaggle /kaggle/input or local data/kaggle_bundle
    candidates = [Path("data/kaggle_bundle")]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for m in kaggle_in.rglob("manifest.json"):
            candidates.insert(0, m.parent)
    for c in candidates:
        if (c / "manifest.json").exists():
            return c
    raise FileNotFoundError(
        "Could not find manifest.json. Pass --bundle-dir or attach the Kaggle bundle dataset."
    )


def _load_bundle_clip(npz_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    d = np.load(str(npz_path))
    audio = d["audio_i16"].astype(np.float32) / 32767.0
    return {
        "clip_key": entry["clip_key"],
        "car_id": int(entry["car_id"]),
        "car_name": entry["car_name"],
        "split": entry["split"],
        "audio": audio,
        "rpm": d["rpm"].astype(np.float32),
        "drpm_dt": d["drpm_dt"].astype(np.float32),
        "load": d["load"].astype(np.float32),
        "usable": d["usable"].astype(bool),
    }


class DDSPChunkDataset(Dataset):
    """Random 2.0-second usable engine chunks balanced across Aventador variants."""

    def __init__(
        self,
        clips: list[dict[str, Any]],
        chunk_frames: int = 200,  # 2.0 seconds at 100 Hz -> 96,000 samples at 48 kHz
        steps_per_epoch: int = 1280,
        min_usable_frac: float = 0.85,
    ) -> None:
        self.clips = clips
        self.chunk_frames = chunk_frames
        self.steps_per_epoch = steps_per_epoch

        self.starts: list[np.ndarray] = []
        weights: list[float] = []
        for c in clips:
            u = c["usable"]
            if u.size <= chunk_frames:
                self.starts.append(np.array([], dtype=np.int32))
                weights.append(0.0)
                continue
            csum = np.concatenate(([0], np.cumsum(u.astype(np.int32))))
            win_u = csum[chunk_frames:] - csum[:-chunk_frames]
            st = np.where(win_u >= int(min_usable_frac * chunk_frames))[0].astype(np.int32)
            if st.size == 0:
                st = np.where(win_u >= int(0.50 * chunk_frames))[0].astype(np.int32)
            self.starts.append(st)
            # Sublinear weighting so every car variant gets solid training coverage
            weights.append(float(np.sqrt(max(0, st.size))) if st.size > 0 else 0.0)

        w_sum = sum(weights)
        if w_sum <= 0:
            raise RuntimeError("No valid training chunks found in bundle.")
        self.probs = np.array([w / w_sum for w in weights], dtype=np.float64)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ci = int(np.random.choice(len(self.clips), p=self.probs))
        c = self.clips[ci]
        st_arr = self.starts[ci]
        f0 = int(st_arr[np.random.randint(0, st_arr.size)])
        f1 = f0 + self.chunk_frames
        s0, s1 = f0 * HOP_LENGTH, f1 * HOP_LENGTH

        audio = c["audio"][s0:s1]
        rpm = c["rpm"][f0:f1]
        load = c["load"][f0:f1]
        drpm_dt = c["drpm_dt"][f0:f1]
        usable = c["usable"][f0:f1].astype(np.float32)

        return {
            "audio": torch.from_numpy(audio.copy()),
            "rpm": torch.from_numpy(rpm.copy()),
            "load": torch.from_numpy(load.copy()),
            "drpm_dt": torch.from_numpy(drpm_dt.copy()),
            "usable": torch.from_numpy(usable.copy()),
            "car_id": torch.tensor(c["car_id"], dtype=torch.long),
        }


def _find_best_val_window(val_clip: dict[str, Any], frames: int = 1200) -> tuple[int, int]:
    """Find the cleanest contiguous high-action window (default 12s) in the held-out val clip."""
    u = val_clip["usable"]
    n = u.size
    frames = min(frames, n)
    best_f0 = 0
    best_score = -1.0
    for f0 in range(0, max(1, n - frames + 1), 50):
        u_frac = float(np.mean(u[f0 : f0 + frames]))
        rpm_std = float(np.std(val_clip["rpm"][f0 : f0 + frames]))
        sc = u_frac * 1000.0 + rpm_std * 0.25
        if sc > best_score:
            best_score = sc
            best_f0 = f0
    return best_f0, best_f0 + frames


@torch.no_grad()
def _evaluate_val(
    model: AventadorDDSP,
    criterion: MultiResolutionSTFTLoss,
    val_clips: list[dict[str, Any]],
    device: torch.device,
    chunk_frames: int = 200,
    noise_scale: float = 1.0,
    shaper_scale: float = 1.0,
) -> float:
    model.eval()
    losses: list[float] = []
    for vc in val_clips:
        u = vc["usable"]
        for f0 in range(0, max(0, u.size - chunk_frames), chunk_frames):
            f1 = f0 + chunk_frames
            if float(np.mean(u[f0:f1])) < 0.70:
                continue
            s0, s1 = f0 * HOP_LENGTH, f1 * HOP_LENGTH
            rpm = torch.from_numpy(vc["rpm"][f0:f1]).unsqueeze(0).to(device)
            load = torch.from_numpy(vc["load"][f0:f1]).unsqueeze(0).to(device)
            drpm = torch.from_numpy(vc["drpm_dt"][f0:f1]).unsqueeze(0).to(device)
            cid = torch.tensor([vc["car_id"]], dtype=torch.long, device=device)
            tgt = torch.from_numpy(vc["audio"][s0:s1]).unsqueeze(0).to(device)
            mask = torch.from_numpy(np.repeat(u[f0:f1].astype(np.float32), HOP_LENGTH)).unsqueeze(0).to(device)
            pred = model(rpm, load, drpm, cid, noise_scale=noise_scale, shaper_scale=shaper_scale)
            losses.append(float(criterion(pred, tgt, mask).item()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def _render_ab_outputs(
    model: AventadorDDSP,
    val_clip: dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> None:
    """Export Real vs. AI WAVs + style-transfer WAV + synthetic sweep + spectrogram comparison."""
    model.eval()
    f0, f1 = _find_best_val_window(val_clip, frames=1200)  # 12 seconds
    s0, s1 = f0 * HOP_LENGTH, f1 * HOP_LENGTH

    real_audio = val_clip["audio"][s0:s1]
    rpm = torch.from_numpy(val_clip["rpm"][f0:f1]).unsqueeze(0).to(device)
    load = torch.from_numpy(val_clip["load"][f0:f1]).unsqueeze(0).to(device)
    drpm = torch.from_numpy(val_clip["drpm_dt"][f0:f1]).unsqueeze(0).to(device)

    ai_same = model(rpm, load, drpm, torch.tensor([val_clip["car_id"]], device=device))[0].cpu().numpy()
    ai_f1 = model(rpm, load, drpm, torch.tensor([0], device=device))[0].cpu().numpy()  # car_id=0: svj_f1_exhaust

    sf.write(str(out_dir / "val_real.wav"), np.clip(real_audio, -1, 1), SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(out_dir / "val_ai_matched.wav"), np.clip(ai_same, -1, 1), SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(out_dir / "val_ai_f1_exhaust.wav"), np.clip(ai_f1, -1, 1), SAMPLE_RATE, subtype="PCM_16")

    # Pure synthetic scripted driving curve (10s: idle -> 1st/2nd pull -> ISR upshift -> downshift blip -> decel)
    n_syn = 1000  # 10s at 100 Hz
    syn_rpm = np.zeros(n_syn, dtype=np.float32)
    syn_load = np.zeros(n_syn, dtype=np.float32)
    # 0.0-1.2s idle
    syn_rpm[:120] = 850.0
    syn_load[:120] = 0.12
    # 1.2-4.2s WOT pull 850 -> 8500
    syn_rpm[120:420] = np.linspace(850.0, 8500.0, 300)
    syn_load[120:420] = 0.90
    # 4.2-4.26s crisp ISR upshift 8500 -> 6400
    syn_rpm[420:426] = np.linspace(8500.0, 6400.0, 6)
    syn_load[420:426] = 0.15
    # 4.26-6.5s WOT next gear 6400 -> 8600
    syn_rpm[426:650] = np.linspace(6400.0, 8600.0, 224)
    syn_load[426:650] = 0.92
    # 6.5-7.8s lift-off coastdown 8600 -> 4500
    syn_rpm[650:780] = np.linspace(8600.0, 4500.0, 130)
    syn_load[650:780] = 0.18
    # 7.8-8.0s downshift rev-match blip 4500 -> 6300
    syn_rpm[780:800] = np.linspace(4500.0, 6300.0, 20)
    syn_load[780:800] = 0.72
    # 8.0-10.0s coastdown to 2500
    syn_rpm[800:] = np.linspace(6300.0, 2500.0, 200)
    syn_load[800:] = 0.15
    syn_drpm = np.gradient(syn_rpm, 0.01).astype(np.float32)

    syn_out = model(
        torch.from_numpy(syn_rpm).unsqueeze(0).to(device),
        torch.from_numpy(syn_load).unsqueeze(0).to(device),
        torch.from_numpy(syn_drpm).unsqueeze(0).to(device),
        torch.tensor([0], device=device),  # F1 SVJ exhaust
    )[0].cpu().numpy()
    sf.write(str(out_dir / "synthetic_test_f1.wav"), np.clip(syn_out, -1, 1), SAMPLE_RATE, subtype="PCM_16")

    # Side-by-side spectrogram comparison PNG
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#151923",
            "axes.edgecolor": "#2d3548",
            "axes.labelcolor": "#d8dee9",
            "xtick.color": "#9aa5b8",
            "ytick.color": "#9aa5b8",
            "text.color": "#e5e9f0",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.2), dpi=125, sharex=True, sharey=True)
    for ax, wav, title in [
        (axes[0], real_audio, f"REAL Held-Out Audio ({val_clip['clip_key']}, {val_clip['car_name']})"),
        (axes[1], ai_same, f"AI DDSP + Waveshaper Synthesis ({val_clip['car_name']})"),
    ]:
        f, t, z = stft(wav, fs=SAMPLE_RATE, nperseg=2048, noverlap=1536, nfft=4096)
        fm = (f >= 40.0) & (f <= 8000.0)
        db = 20.0 * np.log10(np.abs(z[fm]) + 1e-6)
        vmax = float(np.percentile(db, 99.5))
        ax.pcolormesh(t, f[fm], db, shading="auto", cmap="magma", vmin=vmax - 68, vmax=vmax)
        ax.set_yscale("log")
        ax.set_ylim(45.0, 8000.0)
        ax.set_ylabel("Freq (Hz)")
        ax.set_title(title, fontsize=11)
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(str(out_dir / "val_comparison_spectrogram.png"), facecolor=fig.get_facecolor(), dpi=125)
    plt.close(fig)


def train(
    bundle_dir: Path,
    out_dir: Path,
    epochs: int = 60,
    batch_size: int = 8,
    steps_per_epoch: int = 640,
    chunk_frames: int = 200,
    lr: float = 2e-3,
    shaper_channels: int = 16,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Bundle: {bundle_dir}")

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    n_cars = max(int(k) for k in manifest["car_id_map"].keys()) + 1

    train_clips: list[dict[str, Any]] = []
    val_clips: list[dict[str, Any]] = []
    for entry in manifest["clips"]:
        clip = _load_bundle_clip(bundle_dir / entry["file"], entry)
        if entry["split"] == "val":
            val_clips.append(clip)
        else:
            train_clips.append(clip)

    print(f"Loaded {len(train_clips)} train clips & {len(val_clips)} val clips (n_cars={n_cars})")

    ds = DDSPChunkDataset(train_clips, chunk_frames=chunk_frames, steps_per_epoch=steps_per_epoch)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)

    model = AventadorDDSP(n_cars=n_cars, shaper_channels=shaper_channels).to(device)
    criterion = MultiResolutionSTFTLoss().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AventadorDDSP parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.04)

    best_val = 1e9
    best_ckpt = out_dir / "aventador_ddsp_best.pt"
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    # 3-stage warmup schedule (scales smoothly with total epochs):
    #   Stage 1 (0..20% epochs): Pure V12 harmonics + exhaust FIR (zero noise, zero shaper)
    #   Stage 2 (20..40% epochs): Ramp filtered noise 0 -> 1
    #   Stage 3 (40..100% epochs): Ramp causal neural waveshaper 0 -> 1
    e_noise_start = max(1, int(round(epochs * 0.20))) if epochs >= 5 else 0
    e_noise_full = max(e_noise_start + 1, int(round(epochs * 0.40))) if epochs >= 5 else 1
    e_shaper_start = e_noise_full if epochs >= 5 else 0
    e_shaper_full = max(e_shaper_start + 1, int(round(epochs * 0.55))) if epochs >= 5 else 1

    for ep in range(1, epochs + 1):
        if epochs < 5:
            noise_scale, shaper_scale = 1.0, 1.0
        else:
            noise_scale = float(np.clip((ep - e_noise_start) / max(1, e_noise_full - e_noise_start), 0.0, 1.0))
            shaper_scale = float(np.clip((ep - e_shaper_start) / max(1, e_shaper_full - e_shaper_start), 0.0, 1.0))

        model.train()
        tr_loss = 0.0
        h_rms_acc = 0.0
        n_rms_acc = 0.0
        n_b = 0
        for batch in loader:
            rpm = batch["rpm"].to(device)
            load = batch["load"].to(device)
            drpm = batch["drpm_dt"].to(device)
            cid = batch["car_id"].to(device)
            tgt = batch["audio"].to(device)
            # Upsample frame usable mask (B, T) -> sample mask (B, N)
            mask = batch["usable"].to(device).repeat_interleave(HOP_LENGTH, dim=1)

            out = model(
                rpm,
                load,
                drpm,
                cid,
                return_components=True,
                noise_scale=noise_scale,
                shaper_scale=shaper_scale,
            )
            loss_final = criterion(out["audio"], tgt, mask)
            # Auxiliary harmonic-only loss keeps oscillators locked to the V12 spectrum at all times!
            loss_harm = criterion(out["harm"], tgt, mask)
            # Mild noise sparsity keeps filtered noise subtle (airflow/intake fizz, never wind!)
            noise_reg = 0.20 * torch.mean(out["noise_mags"]) if noise_scale > 0.0 else 0.0
            # Small regularization on exhaust IR tail so it stays crisp and non-ringy
            ir_reg = 1e-3 * torch.mean(model.exhaust_ir[:, 1:] ** 2)
            loss = loss_final + 0.25 * loss_harm + noise_reg + ir_reg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_loss += float(loss_final.item())
            h_rms_acc += float(torch.sqrt(torch.mean(out["harm"].detach() ** 2)).item())
            n_rms_acc += float(torch.sqrt(torch.mean(out["noise"].detach() ** 2)).item())
            n_b += 1

        sched.step()
        tr_loss /= max(1, n_b)
        h_rms_avg = h_rms_acc / max(1, n_b)
        n_rms_avg = n_rms_acc / max(1, n_b)

        do_val = (ep == 1) or (ep % 5 == 0) or (ep == epochs)
        if do_val and val_clips:
            val_loss = _evaluate_val(
                model,
                criterion,
                val_clips,
                device,
                chunk_frames=chunk_frames,
                noise_scale=noise_scale,
                shaper_scale=shaper_scale,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"Epoch {ep:03d}/{epochs} ({elapsed:5.0f}s) | n={noise_scale:.2f} s={shaper_scale:.2f} | "
                f"train={tr_loss:.4f} | val={val_loss:.4f} | harm_rms={h_rms_avg:.4f} noise_rms={n_rms_avg:.4f}"
            )
            history.append(
                {
                    "epoch": ep,
                    "train_mrstft": tr_loss,
                    "val_mrstft": val_loss,
                    "harm_rms": h_rms_avg,
                    "noise_rms": n_rms_avg,
                }
            )
            # Allow checkpoint saving once full model is active (or on final epoch / tiny smoke tests)
            can_save = (shaper_scale >= 0.99) or (ep == epochs) or (epochs < 5)
            if can_save and val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": {
                            "n_cars": n_cars,
                            "shaper_channels": shaper_channels,
                            "sample_rate": SAMPLE_RATE,
                            "hop_length": HOP_LENGTH,
                            "car_id_map": manifest["car_id_map"],
                        },
                        "epoch": ep,
                        "val_mrstft": best_val,
                    },
                    str(best_ckpt),
                )
        else:
            elapsed = time.perf_counter() - t0
            print(
                f"Epoch {ep:03d}/{epochs} ({elapsed:5.0f}s) | n={noise_scale:.2f} s={shaper_scale:.2f} | "
                f"train={tr_loss:.4f} | harm_rms={h_rms_avg:.4f} noise_rms={n_rms_avg:.4f}"
            )

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Export A/B validation audio & spectrogram comparison using best checkpoint
    if best_ckpt.exists() and val_clips:
        ckpt = torch.load(str(best_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"\nBest checkpoint: epoch {ckpt['epoch']} (val_mrstft={ckpt['val_mrstft']:.4f})")
        _render_ab_outputs(model, val_clips[0], out_dir, device)
        print(f"Saved A/B WAVs & spectrogram comparison in: {out_dir.resolve()}")

    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Aventador V12 DDSP + Causal Waveshaper.")
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("models/ddsp_v1"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=640)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--shaper-channels", type=int, default=16)
    args = parser.parse_args()

    bdir = _find_bundle_dir(args.bundle_dir)
    train(
        bundle_dir=bdir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        shaper_channels=args.shaper_channels,
    )


if __name__ == "__main__":
    main()
