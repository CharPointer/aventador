"""Local real-time CPU benchmark, scripted drivetrain renderer, and live interactive player."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from synth.model import AventadorDDSP, HOP_LENGTH, SAMPLE_RATE


# Real Lamborghini Aventador 7-speed ISR gear ratios (scaled to natural road/rev speed)
GEAR_RATIOS = [3.909, 2.438, 1.810, 1.458, 1.185, 0.967, 0.844]


class SimpleISRDrivetrain:
    """Lightweight 7-speed Aventador ISR drivetrain physics for interactive driving."""

    def __init__(self) -> None:
        self.gear = 1  # 1..7
        self.rpm = 850.0
        self.prev_rpm = 850.0
        self.throttle = 0.0
        self.wheel_speed = 0.0  # arbitrary normalized speed
        self.shift_timer = 0.0
        self.blip_timer = 0.0
        self.idle_rpm = 850.0
        self.redline_rpm = 8600.0

    def upshift(self) -> None:
        if self.gear < 7:
            old_r = GEAR_RATIOS[self.gear - 1]
            self.gear += 1
            new_r = GEAR_RATIOS[self.gear - 1]
            # Crisp ISR torque cut (~60 ms)
            self.rpm = max(self.idle_rpm, self.rpm * (new_r / old_r))
            self.shift_timer = 0.06

    def downshift(self) -> None:
        if self.gear > 1:
            old_r = GEAR_RATIOS[self.gear - 1]
            new_r = GEAR_RATIOS[self.gear - 2]
            target = self.rpm * (new_r / old_r)
            if target < self.redline_rpm - 200.0:
                self.gear -= 1
                self.blip_timer = 0.14  # aggressive rev-match blip

    def step(self, dt: float = 0.01) -> tuple[float, float, float]:
        """Advance drivetrain by dt (10 ms) -> (rpm, load, drpm_dt)."""
        self.prev_rpm = self.rpm
        g_ratio = GEAR_RATIOS[self.gear - 1]

        if self.shift_timer > 0.0:
            self.shift_timer = max(0.0, self.shift_timer - dt)
            eff_load = 0.12
            drpm = -600.0
        elif self.blip_timer > 0.0:
            self.blip_timer = max(0.0, self.blip_timer - dt)
            eff_load = 0.78
            drpm = 8500.0
        else:
            eff_load = float(np.clip(0.10 + 0.85 * self.throttle, 0.08, 0.98))
            # Acceleration scales inversely with gear ratio (1st rockets up, 6th pulls steadily)
            accel = (self.throttle * 2600.0 * (g_ratio / 2.2)) - (0.35 + 0.18 * (self.rpm / 8500.0)) * 950.0
            if self.rpm < self.idle_rpm + 60.0 and self.throttle < 0.05:
                accel = (self.idle_rpm - self.rpm) * 8.0
            drpm = accel

        self.rpm = float(np.clip(self.rpm + drpm * dt, self.idle_rpm, self.redline_rpm))
        # Soft rev-limiter bounce at redline
        if self.rpm >= self.redline_rpm - 20.0 and self.throttle > 0.5:
            self.rpm -= 180.0
        drpm_actual = (self.rpm - self.prev_rpm) / dt
        return self.rpm, eff_load, drpm_actual


def load_model(ckpt_path: Path | None) -> tuple[AventadorDDSP, dict[str, str]]:
    if ckpt_path is not None and ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = AventadorDDSP(
            n_cars=int(cfg.get("n_cars", 5)),
            shaper_channels=int(cfg.get("shaper_channels", 16)),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        car_map = {str(k): str(v) for k, v in cfg.get("car_id_map", {}).items()}
        return model, car_map
    model = AventadorDDSP()
    model.eval()
    return model, {"0": "svj_f1_exhaust", "1": "lp700_stock", "2": "aventador_s_stock", "3": "svj_stock"}


def benchmark_realtime_cpu(model: AventadorDDSP, n_blocks: int = 300) -> None:
    """Measure exact per-10ms-block inference speed on CPU (RTF < 1.0 means real-time)."""
    torch.set_num_threads(1)  # Single-core real-time test!
    state = model.init_stream_state(batch_size=1, device="cpu")
    prev_rpm = 1200.0
    # Warmup
    for _ in range(15):
        _, state = model.render_block(3000.0, 0.7, 500.0, 0, state, prev_rpm=prev_rpm)
        prev_rpm = 3000.0

    t0 = time.perf_counter()
    for i in range(n_blocks):
        r = 1000.0 + (i / n_blocks) * 7500.0
        _, state = model.render_block(r, 0.85, 2500.0, 0, state, prev_rpm=prev_rpm)
        prev_rpm = r
    elapsed = time.perf_counter() - t0
    audio_sec = n_blocks * (HOP_LENGTH / SAMPLE_RATE)
    ms_per_block = (elapsed / n_blocks) * 1000.0
    rtf = elapsed / audio_sec
    print(
        f"Single-Core CPU Streaming Benchmark ({n_blocks} × 10 ms blocks = {audio_sec:.1f}s audio):\n"
        f"  Compute time: {elapsed:.3f}s  |  {ms_per_block:.2f} ms / 10.0 ms block\n"
        f"  Real-Time Factor (RTF): {rtf:.3f}x  ({'REAL-TIME OK!' if rtf < 0.85 else 'NEEDS OPTIMIZATION'})"
    )


def render_scripted_demo(model: AventadorDDSP, car_id: int, out_wav: Path) -> None:
    """Render a 12-second scripted ISR acceleration + upshifts + downshifts WAV using streaming API."""
    drive = SimpleISRDrivetrain()
    state = model.init_stream_state(batch_size=1, device="cpu")
    blocks: list[np.ndarray] = []
    n_blocks = 1200  # 12 seconds

    for i in range(n_blocks):
        t = i * 0.01
        if t < 1.0:
            drive.throttle = 0.0
        elif t < 7.5:
            drive.throttle = 1.0
            if drive.rpm >= 8450.0 and drive.gear < 6:
                drive.upshift()
        else:
            drive.throttle = 0.0
            if i in (820, 910, 1000, 1090):
                drive.downshift()

        prev = drive.rpm
        rpm, load, drpm = drive.step(0.01)
        blk, state = model.render_block(rpm, load, drpm, car_id, state, prev_rpm=prev)
        blocks.append(blk[0].cpu().numpy())

    wav = np.concatenate(blocks, axis=0)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(wav, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    print(f"Rendered scripted streaming demo: {out_wav.resolve()}")


def run_live_interactive(model: AventadorDDSP, car_id: int, car_map: dict[str, str]) -> None:
    """Interactive terminal player (requires `pip install sounddevice`)."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Install `sounddevice` for live audio output:  pip install sounddevice")
        return
    import msvcrt

    drive = SimpleISRDrivetrain()
    state = model.init_stream_state(batch_size=1, device="cpu")
    cur_car = car_id
    running = True

    print(
        "\n=== AVENTADOR REAL-TIME CPU SYNTH ===\n"
        "  [W] Throttle ON/OFF (toggle) | [Space] Rev blip | [E] Upshift | [Q] Downshift\n"
        "  [0-3] Switch exhaust variant | [Esc] Quit\n"
        f"  Variants: {car_map}\n"
    )

    def callback(outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        nonlocal state
        prev = drive.rpm
        rpm, load, drpm = drive.step(frames / SAMPLE_RATE)
        blk, state = model.render_block(rpm, load, drpm, cur_car, state, prev_rpm=prev)
        outdata[:, 0] = np.clip(blk[0].cpu().numpy(), -1.0, 1.0)

    with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=HOP_LENGTH, callback=callback):
        while running:
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch == b"\x1b":
                    running = False
                elif ch in (b"w", b"W"):
                    drive.throttle = 0.0 if drive.throttle > 0.5 else 1.0
                elif ch == b" ":
                    drive.blip_timer = 0.16
                elif ch in (b"e", b"E"):
                    drive.upshift()
                elif ch in (b"q", b"Q"):
                    drive.downshift()
                elif ch in (b"0", b"1", b"2", b"3"):
                    cur_car = int(ch.decode())
            print(
                f"\rGear: {drive.gear} | RPM: {int(drive.rpm):4d} | Throttle: {int(drive.throttle*100):3d}% | "
                f"Car: {car_map.get(str(cur_car), cur_car):18s}",
                end="",
                flush=True,
            )
            time.sleep(0.04)
    print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark or play AventadorDDSP in real time on CPU.")
    parser.add_argument("--ckpt", type=Path, default=Path("models/ddsp_v1/aventador_ddsp_best.pt"))
    parser.add_argument("--car-id", type=int, default=0, help="0=svj_f1, 1=lp700, 2=s, 3=svj")
    parser.add_argument("--benchmark", action="store_true", help="Run single-core real-time CPU benchmark")
    parser.add_argument("--render-demo", type=Path, default=None, help="Render 12s scripted demo WAV")
    parser.add_argument("--live", action="store_true", help="Launch live interactive keyboard player")
    args = parser.parse_args()

    model, car_map = load_model(args.ckpt if args.ckpt.exists() else None)
    if args.benchmark:
        benchmark_realtime_cpu(model)
    if args.render_demo is not None:
        render_scripted_demo(model, args.car_id, args.render_demo)
    if args.live:
        run_live_interactive(model, args.car_id, car_map)
    if not (args.benchmark or args.render_demo or args.live):
        benchmark_realtime_cpu(model)


if __name__ == "__main__":
    main()
