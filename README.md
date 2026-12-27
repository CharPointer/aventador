# Aventador V12 Real-Time AI Engine Sound Generator

Real-time Lamborghini Aventador 6.5L V12 engine synthesizer powered by **DDSP (3rd + 6th order V12 harmonic bank + filtered noise) + a lightweight causal neural waveshaper + per-car learnable exhaust resonance FIR**. Runs in real time on a single laptop CPU core (~2.9 ms / 10 ms block at 48 kHz on a Ryzen 7 5700U).

## Project Layout
* `pipeline/` — YouTube ingest (`yt-dlp` + `ffmpeg`), visual tachometer needle extraction & A/V lag sync (`tach_extract.py`), audio analysis (`analyze.py`), HTML inspection reports (`report.py`), and Kaggle dataset packaging (`prepare_ddsp_dataset.py`).
* `synth/model.py` — `AventadorDDSP` model (batch GPU training + click-free 10 ms CPU streaming) and 6-scale pre-emphasized `MultiResolutionSTFTLoss`.
* `train_ddsp_kaggle.py` & `aventador_ddsp_kaggle.ipynb` — Kaggle GPU training script & self-contained notebook with inline Real vs. AI listening checks.
* `play_realtime.py` — Single-core CPU streaming benchmark, scripted WAV renderer, and interactive 7-speed ISR keyboard player.
* `tach_seed.json` & `tach_calibrations.json` — Verified AutoTopNL / sport auto tachometer-overlay manifest and calibrated arc anchor points.

## Training on Kaggle GPU
1. Upload `data/kaggle_bundle/` as a private **Kaggle Dataset** (e.g. `aventador-ddsp-bundle`) and attach it to a GPU notebook (`T4 x2` or `P100`).
2. In a Kaggle code cell, clone this repo and train:
   ```python
   !git clone https://github.com/<your-username>/aventador.git
   %cd aventador
   !python train_ddsp_kaggle.py --out-dir /kaggle/working/ddsp_v1
   ```
3. Listen to `/kaggle/working/ddsp_v1/val_real.wav` vs. `val_ai_matched.wav` / `val_ai_f1_exhaust.wav` / `synthetic_test_f1.wav`, then download `aventador_ddsp_best.pt` (~620 KB) to `models/ddsp_v1/`.

## Running Locally in Real Time (CPU)
```powershell
pip install sounddevice
python play_realtime.py --ckpt models/ddsp_v1/aventador_ddsp_best.pt --live
```
* `W` toggle throttle | `Space` rev blip | `E` upshift | `Q` downshift | `0`–`3` switch exhaust variant (`svj_f1_exhaust`, `lp700_stock`, `aventador_s_stock`, `svj_stock`).
