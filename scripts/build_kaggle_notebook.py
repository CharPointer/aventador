"""Generate self-contained aventador_ddsp_kaggle.ipynb from synth/model.py and train_ddsp_kaggle.py."""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def main() -> None:
    model_src = Path("synth/model.py").read_text(encoding="utf-8")
    train_src = Path("train_ddsp_kaggle.py").read_text(encoding="utf-8")
    train_src_nb = train_src.replace(
        "from synth.model import AventadorDDSP, HOP_LENGTH, MultiResolutionSTFTLoss, SAMPLE_RATE",
        "# Using AventadorDDSP, HOP_LENGTH, MultiResolutionSTFTLoss, SAMPLE_RATE defined in Cell 2",
    )
    # Remove CLI main() guard inside notebook cell
    if 'if __name__ == "__main__":' in train_src_nb:
        train_src_nb = train_src_nb.split('if __name__ == "__main__":')[0].rstrip() + "\n"

    nb = {
        "cells": [
            md_cell(
                "# Aventador V12 Real-Time Engine Synth (DDSP + Causal Waveshaper)\n"
                "## Quick Kaggle Setup\n"
                "1. Upload `data/kaggle_bundle/` as a **Kaggle Dataset** (e.g. `aventador-ddsp-bundle`) and attach it to this notebook.\n"
                "2. In the right sidebar under **Accelerator**, select **GPU T4 x2** (or **P100**).\n"
                "3. Click **Run All** — trains in ~6–10 minutes on GPU and renders **Real vs. AI Aventador** audio players inline.\n"
                "4. Download `/kaggle/working/ddsp_v1/aventador_ddsp_best.pt` (< 1.5 MB) to run live in real time on your laptop CPU via:\n"
                "   ```bash\n"
                "   python play_realtime.py --ckpt aventador_ddsp_best.pt --live\n"
                "   ```"
            ),
            code_cell(
                "import torch, soundfile\n"
                'print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())\n'
                "if torch.cuda.is_available():\n"
                '    print("GPU:", torch.cuda.get_device_name(0))\n'
            ),
            md_cell("## 1. Model & Multi-Resolution STFT Loss (`AventadorDDSP`)"),
            code_cell(model_src),
            md_cell("## 2. Dataset Loader, Trainer & A/B Audio Exporter"),
            code_cell(train_src_nb),
            md_cell("## 3. Train on Kaggle GPU (~60 epochs, ~6–10 min on T4/P100)"),
            code_cell(
                "bundle_dir = _find_bundle_dir(None)\n"
                'out_dir = Path("/kaggle/working/ddsp_v1") if Path("/kaggle/working").exists() else Path("models/ddsp_v1")\n'
                "best_ckpt = train(\n"
                "    bundle_dir=bundle_dir,\n"
                "    out_dir=out_dir,\n"
                "    epochs=60,\n"
                "    batch_size=8,\n"
                "    steps_per_epoch=640,\n"
                "    chunk_frames=200,\n"
                "    lr=2e-3,\n"
                "    shaper_channels=16,\n"
                ")\n"
                'print("Checkpoint saved:", best_ckpt, f"({best_ckpt.stat().st_size / 1024:.1f} KB)")\n'
            ),
            md_cell("## 4. Inline A/B Listening Test (Real vs. AI Aventador) & Spectrograms"),
            code_cell(
                "from IPython.display import Audio, Image, display\n"
                'display(Image(filename=str(out_dir / "val_comparison_spectrogram.png")))\n'
                "for label, fname in [\n"
                '    ("1. REAL Held-Out Aventador SVJ (42YbTTK7ESc)", "val_real.wav"),\n'
                '    ("2. AI Synthesized (Matched SVJ Stock, car_id=3)", "val_ai_matched.wav"),\n'
                '    ("3. AI Style-Transferred (SVJ F1 Straight-Pipe, car_id=0)", "val_ai_f1_exhaust.wav"),\n'
                '    ("4. Pure Synthetic Scripted Rev + ISR Upshift + Downshift (F1 Exhaust)", "synthetic_test_f1.wav"),\n'
                "]:\n"
                "    print(label)\n"
                "    display(Audio(filename=str(out_dir / fname)))\n"
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out = Path("aventador_ddsp_kaggle.ipynb")
    out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {out.resolve()} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
