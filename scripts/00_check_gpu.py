"""
Step 0 -- confirm PyTorch can actually see and use the GPU.

    python scripts/00_check_gpu.py

Run this before committing to a long training job. The failure mode it exists
to catch is silent: PyTorch falls back to CPU without raising, so a run that
should take two hours quietly takes two days.

It also times a real forward/backward pass on the actual architecture and
extrapolates to the full two-model job, so you can decide on epochs and batch
size with a number rather than a guess.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    print("=" * 66)
    print(" GPU / CUDA CHECK")
    print("=" * 66)

    try:
        import torch
    except ImportError:
        raise SystemExit(
            "PyTorch is not installed in this environment.\n\n"
            "  CPU only :  pip install torch\n"
            "  With CUDA:  pip install torch --index-url "
            "https://download.pytorch.org/whl/cu128\n\n"
            "Pick the cu### tag matching your driver at "
            "https://pytorch.org/get-started/locally/"
        )

    import numpy as np

    print(f" torch           : {torch.__version__}")
    print(f" python          : {sys.version.split()[0]}")
    print(f" platform        : {sys.platform}")
    print(f" built with cuda : {torch.version.cuda or 'no (CPU-only build)'}")
    print(f" cudnn available : {torch.backends.cudnn.is_available()}")
    if torch.backends.cudnn.is_available():
        print(f" cudnn version   : {torch.backends.cudnn.version()}")

    available = torch.cuda.is_available()
    print(f" cuda available  : {available}")

    if available:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"   - cuda:{i}  {props.name}  "
                  f"{props.total_memory / 1024**3:.1f} GB  "
                  f"(compute {props.major}.{props.minor})")
    else:
        print("\n" + "!" * 66)
        print(" NO CUDA DEVICE -- training would run on CPU.")
        print("!" * 66)
        if torch.version.cuda is None:
            print(
                "\n This is a CPU-only PyTorch build. Reinstall with a CUDA wheel:\n"
                "   pip uninstall torch\n"
                "   pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
                " Check the right cu### tag for your driver at\n"
                "   https://pytorch.org/get-started/locally/"
            )
        else:
            print(
                "\n This IS a CUDA build but no device was found. Check:\n"
                "   - nvidia-smi runs and lists your GPU\n"
                "   - your driver is recent enough for this CUDA version\n"
                "   - you are not inside a container without --gpus"
            )
        print(
            "\n No NVIDIA card at all? Shrink the job instead:\n"
            "   python scripts/01_extract_features.py --step-size 128 --overwrite\n"
            "   python scripts/02_build_dataset.py --overwrite\n"
            "   python scripts/03_train_all.py --split repo --epochs 30 --patience 8"
        )

    # ---- cuDNN fused LSTM note ---------------------------------------------
    print("\n" + "-" * 66)
    print(" cuDNN LSTM kernel")
    print("-" * 66)
    print(
        " torch.nn.LSTM dispatches to the fused cuDNN kernel automatically on\n"
        " CUDA for float32 inputs. src/models/lstm.py uses plain nn.LSTM with\n"
        " dropout applied as separate nn.Dropout layers between them, which\n"
        " keeps that fast path available.\n"
        " (This is the main reason we use torch directly rather than Keras 3's\n"
        "  torch backend, whose LSTM only fuses on the TensorFlow backend.)"
    )

    # ---- timed pass on the real architecture --------------------------------
    from src.config import BATCH_SIZE, EPOCHS
    from src.models.lstm import (
        EXPECTED_TORCH_PARAMS, KERAS_REFERENCE_PARAMS, build_model,
        count_parameters, default_device, verify_architecture,
    )

    device = default_device()
    print("\n" + "-" * 66)
    print(f" Timed pass on the real architecture   (device: {device})")
    print("-" * 66)

    model = build_model(input_shape=(160, 1), device=device, summary=False)
    n_params = verify_architecture(model)
    print(f" parameters      : {n_params:,}  "
          f"(Keras reference {KERAS_REFERENCE_PARAMS:,} + redundant torch biases)")

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch = BATCH_SIZE
    x = torch.randn(batch, 160, 1, device=device)
    y = torch.randint(0, 2, (batch,), device=device)

    model.train()
    for _ in range(2):                                    # warm up / autotune
        optimizer.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_steps = 5
    t0 = time.perf_counter()
    for _ in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    per_step = dt / n_steps
    print(f" {n_steps} steps @ batch {batch}: {dt:.2f}s  ->  {per_step * 1000:.0f} ms/step")

    steps_full = int(np.ceil(624_640 / batch))
    epoch_s = per_step * steps_full
    total_h = epoch_s * EPOCHS * 2 / 3600
    print(f"\n Extrapolated to the full job "
          f"({steps_full:,} steps/epoch, {EPOCHS} epochs, 2 models):")
    print(f"   ~{epoch_s / 60:.1f} min/epoch     ~{total_h:.1f} h total")

    if total_h > 24:
        print("\n   Over a day. Options, roughly in order of what I'd try:")
        print("     --batch-size 1024      better GPU utilisation, ~linear win")
        print("     --epochs 40 --patience 8   the reference curves plateau early")
        print("     --amp                  mixed precision on CUDA")
        print("     re-extract with --step-size 128   ~8x less data")
    elif available:
        print("\n GPU check passed.")

    if not available:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
