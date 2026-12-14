"""Shrink a Lightning checkpoint to its model weights for sharing.

Drops optimizer and scheduler state (needed only to resume training) and stores
floating-point weights as float16, cutting a 3-7 GB checkpoint to ~0.5 GB.

    python scripts_mac/export_weights.py run/best.ckpt run/model_fp16.safetensors
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def export(ckpt: Path, out: Path) -> int:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    weights = {
        k: (v.half() if v.is_floating_point() else v).contiguous()
        for k, v in state.items()
        if isinstance(v, torch.Tensor)
    }
    tmp = out.with_suffix(".tmp")
    save_file(weights, str(tmp))
    tmp.rename(out)
    return out.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ckpt", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(f"{a.out}: {export(a.ckpt, a.out) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
