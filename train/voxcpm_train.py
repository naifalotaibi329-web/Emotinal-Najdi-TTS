"""Task 2.3 side run: launch the official VoxCPM2 LoRA fine-tune on a 16 GB GPU.

  cd ~/najdi/voxcpm-src && python ~/najdi/train/voxcpm_train.py --config_path ~/najdi/train/voxcpm_lora.yaml

The upstream script (scripts/train_voxcpm_finetune.py) keeps the whole 2B model in float32 during training,
which runs out of memory on the RTX 4070 Ti SUPER even at batch 1. With LoRA the base weights are frozen, so
this launcher casts every frozen parameter to bfloat16 (as VoxCPM2 inference already does) and keeps the
trainable LoRA parameters in float32, then runs the upstream script unchanged. The audio VAE stays float32.
"""

import runpy
import sys
from pathlib import Path

import torch
from voxcpm.model import VoxCPM2Model

_from_local = VoxCPM2Model.from_local.__func__


def _from_local_bf16(cls, *args, **kwargs):
    model = _from_local(cls, *args, **kwargs)
    if kwargs.get("training") and kwargs.get("lora_config") is not None:
        n = 0
        for name, p in model.named_parameters():
            if not p.requires_grad and not name.startswith("audio_vae."):
                p.data = p.data.to(torch.bfloat16)
                n += p.numel()
        print(f"[voxcpm_train] frozen weights in bfloat16: {n / 1e9:.2f} B parameters", file=sys.stderr)
    return model


VoxCPM2Model.from_local = classmethod(_from_local_bf16)

script = Path.cwd() / "scripts" / "train_voxcpm_finetune.py"
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
