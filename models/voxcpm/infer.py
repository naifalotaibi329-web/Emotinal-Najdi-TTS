"""Task 2.3 side run: VoxCPM2 adapter for the evaluation pipeline (see models/runner.py for the job protocol).

  uv venv models/voxcpm/.venv --python 3.11
  uv pip install --python models/voxcpm/.venv/bin/python torch==2.8.0 torchaudio==2.8.0 torchcodec \
      --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python models/voxcpm/.venv/bin/python voxcpm   # or -e <clone of OpenBMB/VoxCPM>

VoxCPM2 weights are Apache-2.0. Options: model (HF id or local folder, default openbmb/VoxCPM2), lora (folder
of a LoRA checkpoint from train/voxcpm_train.py, e.g. .../lora/latest), mode, cfg_value, timesteps, seed.
mode "reference" (default) clones from the reference audio alone, like XTTS, and ignores ref_text;
mode "continuation" also passes ref_text and continues the reference clip, like F5-TTS / Habibi.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402


def load(device, model="openbmb/VoxCPM2", lora=None, mode="reference", cfg_value=2.0, timesteps=10, seed=0):
    from voxcpm import VoxCPM

    if mode not in ("reference", "continuation"):
        raise ValueError(f"mode must be 'reference' or 'continuation', not {mode!r}")
    tts = VoxCPM.from_pretrained(model, load_denoiser=False, optimize=False, device=device, lora_weights_path=lora)
    return {"tts": tts, "mode": mode, "cfg_value": cfg_value, "timesteps": timesteps, "seed": seed}


def synthesize(m, job):
    kwargs = {"reference_wav_path": job["ref_audio"]}
    if m["mode"] == "continuation":
        kwargs.update(prompt_wav_path=job["ref_audio"], prompt_text=job["ref_text"])
    wav = m["tts"].generate(
        text=job["text"],
        cfg_value=m["cfg_value"],
        inference_timesteps=m["timesteps"],
        seed=m["seed"],
        **kwargs,
    )
    return wav, m["tts"].tts_model.sample_rate


if __name__ == "__main__":
    main(load, synthesize)
