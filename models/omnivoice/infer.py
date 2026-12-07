"""Task 2.3 comparison: OmniVoice adapter for the evaluation pipeline (see models/runner.py for the job protocol).

  uv venv models/omnivoice/.venv --python 3.11
  uv pip install --python models/omnivoice/.venv/bin/python torch==2.8.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python models/omnivoice/.venv/bin/python omnivoice

Used for mobarmg/OmniVoice-Najdi, a public full fine-tune of k2-fsa/OmniVoice on ~85 h of one Najdi podcast
speaker (CC-BY-NC-4.0; the audio tokenizer is under the Boson Higgs Audio 2 Community License).
Options: model (HF id or local folder), language (the card says always "ars"), num_step and guidance_scale
(card: 12 and 0.5), seed. Clones from the reference clip and its transcript.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402


def load(device, model="mobarmg/OmniVoice-Najdi", language="ars", num_step=12, guidance_scale=0.5, seed=0):
    import torch
    from omnivoice import OmniVoice, OmniVoiceGenerationConfig

    dtype = torch.float32 if device == "cpu" else torch.float16
    tts = OmniVoice.from_pretrained(model, device_map=device, dtype=dtype)
    cfg = OmniVoiceGenerationConfig(num_step=num_step, guidance_scale=guidance_scale)
    return {"tts": tts, "cfg": cfg, "language": language, "seed": seed}


def synthesize(m, job):
    import torch

    torch.manual_seed(m["seed"])
    prompt = m["tts"].create_voice_clone_prompt(ref_audio=job["ref_audio"], ref_text=job["ref_text"])
    audio = m["tts"].generate(
        text=job["text"], language=m["language"], voice_clone_prompt=prompt, generation_config=m["cfg"]
    )
    wav = audio[0]
    if hasattr(wav, "cpu"):
        wav = wav.float().cpu().numpy()
    return wav, 24000


if __name__ == "__main__":
    main(load, synthesize)
