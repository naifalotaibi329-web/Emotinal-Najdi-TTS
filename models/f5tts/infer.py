"""Task 3.1: F5-TTS adapter for the evaluation pipeline (see models/runner.py for the job protocol).

  uv venv models/f5tts/.venv --python 3.11
  uv pip install --python models/f5tts/.venv/bin/python -r models/f5tts/requirements.txt

Options (eval config "options"): model (default F5TTS_v1_Base), ckpt_file and vocab_file (for a
fine-tuned checkpoint from 2.2 / 2.3), nfe_step, cfg_strength, seed.
The pretrained weights are CC-BY-NC (docs/architecture.md, section 3.3): research use only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402


def load(device, model="F5TTS_v1_Base", ckpt_file="", vocab_file="", nfe_step=32, cfg_strength=2.0, seed=0):
    from f5_tts.api import F5TTS

    tts = F5TTS(model=model, ckpt_file=ckpt_file, vocab_file=vocab_file, device=device)
    return {"tts": tts, "nfe_step": nfe_step, "cfg_strength": cfg_strength, "seed": seed}


def synthesize(m, job):
    wav, sr, _ = m["tts"].infer(
        ref_file=job["ref_audio"],
        ref_text=job["ref_text"],
        gen_text=job["text"],
        nfe_step=m["nfe_step"],
        cfg_strength=m["cfg_strength"],
        seed=m["seed"],
        show_info=lambda *a, **k: None,
    )
    return wav, sr


if __name__ == "__main__":
    main(load, synthesize)
