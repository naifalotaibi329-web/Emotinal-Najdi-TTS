"""Task 3.1: XTTS-v2 adapter for the evaluation pipeline (see models/runner.py for the job protocol).

  uv venv models/xtts/.venv --python 3.11
  uv pip install --python models/xtts/.venv/bin/python -r models/xtts/requirements.txt

XTTS-v2 weights are under the Coqui Public Model License (non-commercial). The library asks you to
accept it: read https://coqui.ai/cpml and set COQUI_TOS_AGREED=1 yourself; this script never does.
Options: model (default tts_models/multilingual/multi-dataset/xtts_v2), language (default "ar"),
model_path and config_path (for a fine-tuned checkpoint), temperature, seed.
XTTS ignores ref_text; it only uses the reference audio.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402


def load(device, model="tts_models/multilingual/multi-dataset/xtts_v2", language="ar",
         model_path=None, config_path=None, temperature=0.75, seed=0):
    import torch
    from TTS.api import TTS

    torch.manual_seed(seed)
    if model_path:
        tts = TTS(model_path=model_path, config_path=config_path)
    else:
        tts = TTS(model)
    tts.to(device)
    return {"tts": tts, "language": language, "temperature": temperature}


def synthesize(m, job):
    tts = m["tts"]
    wav = tts.tts(text=job["text"], speaker_wav=job["ref_audio"], language=m["language"],
                  temperature=m["temperature"])
    return wav, tts.synthesizer.output_sample_rate


if __name__ == "__main__":
    main(load, synthesize)
