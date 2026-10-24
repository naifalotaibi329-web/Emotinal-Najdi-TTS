"""Task 3.1: CosyVoice adapter for the evaluation pipeline (see models/runner.py for the job protocol).

CosyVoice is not on PyPI. Setup (Linux + CUDA recommended; see models/cosyvoice/README.md):
  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git ~/CosyVoice
  uv venv models/cosyvoice/.venv --python 3.10
  uv pip install --python models/cosyvoice/.venv/bin/python -r ~/CosyVoice/requirements.txt
  # download a model, e.g. FunAudioLLM/CosyVoice2-0.5B, to ~/CosyVoice/pretrained_models/
Options: repo (path to the clone, default ~/CosyVoice), model_dir (default
<repo>/pretrained_models/CosyVoice2-0.5B), seed. Uses zero-shot mode: reference audio + its text.
License of the weights is not checked yet (decision 1 in docs/architecture.md).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402


def load(device, repo="~/CosyVoice", model_dir=None, seed=0):
    repo = Path(repo).expanduser()
    sys.path[:0] = [str(repo), str(repo / "third_party" / "Matcha-TTS")]
    import torch
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.file_utils import load_wav

    torch.manual_seed(seed)
    model = CosyVoice2(str(model_dir or repo / "pretrained_models" / "CosyVoice2-0.5B"))
    return {"model": model, "load_wav": load_wav, "torch": torch}


def synthesize(m, job):
    prompt = m["load_wav"](job["ref_audio"], 16000)
    chunks = [out["tts_speech"] for out in
              m["model"].inference_zero_shot(job["text"], job["ref_text"], prompt, stream=False)]
    return m["torch"].cat(chunks, dim=1).numpy(), m["model"].sample_rate


if __name__ == "__main__":
    main(load, synthesize)
