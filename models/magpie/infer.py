"""Task 2.3 comparison: Magpie-TTS adapter (NVIDIA NeMo) for the evaluation pipeline (see models/runner.py).

  uv venv models/magpie/.venv --python 3.11
  uv pip install --python models/magpie/.venv/bin/python torch==2.8.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python models/magpie/.venv/bin/python "nemo_toolkit[tts]==3.0.0" kaldialign

Used for AhmedEladl/Magpie-TTS-Saudi-Arabic (CC-BY-NC-4.0), a fine-tune of nvidia/magpie_tts_multilingual_357m
on one Saudi female voice. Magpie has no zero-shot voice cloning (NVIDIA removed it), so this adapter ignores
the reference clip: the model always speaks in its own voice, and its speaker similarity is not comparable.
The card asks for NeMo 2.8.0rc0, which is not on PyPI; 3.0.0 works with the tokenizer mapping below.
Options: nemo (path or hf://repo/file of the .nemo), codec (same for the NanoCodec .nemo), language (card:
"ar-SA"), tokenizer (the checkpoint tokenizer for that language), use_cfg, seed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402

CODEC = "hf://nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps/nemo-nano-codec-22khz-1.89kbps-21.5fps.nemo"


def _fetch(path):
    if not path.startswith("hf://"):
        return path
    from huggingface_hub import hf_hub_download

    repo, _, name = path[len("hf://") :].partition("/")
    owner, _, name = name.partition("/")
    return hf_hub_download(repo_id=f"{repo}/{owner}", filename=name)


def load(device, nemo="hf://AhmedEladl/Magpie-TTS-Saudi-Arabic/Magpie-TTS-Saudi-Female.nemo", codec=CODEC,
         language="ar-SA", tokenizer="arabic_SA_chartokenizer", use_cfg=True, seed=0):  # fmt: skip
    from nemo.collections.tts.modules.magpietts_inference.utils import ModelLoadConfig, load_magpie_model
    from nemo.collections.tts.parts.utils import tts_dataset_utils

    # NeMo 3.0 (the card's 2.8.0rc0 is not on PyPI) has no "ar-SA" entry and silently falls back to the
    # English phoneme tokenizer; the checkpoint ships an arabic_SA_chartokenizer, so map the language to it.
    if tokenizer:
        tts_dataset_utils.LANGUAGE_TOKENIZER_MAP[language] = [tokenizer]
    model, _ = load_magpie_model(ModelLoadConfig(nemo_file=_fetch(nemo), codecmodel_path=_fetch(codec)))
    model.eval().to(device)
    return {"model": model, "language": language, "use_cfg": use_cfg, "seed": seed}


def synthesize(m, job):
    import torch

    torch.manual_seed(m["seed"])
    with torch.inference_mode():
        res = m["model"].do_tts(transcript=job["text"], language=m["language"], apply_TN=False, use_cfg=m["use_cfg"])
    audio = res[0].float().cpu().numpy()
    if audio.ndim == 2:
        audio = audio[0]
    if len(res) > 1 and res[1] is not None:  # trim batch padding to the reported length
        audio = audio[: int(res[1].reshape(-1)[0])]
    return audio, int(getattr(m["model"], "output_sample_rate", 22050))


if __name__ == "__main__":
    main(load, synthesize)
