"""Task 3.1: Habibi-TTS adapter (dialectal Arabic F5-TTS; see models/runner.py for the job protocol).

  uv venv models/habibi/.venv --python 3.11
  uv pip install --python models/habibi/.venv/bin/python -r models/habibi/requirements.txt

Habibi (SWivid/Habibi-TTS, code MIT) fine-tunes F5-TTS on dialectal Arabic. Options (eval config
"options"): model "Specialized" (one dialect, default) or "Unified" (all dialects, dialect id in the
text), dialect (default SAU, the Saudi model), nfe_step, cfg_strength, seed; ckpt / vocab load a
fine-tuned checkpoint (hf://user/repo/file or a local path) on the same architecture, e.g. 2.3's
hf://nsa01n/habibi-tts-najdi-synthetic/model_40290_ema.safetensors.
The SAU and Unified weights are CC-BY-NC-SA-4.0 ("restricted by SADA and Mixat"): research use only,
and they were trained on SADA, so they may have seen 0.4 held-out shows (not documented by Habibi).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from runner import main  # noqa: E402

SPECIALIZED_STEP = {"MSA": 200000, "SAU": 200000, "UAE": 100000, "ALG": 100000, "IRQ": 100000, "EGY": 100000}


def load(device, model="Specialized", dialect="SAU", nfe_step=32, cfg_strength=2.0, seed=0, ckpt=None, vocab=None):
    from importlib.resources import files

    from cached_path import cached_path
    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from habibi_tts.model.utils import dialect_id_map
    from hydra.utils import get_class
    from omegaconf import OmegaConf

    ckpt_override, vocab_file = ckpt, vocab
    if model == "Specialized":
        base = f"hf://SWivid/Habibi-TTS/Specialized/{dialect}"
        ckpt = f"{base}/model_{SPECIALIZED_STEP[dialect]}.safetensors"
    else:
        base, ckpt = "hf://SWivid/Habibi-TTS/Unified", "hf://SWivid/Habibi-TTS/Unified/model_200000.safetensors"
    if ckpt_override:  # a fine-tuned checkpoint (2.2 / 2.3): hf://user/repo/file or a local path
        ckpt = ckpt_override
    cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    vocoder_name = cfg.model.mel_spec.mel_spec_type
    ema = load_model(
        get_class(f"f5_tts.model.{cfg.model.backbone}"),
        cfg.model.arch,
        str(cached_path(ckpt)),
        mel_spec_type=vocoder_name,
        vocab_file=str(cached_path(vocab_file or f"{base}/vocab.txt")),
        device=device,
    )
    vocoder = load_vocoder(vocoder_name=vocoder_name, device=device)
    dialect_id = dialect_id_map[dialect] if model == "Unified" else None  # the specialized models need none
    return {"ema": ema, "vocoder": vocoder, "vocoder_name": vocoder_name, "dialect_id": dialect_id,
            "nfe_step": nfe_step, "cfg_strength": cfg_strength, "seed": seed, "device": device}  # fmt: skip


def synthesize(m, job):
    import torch
    from f5_tts.infer.utils_infer import preprocess_ref_audio_text
    from habibi_tts.infer.utils_infer import infer_process

    torch.manual_seed(m["seed"])
    ref_audio, ref_text = preprocess_ref_audio_text(job["ref_audio"], job["ref_text"], show_info=lambda *a: None)
    wav, sr, _ = infer_process(
        ref_audio,
        ref_text,
        job["text"],
        m["ema"],
        m["vocoder"],
        mel_spec_type=m["vocoder_name"],
        show_info=lambda *a: None,
        nfe_step=m["nfe_step"],
        cfg_strength=m["cfg_strength"],
        device=m["device"],
        dialect_id=m["dialect_id"],
    )
    return wav, sr


if __name__ == "__main__":
    main(load, synthesize)
