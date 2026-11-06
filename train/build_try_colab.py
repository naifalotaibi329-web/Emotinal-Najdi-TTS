"""Builds train/habibi_try.ipynb: a Colab notebook to try the fine-tuned Habibi model on any phrases.

  najdi-classifier/.venv/bin/python train/build_try_colab.py train/habibi_try.ipynb    # any Python with nbformat

The notebook loads the 2.3 model from the private Hugging Face repo nsa01n/habibi-tts-najdi-synthetic
(the member logs in with their own token in the notebook), optionally the untrained Habibi SAU for
comparison, and speaks one phrase or a list of phrases with a reference clip (a Dr. Mohammed training
clip by default, or an uploaded one). Inference settings default to the ones used for the 2.3 checks.
"""

import shutil
import subprocess
import sys

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Try the Najdi Habibi model (task 2.3)

Speaks your phrases with **Habibi-TTS SAU fine-tuned on the Dr. Mohammed synthetic Najdi set**
(28.43 h, update 40,290, EMA weights; private repo `nsa01n/habibi-tts-najdi-synthetic`). Optionally the
**untrained Habibi SAU** speaks the same phrase, so you can hear what the fine-tune changed.

**Steps:** 1 install → 2 log in → 3 load the models → 4 reference voice → 5 one phrase → 6 a list of
phrases → 7 download the audio.

**Runtime:** any GPU works (a T4 is enough): *Runtime → Change runtime type → T4 GPU*.

**Tips**
- Write numbers as words (خمسة وتسعين, not ٩٥): the model reads characters, not digits.
- The text has no diacritics in training, so the model guesses words like ميت; add a shadda (ميّت) to
  hear whether it helps.
- Model license: CC BY-NC-SA 4.0 (inherited from Habibi-TTS): research and non-commercial use only.
""")

md(r"""
## 1. Install

Run this first in a **fresh session**. If you already ran other cells (or see an import error later),
use *Runtime → Restart session*, then run this cell again and continue.
""")
code(r"""
# same versions as the training machine; torchvision must match torch (Colab's own is built for a newer
# torch: "operator torchvision::nms does not exist"); habibi-tts without its old pins (they break pyarrow)
!pip install -q "torch==2.8.*" "torchaudio==2.8.*" "torchvision==0.23.*" "f5-tts==1.1.22" "datasets==5.1.0" \
  "huggingface-hub==1.33.0" "transformers==5.20.2" "accelerate==1.15.0"
!pip install -q --no-deps "habibi-tts==0.1.1"
import torch

print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
""")

md(r"""
## 2. Log in to Hugging Face

The model and the reference clip are in private repos. Paste **your own** token (read access) in the box
below. Or store it once as a Colab secret named `HF_TOKEN` (key icon on the left) and skip this cell.
""")
code(r"""
from huggingface_hub import notebook_login

notebook_login()
""")

md("## 3. Load the models")
code(r"""
from importlib.resources import files

from cached_path import cached_path
from f5_tts.infer.utils_infer import load_model, load_vocoder
from f5_tts.model import DiT
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

COMPARE_BASE = True  # @param {type:"boolean"}

device = "cuda" if torch.cuda.is_available() else "cpu"
REPO = "nsa01n/habibi-tts-najdi-synthetic"
arch = OmegaConf.to_container(OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml"))).model.arch)
vocab = hf_hub_download(REPO, "vocab.txt")  # = Habibi SAU's vocab, unchanged


def load(ckpt):
    return load_model(DiT, arch, ckpt, mel_spec_type="vocos", vocab_file=vocab, device=device)


models = {"fine-tuned": load(hf_hub_download(REPO, "model_40290_ema.safetensors"))}
if COMPARE_BASE:
    models["untrained Habibi"] = load(
        str(cached_path("hf://SWivid/Habibi-TTS/Specialized/SAU/model_200000.safetensors"))
    )
vocoder = load_vocoder(vocoder_name="vocos", device=device)
print("loaded:", ", ".join(models))
""")

md(r"""
## 4. Reference voice

The model continues the voice of a short reference clip (3-10 s) whose exact transcript you give.
`dataset` uses drm_000001, the clip used in all 2.3 checks. `upload` asks for a WAV file; then type
its transcript in `REF_TEXT`.
""")
code(r"""
from f5_tts.infer.utils_infer import preprocess_ref_audio_text
from IPython.display import Audio, display

REF_SOURCE = "dataset"  # @param ["dataset", "upload"]
REF_TEXT = "أبوي يصحى قبل الفجر ويشغل الدلة قبل لا يصحى أحد"  # @param {type:"string"}

if REF_SOURCE == "dataset":
    ref_path = hf_hub_download(
        "nsa01n/najdi-synthetic-dr-mohammed", "data/train/000/drm_000001.wav", repo_type="dataset"
    )
    REF_TEXT = "أبوي يصحى قبل الفجر ويشغل الدلة قبل لا يصحى أحد"
else:
    from google.colab import files as colab_files

    ref_path = next(iter(colab_files.upload()))
# trims the clip to < 12 s and ends the transcript with ". " (F5's rule, so the new text starts cleanly)
ref_audio, ref_text = preprocess_ref_audio_text(ref_path, REF_TEXT, show_info=lambda *a: None)
print("reference:", ref_text)
display(Audio(ref_audio))
""")

md(r"""
## 5. One phrase

Change `TEXT` and run the cell again. Settings: `NFE` = generation steps (32 as in the checks; 64 can
sound cleaner, slower), `SPEED` < 1 speaks slower, `SEED` changes the take.
""")
code(r"""
import os
import re

import soundfile as sf
from habibi_tts.infer.utils_infer import infer_process

TEXT = "قعد أبوهم يرقص معهم في الصالة والكل ميت ضحك"  # @param {type:"string"}
NFE = 32  # @param {type:"slider", min:16, max:64, step:8}
SPEED = 1.0  # @param {type:"slider", min:0.7, max:1.3, step:0.05}
SEED = 7  # @param {type:"integer"}

os.makedirs("/content/outputs", exist_ok=True)


def say(text, name="phrase"):
    # speak text with every loaded model; play and save each take
    for label, model in models.items():
        torch.manual_seed(SEED)
        wav, sr, _ = infer_process(
            ref_audio,
            ref_text,
            text,
            model,
            vocoder,
            mel_spec_type="vocos",
            show_info=lambda *a: None,
            nfe_step=NFE,
            speed=SPEED,
            device=device,
        )
        path = f"/content/outputs/{name}_{re.sub(r'[^a-z]+', '-', label.lower())}.wav"
        sf.write(path, wav, sr)
        print(f"{label}  ({len(wav) / sr:.1f} s)  -> {path}")
        display(Audio(wav, rate=sr))


print(TEXT)
say(TEXT)
""")

md(r"""
## 6. A list of phrases

One phrase per line. Edit freely; lines starting with `#` are skipped.
""")
code(r"""
PHRASES = '''
وش أخبارك؟ والله إني مشتاق لك من زمان
قعد أبوهم يرقص معهم في الصالة والكل ميت ضحك
قعد أبوهم يرقص معهم في الصالة والكل ميّت ضحك
ترى الدوام بكرة يبدأ الساعة سبع، لا تتأخر
يا شيخ خلنا نطلع البر نهاية الأسبوع ونشب النار ونسوي قهوة
الجو اليوم حار مرة، أحس إني بذوب
السعر مكتوب خمسة وتسعين ريال، بس عند الكاشير طلع أكثر
يا الله! ما توقعت إنك بتجي اليوم، فرحتني والله
# MSA, to hear how it handles formal Arabic
يسرنا أن نرحب بكم في هذا اللقاء، ونتمنى لكم وقتا ممتعا
'''

lines = [x.strip() for x in PHRASES.strip().splitlines() if x.strip() and not x.strip().startswith("#")]
for n, text in enumerate(lines, 1):
    print(f"\n{n}. {text}")
    say(text, name=f"{n:02d}")
""")

md("## 7. Download all audio")
code(r"""
import shutil

from google.colab import files as colab_files

shutil.make_archive("/content/najdi_tts_outputs", "zip", "/content/outputs")
colab_files.download("/content/najdi_tts_outputs.zip")
""")

nb = nbf.v4.new_notebook()
for i, cell in enumerate(cells):
    cell.id = f"cell-{i:02d}"  # stable ids, so a rebuild without changes gives the same file
nb.cells = cells
nb.metadata = {
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, sys.argv[1])
# the repo's code style (ruff.toml)
ruff = ["ruff"] if shutil.which("ruff") else ["uvx", "ruff"]
subprocess.run([*ruff, "format", "--quiet", sys.argv[1]], check=True)
print("wrote", sys.argv[1], len(cells), "cells")
