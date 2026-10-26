# models/cosyvoice: CosyVoice adapter (task 3.1)

CosyVoice is installed from its GitHub repo, not PyPI. Its dependencies target Linux with CUDA, so set
it up on the GPU machine (vast.ai), not on a Mac. Tested on 2026-10-26 on a vast.ai RTX 4090 (CUDA
driver 580), CosyVoice commit `074ca6d`, torch 2.3.1+cu121:

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /workspace/CosyVoice
uv venv cv-venv --python 3.10
# openai-whisper (a CosyVoice dependency) needs pkg_resources, removed in setuptools 81
uv pip install --python cv-venv/bin/python "setuptools<81" wheel
uv pip install --python cv-venv/bin/python --no-build-isolation openai-whisper==20231117
# the requirements add a second package index (onnxruntime-cuda); let uv pick versions from both
uv pip install --python cv-venv/bin/python --index-strategy unsafe-best-match -r /workspace/CosyVoice/requirements.txt
cv-venv/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('FunAudioLLM/CosyVoice2-0.5B', local_dir='/workspace/CosyVoice/pretrained_models/CosyVoice2-0.5B')"
```

Run on the GPU machine with a copy of `models/runner.py`, `models/cosyvoice/infer.py`, the reference
clips and a `jobs.jsonl` whose paths point there (made by `eval/run.py --stage synth --systems cosyvoice`,
then rewritten), then copy `wavs/` and `synth_log.jsonl` back to `outputs/eval/<config>/cosyvoice/` and
score locally with `eval/run.py --stage score --systems cosyvoice`:

```bash
cv-venv/bin/python models/cosyvoice/infer.py --jobs jobs.jsonl --log synth_log.jsonl --device cuda \
  --options '{"repo": "/workspace/CosyVoice", "seed": 0}'
```

The adapter uses zero-shot mode (reference audio path + its transcript) and turns CosyVoice's text
normalizer off (`text_frontend: false`), since it only handles Chinese and English.

**Arabic is not supported.** CosyVoice2 was trained on Chinese, English, Japanese, Korean and Chinese
dialects; Fun-CosyVoice3 lists 9 languages (zh, en, ja, ko, de, es, fr, it, ru), also without Arabic. On
the smoke set CosyVoice2 produces fluent-sounding babble (CER/item 0.91; see `docs/worklog/3.1.md`).
The weights' license is not checked yet (0.5).
