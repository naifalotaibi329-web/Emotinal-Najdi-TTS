# models/habibi: Habibi-TTS adapter (task 3.1)

Habibi ([SWivid/Habibi-TTS](https://github.com/SWivid/Habibi-TTS), code MIT) fine-tunes F5-TTS on
dialectal Arabic. The adapter uses the **Saudi specialized model** (`Specialized/SAU/model_200000`) by
default; options `model` (Specialized | Unified), `dialect`, `nfe_step`, `cfg_strength`, `seed`.

```bash
uv venv models/habibi/.venv --python 3.11
uv pip freeze --python models/f5tts/.venv/bin/python > /tmp/f5.txt     # the working F5-TTS environment
uv pip install --python models/habibi/.venv/bin/python -r /tmp/f5.txt
uv pip install --python models/habibi/.venv/bin/python --no-deps habibi-tts
```

`habibi-tts` resolves an old `datasets` (2.14) that breaks with current pyarrow, and newer `datasets`
pull a `huggingface-hub` the F5 `transformers` rejects; reusing the F5-TTS environment and adding
`habibi-tts --no-deps` avoids both (it only needs f5-tts and its dependencies).

**License and leakage:** the SAU and Unified weights are CC-BY-NC-SA-4.0 ("restricted by SADA and
Mixat"): research use only. They were trained on SADA, and Habibi does not say which shows, so they may
have seen 0.4 held-out shows; report this with any Habibi result.
