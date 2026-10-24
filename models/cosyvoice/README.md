# models/cosyvoice: CosyVoice adapter (task 3.1)

CosyVoice is installed from its GitHub repo, not PyPI. Its dependencies target Linux with CUDA, so set
it up on the GPU machine (vast.ai), not on a Mac:

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git ~/CosyVoice
uv venv models/cosyvoice/.venv --python 3.10
uv pip install --python models/cosyvoice/.venv/bin/python -r ~/CosyVoice/requirements.txt
models/cosyvoice/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('FunAudioLLM/CosyVoice2-0.5B', local_dir='$HOME/CosyVoice/pretrained_models/CosyVoice2-0.5B')"
```

The adapter uses zero-shot mode (reference audio + its transcript). Arabic support and the weights'
license are not checked yet; record both in the 3.1 worklog and in 0.5 before 2.1.
