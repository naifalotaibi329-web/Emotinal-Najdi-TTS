#!/usr/bin/env bash
# Tasks 2.2 / 2.3: one-time setup of a rented GPU machine (vast.ai) for the Habibi fine-tune.
#
#   From the Mac:  scp -P <port> -r train root@<host>:/workspace/najdi/
#   On the GPU:    huggingface-cli login            # yourself: a token with read access to the dataset
#                  bash /workspace/najdi/train/vast_setup.sh [dataset]
#
# Installs uv + a Python 3.11 venv (/workspace/venv) with the same pins as models/habibi (torch 2.8,
# f5-tts 1.1.22, habibi-tts 0.1.1 without its old pins), downloads the dataset to /workspace/data, and
# caches the Habibi SAU checkpoint. Safe to rerun. Never prints the Hugging Face token.
set -euo pipefail

DATASET="${1:-nsa01n/najdi-synthetic-dr-mohammed}"
ROOT=/workspace
VENV=$ROOT/venv
DATA=$ROOT/data/$(basename "$DATASET")

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h $ROOT | tail -1

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x $VENV/bin/python ] || uv venv $VENV --python 3.11
uv pip install --python $VENV/bin/python -q "torch==2.8.*" "torchaudio==2.8.*" "f5-tts==1.1.22" tensorboard pyyaml
uv pip install --python $VENV/bin/python -q --no-deps "habibi-tts==0.1.1"
$VENV/bin/python -c "import torch, f5_tts, habibi_tts; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

$VENV/bin/python - "$DATASET" "$DATA" <<'EOF'
import sys
from cached_path import cached_path
from huggingface_hub import snapshot_download
import yaml

repo, out = sys.argv[1], sys.argv[2]
snapshot_download(repo, repo_type="dataset", local_dir=out, max_workers=16)  # uses the huggingface-cli login
cfg = yaml.safe_load(open("/workspace/najdi/train/base.yaml"))
for uri in (cfg["habibi"]["init"], cfg["habibi"]["vocab"]):
    print("cached", cached_path(uri))
EOF
du -sh "$DATA"
echo "setup done: venv $VENV, data $DATA"
