#!/usr/bin/env bash
# Tasks 2.2 / 2.3: run one stage of the Habibi ladder on the GPU machine, in the background.
#
#   bash /workspace/najdi/train/vast_stage.sh overfit|small|full [manifest]
#   tail -f /workspace/runs/<stage>/train.log                   # follow it
#   bash /workspace/najdi/train/vast_stage.sh <stage> --check   # after training: samples in <run>/check/
#
# Prepares the stage's data once (prepare_data.py --stage), then trains with nohup, so a closed SSH
# session does not stop it; rerunning resumes from model_last.pt. Settings: train/base.yaml (its sha256,
# the settings fingerprint, is printed and saved with the run).
set -euo pipefail

STAGE="$1"
ARG2="${2:-}"
ROOT=/workspace
PY=$ROOT/venv/bin/python
CODE=$ROOT/najdi
RUN=$ROOT/runs/$STAGE
MANIFEST="$ROOT/data/najdi-synthetic-dr-mohammed/data/train/metadata.jsonl"
[ -n "$ARG2" ] && [ "$ARG2" != "--check" ] && MANIFEST="$ARG2"
cd $CODE

if [ "$ARG2" = "--check" ]; then
  for w in "--weights ema" "--weights model" "--ckpt base"; do
    $PY train/habibi_check.py --run $RUN $w --n 3 2>&1 | grep -E "^(train|dev)|->|Error|Traceback" || true
  done
  exit 0
fi

mkdir -p $RUN
FP=$(sha256sum train/base.yaml | cut -c1-16)
echo "stage $STAGE · settings fingerprint $FP · manifest $MANIFEST" | tee -a $RUN/train.log
if ! grep -q "\"stage\": \"$STAGE\"" $RUN/data/summary.json 2>/dev/null; then
  $PY train/prepare_data.py --manifest "$MANIFEST" --out $RUN --stage $STAGE | tee -a $RUN/train.log | tail -14
fi
nohup $PY train/habibi_finetune.py --run $RUN --stage $STAGE --workers 8 >> $RUN/train.log 2>&1 &
echo "training in the background (pid $!); follow: tail -f $RUN/train.log"
