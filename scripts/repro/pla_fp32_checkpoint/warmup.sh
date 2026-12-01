#!/usr/bin/env bash
set -euo pipefail
ROOT=${PLA_REPRO_RUN_ROOT:-$(cd "$(dirname "$0")" && pwd)}
PYTHON=${VLLM_PYTHON:-/o-work/lzs/GLM-5.3-Flash/1107/c219/vllm_venv/bin/python}
ROUTER_URL=${PLA_ROUTER_URL:-http://127.0.0.1:18888}
TOKENIZER=/bmcp_lvm_fs/cusa/models/PTG/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken
if [[ ! -f "$TOKENIZER/config.json" ]]; then
  TOKENIZER=/f-model/GLM-5.3-Flash-Quant-W-FP8-PerChannel-A-FP8-PerToken
fi
mkdir -p "$ROOT/warmup"
cd "$ROOT/warmup"
export CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE='1'
export PYTHONUNBUFFERED='1'
unset PYTHONPATH
"$PYTHON" "$ROOT/bench_fixed.py" bench serve \
  --backend openai-chat \
  --model GLM-5.3-Flash \
  --tokenizer "$TOKENIZER" \
  --trust-remote-code \
  --endpoint /v1/chat/completions \
  --base-url "$ROUTER_URL" \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --request-rate 8 --num-prompts 20 \
  --ignore-eos --temperature 1 --seed 10801 \
  --extra-body '{"cache_salt":"warmup"}' \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 17408 \
  --prefix-repetition-suffix-len 3072 \
  --prefix-repetition-output-len 200 \
  --prefix-repetition-num-prefixes 20 \
  2>&1 | tee "$ROOT/warmup/output.log"
