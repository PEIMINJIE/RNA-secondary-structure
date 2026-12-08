#!/usr/bin/env bash
# 在 2×H200 上起两个 vLLM 实例（每卡一个，TP=1，数据并行），给 gen_agentic.py 用。
#   GPU0 → :8100   GPU1 → :8101（8001 在本机被 nginx 占用，所以从 8100 起）
# Qwen4-35B-A3B BF16 约 70 GB 权重，单卡 141 GB 放得下，剩下给 KV cache。
# Qwen4 需要 vLLM ≥ 0.36（目前只有 nightly），工具/思考解析器都用 qwen4。
#
# 用法: bash agentic_rl/sft_gen/serve_vllm.sh        # 后台起，日志在 $LOG_DIR
#       pkill -f "[b]in/vllm serve"                  # 停（[b] 防止 pkill 匹配到执行它的 shell 自己）
set -euo pipefail
VENV=${VENV:-/root/venvs/gen}
MODEL=${MODEL:-/root/models/Qwen4-35B-A3B}
NAME=${NAME:-qwen4-35b-a3b}
LOG_DIR=${LOG_DIR:-/root/logs}
MAX_LEN=${MAX_LEN:-16384}      # prompt ≤2048 + response ≤8192（教师 tokenizer 下略有出入），留余量
NGPU=${NGPU:-2}
BASE_PORT=${BASE_PORT:-8100}
mkdir -p "$LOG_DIR"
for g in $(seq 0 $((NGPU - 1))); do
  port=$((BASE_PORT + g))
  CUDA_VISIBLE_DEVICES=$g nohup "$VENV/bin/vllm" serve "$MODEL" \
    --served-model-name "$NAME" \
    --port "$port" \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    > "$LOG_DIR/vllm_gpu$g.log" 2>&1 &
  echo "GPU$g → :$port  (pid $!, log $LOG_DIR/vllm_gpu$g.log)"
done
echo "等就绪: until curl -sf localhost:8100/health && curl -sf localhost:8101/health; do sleep 10; done"
