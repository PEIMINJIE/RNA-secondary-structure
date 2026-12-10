#!/usr/bin/env bash
# 用法：GPU=0 PORT=8100 NAME=A bash env/verify/qw35_gen_bench.sh [额外 vllm serve 参数...]
# 默认参数与 verl 训练时传给 vLLM 的一致（max_num_seqs 256 / batched 8192 / MTP 3 / 前缀缓存 / util 0.9）。
# 给客户端加参数用 CLIENT_ARGS，例如 CLIENT_ARGS=--priority（server 侧再加 --scheduling-policy priority）。
set -u
export PATH=/root/venvs/qw4rl/bin:$PATH   # vLLM 启动时要用 venv 里的 ninja 编译 kernel
GPU=${GPU:-0}; PORT=${PORT:-8100}; NAME=${NAME:-A}; SECS=${SECS:-360}; N=${N:-768}
D=/root/logs/genbench; mkdir -p $D
SEQS=${SEQS:-256}; BT=${BT:-8192}; UTIL=${UTIL:-0.9}; MTP=${MTP:-3}
SPEC=(); [ "$MTP" != 0 ] && SPEC=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP}")
CUDA_VISIBLE_DEVICES=$GPU /root/venvs/qw4rl/bin/vllm serve /root/models/Qwen3.5-35B-A3B --served-model-name m --port $PORT \
  --dtype bfloat16 --max-model-len 262144 --max-num-seqs $SEQS --enable-chunked-prefill --max-num-batched-tokens $BT \
  --enable-prefix-caching --gpu-memory-utilization $UTIL --tensor-parallel-size 1 --seed 42 \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' "${SPEC[@]}" "$@" > $D/server_$NAME.log 2>&1 &
SP=$!
until curl -sf localhost:$PORT/health >/dev/null; do sleep 5; kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 $D/server_$NAME.log; exit 1; }; done
echo "[$NAME] server ready $(date)  SEQS=$SEQS BT=$BT UTIL=$UTIL MTP=$MTP $*"
/root/venvs/qw4rl/bin/python /root/RNA-secondary-structure/env/verify/qw35_gen_bench.py --port $PORT --n $N --seconds $SECS ${CLIENT_ARGS:-} 2>&1 | grep -v Warn
kill $SP; wait $SP 2>/dev/null
