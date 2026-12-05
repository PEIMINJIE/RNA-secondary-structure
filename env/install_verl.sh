#!/usr/bin/env bash
# 建 verl 环境：verl 0.9.1，组合照它官方镜像 third_party/verl/docker/Dockerfile.stable.vllm：
#   CUDA 13.0 + Python 3.12 + torch 2.11.0（cu130）+ vllm 0.24.0 + flash-attn 2.8.3
#   唯一不同：transformers 用 5.9.0（官方镜像是 5.3.0；这里按 verl 0.9.1 发布日解出来的，实测可用）。
# 为什么选 0.9.1：REPORT_agentic_rl.md §2 说 verl 要配套 vllm + ray，且得和 torch 2.11.0 对上版本；
#   0.9.1 是官方镜像用 torch 2.11 的版本。
# 为什么 torch 是 cu130 而不是 qw35 的 cu128：PyPI 上的 vllm 0.24.0 二进制链接的是 libcudart.so.13。
# verl 本身是可编辑安装的 third_party/verl（v0.9.1 源码），改那里的代码立即生效。
#
# 前置：uv；CUDA 13.x 的 nvcc（torch cu130 编扩展要求主版本 13；本机 /usr/local/cuda 就是 13.2）；
#      驱动要支持 CUDA 13.0。
# 用时：约 20 分钟，主要花在编译 flash-attn 和 causal-conv1d 上（两个并行编）。
set -euo pipefail
source "$(dirname "$0")/common.sh"
V=$VENV_ROOT/verl
[ -e "$V" ] && die "$V 已存在；要重建请先删掉它"
[ -x "$CUDA13_HOME/bin/nvcc" ] || die "找不到 $CUDA13_HOME/bin/nvcc；设 CUDA13_HOME 指向 CUDA 13.x"
"$CUDA13_HOME/bin/nvcc" --version | grep -q 'release 13\.' || die "$CUDA13_HOME 下的 nvcc 不是 13.x"
[ -f "$REPO_ROOT/third_party/verl/pyproject.toml" ] || die "缺 third_party/verl 源码"

uv venv --managed-python --python 3.12 "$V"   # 用 uv 自带的 Python（带头文件，编译扩展要用）
PY=$V/bin/python

# 1) 除了要现场编译的两个包，锁文件里的全部精确安装（torch 2.11.0 是 PyPI 默认的 cu130 版）
req=$(mktemp)
grep -vE '^(flash-attn|causal-conv1d)==' "$ENV_DIR/locks/verl.txt" > "$req"
uv pip install --python "$PY" -r "$req"
rm -f "$req"

# 2) flash-attn 2.8.3 和 causal-conv1d 1.7.0：都没有 torch 2.11 的预编译包，用 CUDA 13 并行现场编译
#    flash-attn 默认只编本机 GPU 的架构（H200 = 90），换卡就设 FLASH_ATTN_CUDA_ARCHS，比如 "90;100"
ARCH=${FLASH_ATTN_CUDA_ARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')}
LOGDIR=$(mktemp -d)
echo "编译 flash-attn（架构 $ARCH）和 causal-conv1d，日志在 $LOGDIR ..."
( export CUDA_HOME=$CUDA13_HOME PATH="$CUDA13_HOME/bin:$PATH" FLASH_ATTN_CUDA_ARCHS=$ARCH MAX_JOBS=${MAX_JOBS:-64} NVCC_THREADS=2 \
         FLASH_ATTENTION_FORCE_BUILD=TRUE   # 不去 GitHub 找预编译包，和官方 Dockerfile 一样直接编
  uv pip install --python "$PY" --no-build-isolation --no-cache flash-attn==2.8.3 ) > "$LOGDIR/flash_attn.log" 2>&1 &
p1=$!
( export CUDA_HOME=$CUDA13_HOME PATH="$CUDA13_HOME/bin:$PATH" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS_CONV:-24}
  uv pip install --python "$PY" --no-build-isolation --no-cache causal-conv1d==1.7.0 ) > "$LOGDIR/causal_conv1d.log" 2>&1 &
p2=$!
wait $p1 || die "flash-attn 编译失败，见 $LOGDIR/flash_attn.log"
wait $p2 || die "causal-conv1d 编译失败，见 $LOGDIR/causal_conv1d.log"

# 3) verl：可编辑安装仓库里的源码
uv pip install --python "$PY" --no-deps -e "$REPO_ROOT/third_party/verl"

# 4) 自检
"$PY" - <<'EOF'
import os, torch, transformers, vllm, verl, flash_attn, causal_conv1d, fla, tilelang, RNA
assert torch.__version__.startswith("2.11.0"), torch.__version__
print(f"✅ verl 就绪：verl {verl.__version__}（{os.path.dirname(verl.__file__)}）| vllm {vllm.__version__} "
      f"| torch {torch.__version__} | transformers {transformers.__version__} | flash_attn {flash_attn.__version__} "
      f"| fla {fla.__version__} | causal_conv1d {causal_conv1d.__version__} | tilelang {tilelang.__version__} "
      f"| ViennaRNA {RNA.__version__}")
EOF
echo "用之前必须先 source $V/bin/activate（flashinfer 运行时要调用 venv 里的 ninja）"
