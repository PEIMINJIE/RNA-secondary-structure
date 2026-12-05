#!/usr/bin/env bash
# 建 qw35：模型侧环境（tokenizer / 模板 / SFT / 自写的 Dr.GRPO），对应原作者的 /path/to/venvs/qw35。
# 原作者是在 conda 环境 rnad_lm 上叠一层 venv（--system-site-packages）；这里平铺成一个 venv，包版本一致：
#   torch 2.11.0+cu128、transformers 5.24.1、fla 0.6.0、causal-conv1d 1.7.0、ViennaRNA 2.7.0
#   （ViennaRNA 2.7.0 是从 rnad_lm 继承来的，仓库的 RL 脚本会用 RNA_ALLOW_VERSION 放行它）
# 比原作者多一个 tilelang 0.1.15：Hopper（H100/H200）上没有它，fla 的反向会直接报错拒跑
# （Triton 3.6 在 Hopper 上这个内核算错，fla #640）。原作者在 B200 上跑，碰不到。见 README「坑」一节。
#
# 前置：uv；CUDA 12.8 的 nvcc（先跑 install_cuda128.sh，或 module load 后设 CUDA128_HOME）。
# 用时：约 15 分钟，大部分花在编译 causal-conv1d 上。
set -euo pipefail
source "$(dirname "$0")/common.sh"
V=$VENV_ROOT/qw35
[ -e "$V" ] && die "$V 已存在；要重建请先删掉它"
[ -x "$CUDA128_HOME/bin/nvcc" ] || die "找不到 $CUDA128_HOME/bin/nvcc：先跑 env/install_cuda128.sh，或设 CUDA128_HOME"
"$CUDA128_HOME/bin/nvcc" --version | grep -q 'release 12\.' || die "$CUDA128_HOME 下的 nvcc 不是 12.x"

uv venv --managed-python --python 3.11 "$V"   # 用 uv 自带的 Python（带头文件，编译扩展要用）
PY=$V/bin/python

# 1) torch 2.11.0+cu128：从 PyTorch 的 cu128 源装，会一起带上 cu12 的 nvidia-* 和 triton 3.6.0
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"

# 2) 其余的包按锁文件精确安装
req=$(mktemp)
grep -vE '^(torch|triton|nvidia-[a-z0-9-]+|causal-conv1d)==' "$ENV_DIR/locks/qw35.txt" > "$req"
uv pip install --python "$PY" -r "$req"
rm -f "$req"

# 3) causal-conv1d 1.7.0：官方没有 torch 2.11 的预编译包，用 CUDA 12.8 现场编译（实测约 12 分钟）
#    --no-cache：不让 uv 复用别的 torch 版本编出来的缓存轮子
CUDA_HOME=$CUDA128_HOME PATH="$CUDA128_HOME/bin:$PATH" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-32} \
  uv pip install --python "$PY" --no-build-isolation --no-cache causal-conv1d==1.7.0

# 4) 激活时切到 CUDA 12.8（tilelang 即时编译会用 CUDA_HOME；系统默认的 13.x 和 cu128 的 torch 不配）
cat >> "$V/bin/activate" <<EOF

# ---- 本环境的 torch 是 cu128：即时编译（tilelang 等）统一用 CUDA 12.8 ----
# 对应原仓库 sbatch 里的 module load cuda/12.8.1
export CUDA_HOME=$CUDA128_HOME
export PATH="$CUDA128_HOME/bin:\$PATH"
EOF

# 5) 自检
"$PY" - <<'EOF'
import torch, transformers, fla, causal_conv1d, tilelang, RNA
assert torch.__version__ == "2.11.0+cu128", torch.__version__
assert transformers.__version__ == "5.24.1", transformers.__version__
print(f"✅ qw35 就绪：torch {torch.__version__} | transformers {transformers.__version__} | fla {fla.__version__} "
      f"| causal_conv1d {causal_conv1d.__version__} | tilelang {tilelang.__version__} | ViennaRNA {RNA.__version__} "
      f"| GPU×{torch.cuda.device_count()}")
EOF
