# 环境脚本共用的变量。都可以用同名环境变量覆盖。
ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$ENV_DIR/.." && pwd)
VENV_ROOT=${VENV_ROOT:-/root/venvs}                  # 三个 venv 放这里（不要放进仓库）
MODEL_ROOT=${MODEL_ROOT:-/root/models}               # 模型权重放这里
MODEL_DIR=${MODEL_DIR:-$MODEL_ROOT/Qwen3.5-2B}
CUDA128_HOME=${CUDA128_HOME:-/usr/local/cuda-12.8}   # qw35（torch cu128）编译/JIT 用
CUDA13_HOME=${CUDA13_HOME:-/usr/local/cuda}          # verl（torch cu130）编译/JIT 用，需 13.x
export VENV_ROOT MODEL_ROOT MODEL_DIR CUDA128_HOME CUDA13_HOME
die() { echo "❌ $*" >&2; exit 1; }
