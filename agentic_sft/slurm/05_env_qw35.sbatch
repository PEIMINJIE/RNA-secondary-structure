#!/bin/bash
#SBATCH --job-name=rna_env_qw35
#SBATCH --output=/path/to/RNA/logs/05_env_qw35_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23

# 建 QW3.5 训练环境。
#
# 为什么用 venv --system-site-packages 而不是 conda clone：
#   rnad_lm 里的 torch 2.11.0+cu128 在 B200 上已验证可用，而且**已发表的 LM baseline
#   结果就是在 rnad_lm 里跑出来的** —— 直接 pip -U 会改掉那个环境，让已交付的数字
#   不可复现。venv 叠在它上面，只影响本环境，rnad_lm 一个字节不动。
#
# 为什么必须换 transformers：
#   目标架构的 model_type 在 4.57.1 的 CONFIG_MAPPING_NAMES 里不存在（作业 53469792 实测），
#   而仓库里没有 modeling_*.py、config 里没有 auto_map，所以 trust_remote_code 这条路也没有，
#   只能靠新版 transformers 的原生支持。
#
# causal-conv1d 允许失败：它要 nvcc 编译，失败只会让 DeltaNet 走慢实现（handoff §6.5 ①
# 说的「静默退化」）。所以单独一步、不 set -e，最后由 06 探针报到底走了哪条路。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
VENV=/path/to/venvs/qw35
BASEPY=/path/to/.conda/envs/rnad_lm/bin/python

echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
cd "$ROOT" || exit 1

module load conda  >/dev/null 2>&1 || true
module load cuda/12.8.1 >/dev/null 2>&1 || echo "WARN: cuda/12.8.1 没加载上"
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc 2>/dev/null)")")}
echo "CUDA_HOME=$CUDA_HOME  nvcc=$(command -v nvcc || echo none)"

if ! curl -fsS --max-time 20 -o /dev/null https://pypi.org/simple/; then
  echo "FATAL: 计算节点访问不了 pypi"; exit 2
fi

# ---- 1. venv ----
if [ ! -x "$VENV/bin/python" ]; then
  mkdir -p "$(dirname "$VENV")"
  "$BASEPY" -m venv --system-site-packages "$VENV" || { echo "FATAL: venv 建不起来"; exit 3; }
fi
export PATH="$VENV/bin:$PATH"
PY="$VENV/bin/python"
echo "python=$("$PY" -c 'import sys;print(sys.executable, sys.version.split()[0])')"
"$PY" -m pip install -q -U pip wheel setuptools 2>&1 | tail -3

# ---- 2. transformers 栈 ----
echo "--- transformers 栈 ---"
"$PY" -m pip install -U \
    transformers accelerate datasets tokenizers safetensors huggingface_hub sentencepiece \
    2>&1 | tail -15

# ---- 3. fla（纯 Triton，不编译）----
echo "--- flash-linear-attention ---"
"$PY" -m pip install -U flash-linear-attention einops 2>&1 | tail -8

# ---- 4. causal-conv1d（要编译，允许失败）----
echo "--- causal-conv1d（允许失败）---"
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
timeout 3600 "$PY" -m pip install -v causal-conv1d 2>&1 | tail -25
echo "causal-conv1d rc=$?"

# ---- 5. 体检 ----
echo "--- 体检 ---"
"$PY" - <<'PYEOF'
import importlib.util as u, json
import transformers, torch
print('transformers', transformers.__version__)
print('torch', torch.__version__, 'cuda', torch.version.cuda)
mt = json.load(open('/path/to/RNA/models/vendor_map_private.json'))
# model_type 从已下载的 config 读（别名化之后也照样能读 model_type 字段名）
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES as C
cand = [k for k in C if '3_5' in k]
print('CONFIG_MAPPING 里带 3_5 的:', cand)
for m in ('causal_conv1d', 'fla', 'einops', 'accelerate', 'datasets'):
    print(f'  {m:16s}', '✓' if u.find_spec(m) else '✗')
PYEOF

echo "--- 厂商名硬检查（venv 里会有真实厂商串，必须排除在仓库之外）---"
echo "VENV 不在 \$ROOT 之内：$VENV"
case "$VENV" in
  "$ROOT"/*) echo "FATAL: venv 落在仓库里了，会把厂商串带进 git" ; exit 4 ;;
  *) echo "OK" ;;
esac

echo "end=$(date)"
