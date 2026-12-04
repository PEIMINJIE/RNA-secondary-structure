#!/bin/bash
#SBATCH --job-name=rna_v39b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/132_v3_9b_seed_%j.out

# 零样本 agentic 在**干净池子**上重测（9B + seed，data/rl_pool_v3）。
#
# 为什么要重测：54160184 那次的 SOLVED 12/48 和 turn-0 命中 23/38 全部来自
# 「把 prompt 里给的 seed 原样抄回来」（逐字节比对 36/38，命中里 23/23），
# 净贡献是空集。而 rl_pool_v3 已经把 seed 能解的题全剔掉了，
# 所以在这个池子上**任何**一次命中都必然来自模型自己写的序列。
# 这就是那个实验的干净版本，也是 RL 之前该有的 step-0 基线。
set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/RNA || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"

"$PY" -I -u harness/run_agentic.py \
  --model models/QW3.5-9B --entry QW35_9B \
  --targets data/rl_pool_v3/dev.jsonl --limit 24 --min-len 30 --max-len 90 \
  --n-per-target 2 --max-turns 6 --budget 30 --scaffold seed \
  --max-new-tokens 768 --temperature 1.0 --batch-size 4 \
  --out results/agentic/v3_9bseed_${SLURM_JOB_ID}.jsonl --dump-first 3
echo "rc=$? end=$(date)"
