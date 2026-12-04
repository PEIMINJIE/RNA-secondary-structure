#!/bin/bash
#SBATCH --job-name=rna_zs9b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/112_zs_tools_9b_%j.out

# 同一个闸门实验，换 9B —— handoff 的主线骨干。单卡。
#
# 为什么必须两个尺寸各跑一次：2B 是「快速迭代用、结论可迁移」的那个，
# 但零样本工具调用是**涌现性**很强的能力，2B 不会用不代表 9B 不会用。
# 只测 2B 就下「零样本用不了工具」的结论，是用小模型的无能去否定路线。
# 两张卡跑同一个脚本、不同骨干，互为对照。
set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"

echo
echo "########## 零样本 agentic rollout：9B + 5 个工具 ##########"
"$PY" -I -u harness/run_agentic.py \
  --model models/QW3.5-9B --entry QW35_9B \
  --targets data/rl_pool/dev.jsonl --limit 16 --min-len 30 --max-len 90 \
  --n-per-target 1 --max-turns 5 --budget 30 \
  --max-new-tokens 512 --temperature 1.0 --batch-size 4 \
  --out results/agentic/zeroshot_9b_tools_${SLURM_JOB_ID}.jsonl --dump-first 3
rc=$?
echo "rc=$rc end=$(date)"
exit $rc
