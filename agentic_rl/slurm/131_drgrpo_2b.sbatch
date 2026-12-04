#!/bin/bash
#SBATCH --job-name=rna_dr2b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/131_drgrpo_2b_%j.out

# 同一份代码、同一个池子，换 2B —— 快得多，所以能跑更多步，看循环在步数上去之后
# 还站不站得住（显存、墙钟、reward 曲线）。
# 2B 的合法率实测比 9B 差（78–83% vs 87–100%），所以它更可能产生组内差异 ——
# 这对「有没有方差」这个问题反而是有利的样本。
set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/RNA || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"

"$PY" -I -u harness/rl_drgrpo.py \
  --model models/QW3.5-2B --entry QW35_2B \
  --targets data/rl_pool_v3/train.jsonl \
  --steps 20 --group-size 8 --targets-per-step 2 \
  --max-turns 4 --budget 30 --max-new-tokens 384 --max-len 6144 \
  --min-len 30 --max-struct-len 70 --rollout-batch 16 \
  --scaffold seed \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.5 \
  --time-budget-sec $(( 140 * 60 )) \
  --out runs/drgrpo_2b_dr_${SLURM_JOB_ID}
echo "rc=$? end=$(date)"
