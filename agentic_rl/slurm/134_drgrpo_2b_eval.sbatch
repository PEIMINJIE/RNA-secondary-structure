#!/bin/bash
#SBATCH --job-name=rna_dr2be
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/134_drgrpo_2b_eval_%j.out

# 配额算术（必须守住，否则会把用户自己的 OTHER_PROJECT_JOB 挡在 QOSGrpMemLimit 外面）：
#   investment-qos QOS = mem 480000M(≈468.75 GiB) / cpu 60 / gpu 10
#   OTHER_PROJECT_JOB 要 360G + 24 CPU + 4 GPU
#   → 本批三个作业合计 40+24+24 = 88 GiB、14 CPU、3 GPU
#     与 OTHER_PROJECT_JOB 并存 = 448 GiB / 38 CPU / 7 GPU，三项都在限内。
#   2026-12-04 11:0x 实际看到过一次 Reason=QOSGrpMemLimit，所以这不是假想。

# 要求 ①④：Dr.GRPO + DAPO，2B，40 步，**带固定 dev 集周期评测**。
#
# 加评测的理由：训练循环每步重新抽 2 个靶标，所以 54163970 那条
# 「R 从 +3.5 涨到 +25」的曲线里混着「这一步抽到哪几道题」——
# 靶标难度的方差远大于 20 步里策略的变化量。固定 dev 集上的 step0 / 周期 / final
# 才是可比的。评测同时报「turn-0 候选是不是在抄 prompt 里的 seed」。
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
  --targets data/rl_pool_v3/train.jsonl --dev data/rl_pool_v3/dev.jsonl \
  --steps 40 --group-size 8 --targets-per-step 2 \
  --max-turns 4 --budget 30 --max-new-tokens 384 --max-len 6144 \
  --min-len 30 --max-struct-len 70 --rollout-batch 16 --scaffold seed \
  --eval-every 10 --eval-n 12 --eval-samples 2 \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.5 \
  --time-budget-sec $(( 150 * 60 )) \
  --out runs/drgrpo_2b_dr_eval_${SLURM_JOB_ID}
echo "rc=$? end=$(date)"
