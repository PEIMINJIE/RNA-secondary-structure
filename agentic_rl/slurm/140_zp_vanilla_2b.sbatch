#!/bin/bash
#SBATCH --job-name=zp_gr2b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/140_zp_vanilla_2b_%j.out

# 新零点 + 原版 GRPO，2B，40 步 —— 要求 ④ 第一次能被真正比较（旧口径下两条都被退化最优盖住）
#
# **新 reward 零点**（--baseline-potential seed）下的第一批曲线。
# 旧口径（p_min）的结论：三条 arm 全部塌缩成复述脚手架，R 收敛到脚手架基线
# +29.0 附近且无一越过，solved 全程 0（作业 54169440/41/42）。
# 根因是零点让「复述」白拿约 +29 分、两个惩罚项又都为零 —— 退化最优。
#
# 新口径下 R 的含义变成**相对脚手架的改进量**：
#   抄脚手架 = 0 分；先用免费诊断再抄 = 0 分（不罚）；真改进 > 0。
# CPU 验算（作业 54179459）：旧 +33.17/+33.17/+47.62 → 新 0/0/+14.45。
# 所以这一批的读法只有一条：**R > 0 才算超过脚手架**，和 +29.4 那条线不可比。
#
# 配额：本批三个作业合计 24+24+40 = 88 GiB、14 CPU、3 GPU；
# 与另一个在跑的 4 卡作业（360G/24CPU）并存 = 448 GiB / 38 CPU / 7 GPU，三项在限内。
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
  --min-len 30 --max-struct-len 70 --rollout-batch 16 \
  --scaffold seed --baseline-potential seed \
  --eval-every 10 --eval-n 12 --eval-samples 2 \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.5 \
  --time-budget-sec $(( 150 * 60 )) \
  --out runs/zp_gr2b_${SLURM_JOB_ID} --adv-std --norm seq-mean --clip-high 0.2 --no-dynamic-sampling
echo "rc=$? end=$(date)"
