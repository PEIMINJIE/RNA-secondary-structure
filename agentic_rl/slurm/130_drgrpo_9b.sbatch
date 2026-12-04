#!/bin/bash
#SBATCH --job-name=rna_dr9b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/130_drgrpo_9b_%j.out

# 要求 ①④ 的闭环：Dr.GRPO + DAPO，9B，不做 SFT，单卡。
#
# 跑在 data/rl_pool_v3 上 —— 那个池子已经把「平凡构造就能解」的靶标全部剔掉
# （判据与 verify.py 的 mfe_hit 一致），所以这里任何一次 SOLVED 都是模型的贡献，
# 不会再出现 54160184 那种「命中全是在抄 prompt 里的 seed」的情况。
#
# 这一跑真正要回答的问题：**组内 reward 有没有方差。**
# 实测零样本的净贡献是空集（作业 54162926），所以 solved/unsolved 这条离散信号
# 大概率全同。信号只能来自 §6.4 的连续 reward（Δlog p）在组内的差异。
# 没有方差 → DAPO 的 Dynamic Sampling 会把每个组都丢掉，代码会打印
# 「全部组被 Dynamic Sampling 丢掉 … 这不是超参问题」而不是空转。
# 那种情况下结论是「① 在这个起点上不成立」，而不是去调学习率。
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

"$PY" -I -u harness/rl_drgrpo.py \
  --model models/QW3.5-9B --entry QW35_9B \
  --targets data/rl_pool_v3/train.jsonl \
  --steps 8 --group-size 8 --targets-per-step 2 \
  --max-turns 4 --budget 30 --max-new-tokens 384 --max-len 6144 \
  --min-len 30 --max-struct-len 70 --rollout-batch 8 \
  --scaffold seed --grad-ckpt \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.5 \
  --time-budget-sec $(( 140 * 60 )) \
  --out runs/drgrpo_9b_dr_${SLURM_JOB_ID}
echo "rc=$? end=$(date)"
