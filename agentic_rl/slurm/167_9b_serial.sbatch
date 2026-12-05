#!/bin/bash
#SBATCH --job-name=rna_9bser
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --dependency=afterany:54284955
#SBATCH -o /path/to/RNA/logs/167_9bser_%j.out

# 2×2 的 9B 两格，**一次分配、串行跑**（原来是 164/165 两个作业各占一张卡，已撤）。
#
# --mem=20G 的依据是实测，不是猜：
#   job 54285357 (9B)  MaxRSS 15,282,744K = 14.6 GiB
#   job 54179799 (9B)  MaxRSS 15,031,756K = 14.3 GiB
#   峰值出现在权重加载阶段。20G ≈ 14.6 GiB + 37% 余量。
#   原来的 40G 超配了 2.7 倍。（54285289 只报 5.1 GiB 是中途被撤、采样没抓到加载峰。）
#
# --dependency=afterany:54284955 —— 等那个 2B 受控对照跑完再起，
#   这样全程**只占一张卡**，不会出现我同时握两张的情况。
#
# 两格的条件与 151（2B/const）和 163（2B/seq-mean）完全对齐：
#   干净池 rl_pool_v3 / --scaffold pairs / --logp-ramp 0.5 / 40 步 / group 8 / eval-every 5
# 9B 侧两处资源性差异（不改目标函数）：--rollout-batch 8、--grad-ckpt。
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

# 串行两格。每格自己的内部时间预算 150 min，两格加载各一次。
for CELL in const seqmean; do
  case "$CELL" in
    const)   NORM=() ;;                      # 默认 const = Dr.GRPO（要求 ④）
    seqmean) NORM=(--norm seq-mean) ;;       # 原版 GRPO 的归一 = 披露过的消融臂
  esac
  echo
  echo "################ 9B / $CELL  开始 $(date) ################"
  "$PY" -I -u harness/rl_drgrpo.py \
    --model models/QW3.5-9B --entry QW35_9B \
    --targets data/rl_pool_v3/train.jsonl --dev data/rl_pool_v3/dev.jsonl \
    --steps 40 --group-size 8 --targets-per-step 2 \
    --max-turns 4 --budget 30 --max-new-tokens 384 --max-len 6144 \
    --min-len 30 --max-struct-len 70 --rollout-batch 8 \
    --scaffold pairs --baseline-potential seed --idle-cost 0.25 \
    --eval-every 5 --eval-n 12 --eval-samples 2 --logp-ramp 0.5 "${NORM[@]}" \
    --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
    --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.0 --overlong-pen 0.0 \
    --time-budget-sec $(( 150 * 60 )) \
    --out runs/ser9b_${CELL}_${SLURM_JOB_ID} --grad-ckpt
  echo "################ 9B / $CELL  rc=$? 结束 $(date) ################"
done
echo "DONE_9B_SERIAL"
