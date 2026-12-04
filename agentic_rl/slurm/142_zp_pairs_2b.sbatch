#!/bin/bash
#SBATCH --job-name=zp_pairs2b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/142_zp_pairs2b_%j.out

# scaffold=pairs：给**免费**的配对表 + 未配对位 + 明确的长度与互补要求，
# 但 prompt 里**没有可抄的序列**。
#
# 为什么是这一档：
#   scaffold=seed  下脚手架是一个**没被任何 rollout 越过的上界**
#     （139/140/141 合计 45 步 × 16 条，组内 R 的上界始终 ≤ 0）。
#     原版 GRPO 10 步内爬到 R 精确 0、24/24 逐字节抄、不再调工具、然后冻住。
#     也就是说「复述」是吸收态，换 reward 零点只把它的分值从 +29 压到 0，
#     没有把它从吸收态里拿掉。
#   scaffold=none  又太弱：模型零样本产出 **0 条**配对合法的序列（作业 54160182）。
#   pairs 严格介于两者之间 —— 把「哪些位置必须互补」直接给出（T1 价格本来就是 0），
#   但不给序列，于是**没有可抄的东西**，策略只能自己写。
#
# ⚠️ 口径：pairs 下没有脚手架势能，--baseline-potential 自动退回 pmin，
#    所以 R ≈ log p_final + 46.05，**与 scaffold=seed 的 R 不可直接比较**。
#    判据改成看 eval 行里的 `logp`：要和 seed 的基线 logp = -15.17 比。
#    eval@step0 同时就是 pairs 条件的零样本测量。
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
  --scaffold pairs --baseline-potential seed \
  --eval-every 10 --eval-n 12 --eval-samples 2 \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.5 \
  --time-budget-sec $(( 150 * 60 )) \
  --out runs/zp_pairs_2b_${SLURM_JOB_ID}
echo "rc=$? end=$(date)"
