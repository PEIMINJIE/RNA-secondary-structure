#!/bin/bash
#SBATCH --job-name=rna_nsq2b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/163_nsq2b_%j.out

# 147 的续跑，启用 **§6.4 的「早期阶段辅助信号」**：--logp-ramp 0.2
#   （w 从 0 线性升到 1，在前 20% 的步内升完；w=0 时 reward 走 -ΔNED·scale）
#
# 为什么是这一条：147 的逐项分解指出，那唯一一条给出候选的 episode
# shaping = +0.000 —— 它的 p 在 1e-20 裁剪地板上或以下。而 2B 在 pairs 条件下
# 能产出的序列 p 几乎全在地板以下，于是 **shaping 对它实际能产出的一切恒等于 0**，
# 奖励在策略真正活动的区域里完全平坦。不是惩罚项的问题。
#
# §6.4 正是为这件事写了辅助信号：
#   「p 在糟糕阶段是数值 0（152/300 条 p < 1e-6，分不开），而 NED 还有
#     0.302~0.768 的跨度。所以 训练前 ~20%: r_t 用 -(ned_{t+1}-ned_t)·scale，
#     之后切到 log p；或者 w 从 0 线性升到 1」
# 代码里那条公式一直都有（w·Δlog p + (1-w)·(-ΔNED)），但 --logp-weight 默认 1.0，
# **所以这一路从未被启用** —— 今天此前所有的跑都是纯 log p。
# 这是我漏实现的一条规格，不是文档的问题。
#
# 前提已实测（作业 54240155）：L=72 的靶标上 14 条随机序列里 13 条的 shaping
# 被裁成精确 0（log p 从 -80 到 -47，33 个数量级压成同一个 0），
# 而这 13 条的 NED 跨度是 0.324。地板 1e-20 大致就在随机序列的水平上。
#
# 斜坡实现上有一个细节：evaluate() 读同一个 a.logp_weight，所以 w 在训练循环里改，
# 保证训练与评测**同口径**（否则评测会用另一个 reward 定义算 R，两条曲线不可比）。
# eval 行现在会打出当前 w=。
#
# 🚨 150 的配置缺陷（已停）：--logp-ramp 0.2 × 40 步 → w 在 **step 8** 就到 1.0，
#    而 --eval-every 10 的评测全落在 step10/20/30/40，**NED 那一段根本没被测到**；
#    并且 evaluate("step0") 在训练循环之前调用，w 还是默认 1.0，与后续评测不同口径。
#    本次改成 ramp 0.5（w 在 step 20 到 1.0）+ eval-every 5，使评测落在
#    w ≈ 0.00 / 0.25 / 0.50 / 0.75 / 1.00 上，斜坡被真正采样；
#    step0 评测也已改成用斜坡起点 w=0。
#
# 另外，「长度塌缩」那个假设已被**否掉**（作业 54240871 的 step0 指标）：
#    生成长度 给了候选的 1065 tok vs 没给的 1171 tok —— 给候选的反而更短，
#    所以压制长输出不会选择性地杀掉给候选这个行为。
#    剩下的解释就是 shaping 平坦（13/14 条被裁成 0），正是本次要测的那条。
#
# 判据：w 还小（<0.5）的那几次评测里，给出候选 / 空转轮 / 生成长度能否改善。
# 若 w 接近 1 之后回落，那是「切回 log p 太早」，下一步该把 ramp 放长而不是改别的。
#
# 单卡。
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
  --scaffold pairs --baseline-potential seed --idle-cost 0.25 \
  --eval-every 5 --eval-n 12 --eval-samples 2 --logp-ramp 0.5 --norm seq-mean \
  --ppo-epochs 2 --mini-batch 4 --micro-batch 1 \
  --lr 1e-6 --alpha-mfe 2.0 --lam 0.02 --beta 0.0 --overlong-pen 0.0 \
  --time-budget-sec $(( 150 * 60 )) \
  --out runs/nsq2b_${SLURM_JOB_ID}
echo "rc=$? end=$(date)"
