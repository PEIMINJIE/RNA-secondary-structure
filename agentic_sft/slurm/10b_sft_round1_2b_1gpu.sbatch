#!/bin/bash
#SBATCH --job-name=rna_sft1_1gpu
#SBATCH --output=/path/to/RNA/logs/10b_sft1_2b_1gpu_%j.out
#SBATCH --partition=hpg-b200
#SBATCH --qos=YOUR_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --exclude=c0706a-s23

# 第 1 轮 SFT，2B —— **1 卡版本，和 2 卡版本并行投，作为排队对冲**。
#
# 为什么要两头下注：2026-11-30 04:27 实测，我在 hpg-b200 的待调度队列里排第 420 位，
# 可调度空闲卡 6 张、单节点最多 2 张。2 卡能不能在 07:00 deadline 前拿到不确定，
# 1 卡的可调度性明显更好。两个都投，评测作业依赖"两者都结束"（afterany:A:B），
# 取最新的 checkpoint —— 谁先跑出来都不浪费，也不需要我手动取舍。
# 步数相应减半（625），保持 cosine 退火在真正会跑到的步数上收完。
#
# 规模说明：这是 **pilot**，不是全量训练。1000 万条轨迹 ≈ 10–20B token，
# 一夜训不完；本次用约 64 万条、3 小时预算，目的是
#   (a) 验证多轮掩码在真实数据上的分布（loss 占比应落在 0.2–0.3）；
#   (b) 拿到一条可信的 loss / val 曲线；
#   (c) 实测吞吐，给全量训练定预算。
#
# --steps 625 是**按数据量和时间预算算出来的**，不是随手填的：
#   每步 = micro_bs 4 × accum 16 × 2 卡 = 128 条 ≈ 10.9 万 token；
#   每 rank --limit 80000 条 → 1 epoch 恰好 1250 步。
#   cosine 学习率按 est_steps 铺，所以 est_steps 必须等于真正会跑到的步数 ——
#   第一版写 6000，结果会在峰值 LR 的 94% 处被时间预算截断，存下来的 checkpoint
#   等于"没退火完"的中间态。--epochs 2 只是留余量（有些记录 n_loss=0 会被跳过）。
#
# 不开 Sequence Parallel（§6.5 ②）。DDP，每卡一份完整模型：2B bf16 权重 4.4 GB，
# AdamW 两份状态 ~17.7 GB，B200 183 GB 很宽松。
#
# ⚠️ **2 卡而不是 8 卡，这是排队现实决定的，不是显存**。实测（2026-11-30 04:22）：
# hpg-b200 整个分区**可调度**的空闲 GPU 只有 5 张、单节点最多 3 张
# （24 张"空闲"几乎全在 DRAIN/RESERVED 节点上），前面排着 943 个作业。
# Slurm 给 4 卡单节点请求估的开始时间是 **12-01 06:23**，也就是今晚根本起不来。
# 2 卡能落在当时有 3 张空闲的那个节点上。accum 4→16，有效 batch 仍是 128，曲线可比。
# 教训：多卡作业提交前先看 `scontrol show node` 里**非 drain 节点**的单节点空闲数，
# 以及 squeue 的 START_TIME 估计 —— 不要只看分区的"空闲 GPU 合计"。
# 视觉塔冻住（§6.5 ③ 的实测答案：不能只加载文本通路，只能冻）。
#
# 08:00 之后要给用户腾出 2 张卡 + 32G + 16 CPU。
# ⚠️ 时间预算按**绝对时刻**算，不用固定时长：生成那批有 140 个 task 起得晚，
# 本作业的实际启动时间会漂（04:10 还是 04:40 不确定），固定 2.83 小时会顶到 07:20+。
# 这里统一在 DEADLINE（默认今天 07:00）之前收尾，留 10 分钟做最后一次 val + 存盘。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=5
export TOKENIZERS_PARALLELISM=false
# 碎片化缓解（OOM 报错里 PyTorch 自己建议的）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((29500 + RANDOM % 1000))

OUT=$ROOT/runs/sft1_2b_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

DEADLINE=${DEADLINE:-$(date -d "today 07:00" +%s)}
NOW=$(date +%s)
BUDGET=$(( DEADLINE - NOW - 600 ))
if [ "$BUDGET" -lt 900 ]; then
  echo "FATAL: 距 DEADLINE 只剩 $BUDGET 秒，不够跑一轮有意义的训练；放弃而不是占着卡"
  exit 3
fi
echo "时间预算 ${BUDGET}s（到 $(date -d "@$DEADLINE" +%H:%M) 前收尾）"

"$PY" -m torch.distributed.run --nproc_per_node=1 --master_port="$MASTER_PORT" \
    harness/train_sft.py \
    --model models/QW3.5-2B --entry QW35_2B \
    --data 'data/sft/shard_*.jsonl.gz' \
    --out "$OUT" \
    --max-len 8192 \
    --token-budget 8192 --seq-per-step 64 \
    --lr 1e-5 --warmup 50 \
    --steps 625 \
    --epochs 2 --limit 80000 --val-n 512 \
    --log-every 10 --val-every 200 --save-every 1500 \
    --time-budget-sec "$BUDGET" \
    --seed 1234
rc=$?
echo "rc=$rc end=$(date)"

echo "--- 存盘目录的厂商名硬检查（save_pretrained 会把真实类名写回磁盘）---"
# [发布时移除：我们这边的别名化步骤，与本工作无关] python3 -I env/devendor.py --scan --paths runs 2>&1 | tail -5
exit $rc
