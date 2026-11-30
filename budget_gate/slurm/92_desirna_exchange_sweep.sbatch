#!/bin/bash
#SBATCH --job-name=rna_desw
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --array=0-15
#SBATCH --cpus-per-task=10
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
# `%a` 是数组下标（= seed），不是 -e 的值 —— 旧名 `92_desirna_e%a_%A` 会被读成
# "-e 7"，而那其实是 seed 7。E 在 #SBATCH 解析时还不存在，没法进文件名，
# 所以改成不带歧义的 jobid_taskid；-e 的值在日志第一行。
#SBATCH --output=/path/to/RNA/logs/92_desirna_sweep_%A_%a.out
#
# baseline_fix_spec #10/#11/#12：把「-e 改了多少」和「% 10 改没改」拆开。
#
# 为什么要这两个新格
# -----------------------------------------------------------------------------
# 已有的两列答不了 spec 的问题：
#   _gate2  = -e 100, % 10, p9out          ← 参考列（已跑完）
#   _fix12  = -e 1,   % 1,  p9out+p11      ← **同时动了两个变量**
# 实测 _fix12 相对 _gate2：taneda29 −5.06 ± 1.18（16/16 个 seed 都变差）、
# v1 −30.12 ± 3.31（8/8 变差）。掉这么多，但**掉在哪个变量上说不清**。
# spec 自己留的退路是「掉了就改用 -e 10 折中」，那也得先知道是 -e 的锅。
#
# 所以补两格，全部只带 p9out（% 10 不动），单变量：
#   E=10 -> desirna_<bench>_B10000_e10
#   E=1  -> desirna_<bench>_B10000_e1
# 加上已有的两格，得到：
#   -e 曲线（p11 固定不打）: 100 / 10 / 1  = _gate2 / _e10 / _e1
#   p11 的净效应（-e 固定 1）:              _e1  vs  _fix12
#
# ⚠️ 必须 --steps-override，否则这个对照还是无效的（_fix12 就是这么废掉的）
# -----------------------------------------------------------------------------
# harness/desirna_cost_profile.py 查出来：_fix12 的 464/800 条记录里
# `budget_fired_at` **一条都没有** —— 预算闸从来没响过，是 `-s` 先用完的。
#   _fix12 taneda29: fold_budget_shared 中位 **60**（= 0.006 B）
#   _fix12 v1:       中位 9,580（= 0.958 B），仍然是步数先到顶
# 而参考列 _gate2 是 463/464 条在**第 10,001 次折叠**上被闸掐断（1 次折叠的分辨率，
# 闸后最多再折 39 次）。拿「只花了 0.006–0.958 B」的列去跟「花满 1.000 B」的列比
# 解出题数，差的那 5–30 题分不清是动力学变坏还是**根本没花钱**。
#
# 根因：`steps_for("desirna", B, FPS)` 用的是 -e 100 下标定的 67.4 折叠/步，
# 算出 -s 148。换成 -e 1 之后一步的含义变了，148 步买不到 B。spec #12 说的
# 「按实测重算 -s」就是这件事，_fix12 没做。
#
# 这里的做法比重算一个系数更干净：把 -s 开到大得**肯定用不完**，
# 让折叠预算成为唯一的停止条件。
# 代价是零：解出就停（-r 1），所以简单题不会因为 -s 大而多花。
#
# 验收判据（第一版写错了，记在这里免得再错）：
#   ❌ 「每条记录都有 budget_fired_at」—— 太严。带 `-r 1` 的运行解出就停，
#      没撞预算是**好事**。实测 _e10 只有 91/464 条撞了预算，另外 373 条是解出就停。
#   ✅ 「没有既没撞预算、也没出设计的记录」—— 那一类才是 `-s` 先用完的嫌疑。
#      由 `harness/desirna_cost_profile.py` 的"停止原因分解"报。
#
# 用法:
#   E=10 sbatch slurm/92_desirna_exchange_sweep.sbatch                 # taneda29, 16 seed
#   E=1  BENCH=v1 sbatch --array=0-7 slurm/92_desirna_exchange_sweep.sbatch
#
# 注意 -e 变小会让一轮外层变短 -> 轮数变多 -> 墙钟变长（_fix12 在 v1 上
# 比 _gate2 慢约 3 倍），所以 --time 给 08:00:00 而不是 06:00:00。

set -euo pipefail
export TMPDIR=/tmp

cd /path/to/RNA
module load conda
conda activate rnad_eval

BENCH=${BENCH:-taneda29}
E=${E:?必须给 E（副本交换间隔，100 / 10 / 1）}
BUDGET=${BUDGET:-10000}
# 1000 步 × 最保守的 ~65 折叠/步 ≈ 65,000 折叠 >> B=10,000，所以闸一定先响。
STEPS=${STEPS:-1000}
# 墙钟保险丝（spec §4：设到正常情况下不该响，响了如实记 fuse_wall）。
# 默认沿用 run_campaign_v2.py 的 7200 s 不变。
# 为什么要能配：B=100 下正常单题墙钟 ≈7 s（29 题 3:24–4:08），7200 s 的保险丝是
# 正常值的 1000 倍 —— DesiRNA 偶发卡死（进程 S 态、~0% CPU、不再调 fold()，
# 于是**折叠预算闸永远响不了**）时，保险丝来不及响，Slurm 的 --time 先把任务砍了，
# 结果是 seed 文件残缺（2026-11-29：48 个任务里 6 个这样，落在 6 个不同节点上，
# 墙钟分布严格双峰 3:24–6:34 vs ≥60:00 —— 双峰说明是卡死，不是节点争用变慢）。
FUSE=${FUSE:-7200}
SEED=${SLURM_ARRAY_TASK_ID}
# 目录名必须带 B —— 不带的话两个预算的结果会混进同一个目录，
# 而 desirna_variants.py 是按目录名找变体的。
OUTDIR=results/campaignV2/desirna_${BENCH}_B${BUDGET}_e${E}
mkdir -p "$OUTDIR"

echo "bench=${BENCH} seed=${SEED} -e ${E} -s ${STEPS} B=${BUDGET} host=$(hostname) start=$(date)"
t0=$SECONDS
python3 -I harness/run_campaign_v2.py \
    --method desirna --bench "${BENCH}" --seed "${SEED}" \
    --fold-budget "${BUDGET}" \
    --desirna-exchange "${E}" \
    --desirna-dir build/desirna_p9out \
    --steps-override "${STEPS}" \
    --fuse-sec "${FUSE}" \
    --out "${OUTDIR}/seed${SEED}_chunk0.jsonl"
echo "[timing] bench=${BENCH} seed=${SEED} -e ${E} 总 $((SECONDS - t0)) s"

python3 -I harness/verify.py \
    --in "${OUTDIR}/seed${SEED}_chunk0.jsonl" \
    --out "${OUTDIR}/seed${SEED}_chunk0.verified.jsonl" || echo "verify rc=$? (3 = 有 p>1 行，属预期)"
echo "end=$(date)"
