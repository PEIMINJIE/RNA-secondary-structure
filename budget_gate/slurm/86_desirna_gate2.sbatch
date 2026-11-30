#!/bin/bash
#SBATCH --job-name=rna_dgate2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --array=0-15
#SBATCH --cpus-per-task=10
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
#SBATCH --output=/path/to/RNA/logs/86_desirna_gate2_%A_%a.out
#
# baseline_fix_spec #9：DesiRNA 的「只加闸、其余全是原文配置」参考列。
#
# 为什么要重跑：原来的 _gate 变体 29/29 条 designed_sequence 全是 None ——
# 闸抛的异常把 DesiRNA 的收尾输出路径（sio.parse_and_output_results）一起带走了。
# 详见 reports/desirna_gate.md。两处改动：
#   harness/foldcount.py  闸只响一次（首次触发写共享内存，之后不再抛）
#   build/desirna_p9out   主循环体包 try/except，接住预算异常后 break
# 原仓库 third_party/desirna 一个字节没动。
#
# 这一列的用途是回答 spec 在 DesiRNA 那节留的问题：#10/#11（-e 1 + % 1）
# 有没有把方法改坏。要答它必须有「同预算、原动力学」的对照 ——
# _fix 不是（它花了 1.3–14.7 倍预算），_fix12 不是（它同时换了两个变量）。
#
# 配置：-e 用上游默认 100（不传 --desirna-exchange）、DesiRNA.py 的 % 10 不动、
#       只有闸 + p9out。这就是单变量。
#
# 成本：_gate 实测 16.9 s/题（taneda29）→ 29 题 × 16 seed ≈ 26 核时。

set -euo pipefail
export TMPDIR=/tmp

cd /path/to/RNA
module load conda
conda activate rnad_eval

BENCH=${BENCH:-taneda29}
SEED=${SLURM_ARRAY_TASK_ID}
OUTDIR=results/campaignV2/desirna_${BENCH}_B10000_gate2
mkdir -p "$OUTDIR"

echo "bench=${BENCH} seed=${SEED} host=$(hostname) start=$(date)"
t0=$SECONDS
python3 -I harness/run_campaign_v2.py \
    --method desirna --bench "${BENCH}" --seed "${SEED}" \
    --fold-budget 10000 \
    --desirna-dir build/desirna_p9out \
    --out "${OUTDIR}/seed${SEED}_chunk0.jsonl"
echo "[timing] bench=${BENCH} seed=${SEED} 总 $((SECONDS - t0)) s"

# 立刻判分，省一轮排队
python3 -I harness/verify.py \
    --in "${OUTDIR}/seed${SEED}_chunk0.jsonl" \
    --out "${OUTDIR}/seed${SEED}_chunk0.verified.jsonl" || echo "verify rc=$? (3 = 有 p>1 行，属预期)"
echo "end=$(date)"
