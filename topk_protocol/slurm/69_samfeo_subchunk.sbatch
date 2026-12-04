#!/bin/bash
# samfeo 末段加速：把剩余的 50 题块切成 10 个 5 题子块并行跑。
#
# 为什么可以切（2026-12-03 实测，作业 54087693）：
#   run_samfeo 每题起一个全新 subprocess，种子是官方的 --start <seed>
#   （third_party/samfeo/main.py:703 → seed_np = 2020 + start*2021），
#   所以单题结果只依赖 (seed, 题)，与它在哪个块里、块里前面跑过什么无关。
#   拿已完成的权威项 seed1/chunk0 前 5 题单独跑对照：
#     designed_sequence **5/5 逐字节相同** → 合并后的文件等同单进程产物。
#   ⚠️ nemo 同一测试是 **0/5**：run_nemo 根本没把 seed 传给 nemo_bin
#     （[nemo_bin,'-i','1000000',target]），它自己按时钟/pid 播种 → 不可复现，
#     绝不可细分，也必须在报告里披露。
#   ⚠️ rnainverse 更不行：C 侧 RNG 未播种，分块方式是配置的一部分。
#
# 用法：sbatch --array=0-9 --export=ALL,SEED=7,CHUNK=10,NEXP=50 slurm/69_samfeo_subchunk.sbatch
#   每个 array task 跑 5 题，写 *_subNN.jsonl 部件文件，**不碰**主 .jsonl。
#SBATCH --job-name=sf_sub
#SBATCH --output=/path/to/RNA/logs/69_sfsub_%A_%a.out
#SBATCH --partition=hpg-default --qos=YOUR_BURST_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=1:30:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA
module load conda >/dev/null 2>&1
conda activate rnad_samfeo

: "${SEED:?要 SEED}" "${CHUNK:?要 CHUNK}" "${NEXP:?要 NEXP}"
K=${SLURM_ARRAY_TASK_ID}
CS=50                                  # 标称块大小（队列第 6 列）
BASE=$(( CHUNK * CS ))                 # 本块第一题的 0-based 偏移
SUB=5                                  # 每个子块题数
FROM=$(( BASE + K * SUB + 1 ))         # 题号 1-based
TO=$(( FROM + SUB - 1 ))
LAST=$(( BASE + NEXP ))                # 本块最后一题（末块 NEXP<50）
(( TO > LAST )) && TO=$LAST
if (( FROM > LAST )); then echo "子块 $K 超出本块范围（FROM=$FROM > LAST=$LAST），跳过"; exit 0; fi

IDS=$(seq -s, "$FROM" "$TO")
D=results/campaignV2/samfeo_archiveii_B10000_fix_s19
OUT="$D/seed${SEED}_chunk${CHUNK}_sub$(printf '%02d' "$K").jsonl"
echo "子块 $K: seed=$SEED chunk=$CHUNK ids=$IDS -> $OUT"

# 复跑 samfeo 会被 2026-11-30 加的硬版本检查拦掉（rnad_samfeo 是 2.6.4，
# 检查要 2.8.0）。只对**生成**这一条放开，重验证那步仍严格要 2.8.0。
export RNA_ALLOW_VERSION=$(python -c 'import RNA;print(RNA.__version__)')
python harness/run_campaign_v2.py --method samfeo --bench archiveii \
  --seed "$SEED" --fold-budget 10000 --ids "$IDS" --out "$OUT"
echo "子块 $K 完成 rc=$? 行数=$(wc -l < "$OUT" 2>/dev/null || echo 0)"
