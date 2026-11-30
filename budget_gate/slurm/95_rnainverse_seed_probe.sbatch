#!/bin/bash
#SBATCH --job-name=rna_rseed
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
#SBATCH --output=/path/to/RNA/logs/95_rnainverse_seed_probe_%j.out
#
# 两件事，一个作业里做完：
#  (1) harness/rnainverse_seed_probe.py —— C 层随机源到底受不受 --seed 控制
#  (2) 用**和 4 题试点完全相同的 --ids** 再跑一遍，看 id=1 回到 4,088 还是 2,811
#      回不到任何一个 → 每次都不同 → 不可复现，(1) 会说出为什么
#
# 输出写到独立目录，不碰 10 题那份（它是 #13 报告里引的那张表）。

set -euo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT"
module load conda
conda activate rnad_eval

LIB=$(python3 -c "import RNA,os,glob;print(glob.glob(os.path.join(os.path.dirname(RNA.__file__),'_RNA*.so'))[0])")
gcc -shared -fPIC -O2 -o build/foldshim.so harness/foldshim.c -ldl
SHM=$TMPDIR/foldshim.$SLURM_JOB_ID.shm
: > "$SHM"
export FOLDSHIM_SHM="$SHM" FOLDSHIM_LIB="$LIB"
export FOLDSHIM_OUT="$TMPDIR/foldshim.$SLURM_JOB_ID.out"
export LD_PRELOAD="$ROOT/build/foldshim.so"

echo "################ (1) C 层随机源受不受 --seed 控制 ################"
python3 -I harness/rnainverse_seed_probe.py

echo
echo "################ (2) 重跑 4 题试点的同一组 ids ################"
OUT=results/campaignV2/rnainverse_counted_rep/taneda29_B10000_seed0_rep.jsonl
mkdir -p "$(dirname "$OUT")"
python3 -I harness/run_campaign_v2.py --method rnainverse --bench taneda29 \
    --seed 0 --fold-budget 10000 --ids 8,25,1,13 --out "$OUT"
unset LD_PRELOAD
echo
python3 -u harness/rnainverse_counting_table.py "$OUT"
echo
echo "对账：4 题试点(53323639) 的真计数 id1=4,088 id8=1,190 id13=3,323 id25=2,254"
echo "      10 题(53328355)   的真计数 id1=2,811 id8=1,343 id13=4,537 id25=2,792"
echo "end=$(date)"
