#!/bin/bash
#SBATCH --job-name=rna_sdb0
#SBATCH --output=/path/to/RNA/logs/82_sd_init_b0_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23

# SamplingDesign 的 B=0 左端点（= targeted 初始化的 argmax），全 benchmark 扫一遍。
# 动机见 harness/sd_init_b0.py 的文档串：#8 实测首次命中都在第 0 步的 x*，
# 所以必须把「初始化就解出来的」这一格单独量出来，否则成本归属是错的。
# 这一格直接检验 spec §E「SamplingDesign 的质量数字测的是初始化」。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
BENCH=${BENCH:-taneda29}

[ -x third_party/samplingdesign/bin/main_cnt ] || { echo "❌ 缺 bin/main_cnt"; exit 1; }

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2

mkdir -p results/sd_firsthit
T0=$(date +%s)
python -u -I harness/sd_init_b0.py --bench "$BENCH" --best-k 10 \
    --out "results/sd_firsthit/b0_init_${BENCH}.json"
rc=$?
echo "[timing] 总 $(( $(date +%s) - T0 )) s  rc=$rc"
echo "end=$(date)"
