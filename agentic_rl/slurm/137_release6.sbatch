#!/bin/bash
# 第 6 批交付包：要求 ①②④。顺序：打包（含脱敏 sed）→ 过五类门禁。
# 门禁必须查打包后的字节，不能反过来。
#SBATCH --job-name=rna_rel6
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/137_rel6_%j.out
set -uo pipefail
cd /path/to/RNA
export TMPDIR=/tmp
module load conda >/dev/null 2>&1
conda activate rnad_lm

echo "########## 1. 打包 ##########"
bash release/make_release_v6.sh || { echo "❌ 打包失败"; exit 3; }

echo
echo "########## 2. 门禁（五类，扫整个 payload）##########"
bash release/scan_release.sh
echo "=== scan rc=$? ==="

echo
echo "########## 3. 本批文件清单 ##########"
command find release/payload/agentic_rl -type f -printf '  %8s  %P\n' | sort -k2
echo "DONE_MARKER_137"
