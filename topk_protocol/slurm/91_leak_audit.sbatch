#!/bin/bash
# 要求⑤ 内容级核验：1,080 个训练轨迹分片 × 五个 benchmark 靶标集合，逐条精确匹配。
#
# 为什么不能只看代码：gen_sft.py 的 leakage_guard 只查 REAL_SOURCE 的路径里有没有
# FORBIDDEN_SOURCES 的文件名，而 archiveii1144.jsonl 不在那个列表里 —— 这道门对
# ArchiveII 永远放行。而 ArchiveII 恰好是统一协议新纳入的第四个 benchmark。
#
# 资源：32 核纯 CPU。用 burst-qos（burst 池）是为了不碰用户另一个在 investment-qos
# 池里排队的 GPU 作业 —— 两个 QOS 池的额度互不共享（已核：sacctmgr 下无
# account 级 GrpTRES）。不申请 GPU。
#SBATCH --job-name=rna_leak
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/91_leak_%j.out

set -uo pipefail
cd /path/to/RNA
export TMPDIR=/tmp                 # 组默认 TMPDIR 在某些节点上不存在，会让 sort 之类挂掉
module load conda >/dev/null 2>&1
conda activate rnad_lm

python -I -m py_compile harness/leak_audit.py || { echo "❌ 语法错误"; exit 2; }

python -I harness/leak_audit.py --procs 32 \
  --out results/topk/out/leak_audit.json
echo "=== rc=$? ==="
