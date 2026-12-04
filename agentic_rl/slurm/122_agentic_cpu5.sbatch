#!/bin/bash
# 工具层自测复跑：pair_table 加了输入校验、新增 seed_sequence 脚手架。
# seed_sequence 必须按构造合法（300 个随机靶标全验），否则开场就给模型一条
# 非法序列，比不给更坏。
#SBATCH --job-name=rna_agent_cpu5
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/122_agent_cpu5_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I harness/agent_loop.py --selftest
echo "rc=$?"
echo "DONE_MARKER_117 end=$(date)"
