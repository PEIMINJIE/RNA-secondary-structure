#!/bin/bash
# 114 里唯一没过的那一项的复跑：四项修正的数学自测。
# 上次失败的原因是它 import 了 torch，而 rnad_eval 里没有 —— 现在改成纯 Python，
# 任何 env 都能跑。顺带在两个 env 各跑一次，确认它真的不依赖环境。
#SBATCH --job-name=rna_math
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/116_math_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
rcs=0
for P in /path/to/.conda/envs/rnad_eval/bin/python \
         /path/to/venvs/qw35/bin/python; do
  echo; echo "===== $P ====="
  "$P" -I harness/drgrpo_math_check.py; r=$?
  echo "rc=$r"; [ "$r" -ne 0 ] && rcs=1
done
echo; [ "$rcs" -eq 0 ] && echo "✅ 两个 env 都过" || echo "❌ 有没过的"
echo "DONE_MARKER_116 end=$(date)"
