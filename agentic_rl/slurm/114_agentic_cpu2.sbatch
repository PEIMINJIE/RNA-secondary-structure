#!/bin/bash
# 110 的复跑：工具层自测修了两处（first_seq 没卡长度 → 自由文本被凑出候选；
# 自测自己的期望值按「fold 判出 SOLVED 就结束」重算），外加 ④ 的数学自测。
# 模板前缀改成同时报 link 和 chain：只测单步会得出假的「成立」。
#SBATCH --job-name=rna_agent_cpu2
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/114_agent_cpu2_%j.out

set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
module load conda >/dev/null 2>&1
EVAL=/path/to/.conda/envs/rnad_eval/bin/python
QW=/path/to/venvs/qw35/bin/python

echo; echo "########## 1. 工具层自测（要求 ②）##########"
"$EVAL" -I harness/agent_loop.py --selftest; rc1=$?

echo; echo "########## 2. Dr.GRPO/DAPO 四项修正的数学（要求 ④）##########"
"$EVAL" -I harness/drgrpo_math_check.py; rc2=$?

echo; echo "########## 3. 模板前缀：link vs chain（要求 ②）##########"
GEN_V=$("$QW" -I -c "import RNA;print(RNA.__version__)" 2>/dev/null)
export RNA_ALLOW_VERSION="$GEN_V"
"$QW" -I harness/template_check.py --model models/QW3.5-2B --entry QW35_2B \
      --out results/template_check_2b.json; rc3=$?

echo; echo "########## 汇总 ##########"
echo "工具层 rc=$rc1   四项修正数学 rc=$rc2   模板前缀 rc=$rc3"
[ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ] \
  && echo "✅ 全过，GPU 作业可投" || echo "❌ 有没过的"
echo "DONE_MARKER_114 end=$(date)"
