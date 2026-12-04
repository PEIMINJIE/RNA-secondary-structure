#!/bin/bash
# 「把 seed 原样交出去」的 reward 基线 —— Dr.GRPO 曲线必须超过的那条线。
# 起因：R ≈ log p_final + 46，所以 R 从 +3.5 涨到 +25 只意味着 p 从 1e-19 到 1e-9。
# 而 prompt 里本来就塞了一条 seed；它自己的 R 是多少，决定那条上升曲线
# 是「学会设计」还是「学会抄」。
#SBATCH --job-name=rna_seedR
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/133_seedR_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
EVAL=/path/to/.conda/envs/rnad_eval/bin/python
for TG in data/rl_pool_v3/train.jsonl data/rl_pool_v3/dev.jsonl; do
  echo; echo "########## $TG ##########"
  "$EVAL" -I harness/seed_reward.py --targets "$TG" --limit 200 \
     --min-len 30 --max-len 70 \
     --out "results/agentic/seed_reward_$(basename $(dirname $TG))_$(basename $TG .jsonl).json"
done
echo "rc=$?"
echo "DONE_MARKER_133 end=$(date)"
