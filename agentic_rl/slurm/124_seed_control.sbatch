#!/bin/bash
# seed 脚手架的零模型对照 —— 必须做，否则 119 那个「8/48 SOLVED」说不清是谁的功劳。
#SBATCH --job-name=rna_seedctl
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/124_seedctl_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I harness/seed_control.py \
  --targets data/rl_pool/dev.jsonl --limit 24 --min-len 30 --max-len 90
echo "rc=$?"
echo "DONE_MARKER_124 end=$(date)"
