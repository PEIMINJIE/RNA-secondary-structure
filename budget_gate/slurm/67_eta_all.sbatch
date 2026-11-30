#!/bin/bash
#SBATCH --job-name=rna_eta2
#SBATCH --output=/path/to/RNA/logs/67_eta_all_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
python -u -I harness/eta_all.py
echo "rc=$?"
