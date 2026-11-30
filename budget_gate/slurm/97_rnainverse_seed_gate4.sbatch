#!/bin/bash
#SBATCH --job-name=rna_rsd4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
#SBATCH --output=/path/to/RNA/logs/97_seed_gate4_%j.out
#
# 第 3 关设计错了（父进程在前两关里已经把 ViennaRNA 的 RNG 初始化过，两个 fork
# 的子进程继承的是同一个状态），所以加了第 4 关：spawn 出全新进程，测"首次调用
# 用什么播种"。这才对应 campaign 的实际情形 —— 父进程从不调 inverse_*，
# 每道题的子进程都是自己第一次用。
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
export PYTHONPATH="$ROOT/harness"     # spawn 的子进程要能 import foldshim
python3 harness/rnainverse_seed_probe.py
echo "end=$(date)"
