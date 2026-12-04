#!/bin/bash
#SBATCH --job-name=rna_zsnt
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/113_zs_notools_%j.out

# 无工具对照 —— 两个尺寸**串行**跑在同一个 allocation 里（一次申请、串行跑）。
#
# 这是 ①② 的下界：单轮、零折叠、不给工具，只问「骨干自己能写出多少条
# 折得对的序列」。agentic 那条比它高出多少，才是「工具 + 反馈流」的净贡献。
# 没有这条对照，agentic 的数字无法归因 —— 审稿人第一句就会问
# 「是工具在起作用，还是这个骨干本来就会？」
#
# 顺带记非法率（长度错 / 配对不互补），按配对数分层，这是 §6.3 要的那条诊断曲线
# 的 step-0 取值：RL 之后非法率压到接近 0，才是「模型自己学会碱基互补」的证据。
set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"

for M in 2B 9B; do
  echo
  echo "########## 无工具单轮对照：$M ##########"
  "$PY" -I -u harness/run_agentic.py \
    --model models/QW3.5-$M --entry QW35_$M \
    --targets data/rl_pool/dev.jsonl --limit 16 --min-len 30 --max-len 90 \
    --n-per-target 8 --no-tools \
    --max-new-tokens 256 --temperature 1.0 --batch-size 8 \
    --out results/agentic/zeroshot_${M}_notools_${SLURM_JOB_ID}.jsonl --dump-first 2
  echo "rc_$M=$?"
done
echo "end=$(date)"
