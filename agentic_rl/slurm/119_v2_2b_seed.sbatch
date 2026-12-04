#!/bin/bash
#SBATCH --job-name=v2_2bseed
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/119_v2_2b_seed_%j.out

# 条件 B：再加「开场给合法起始序列」的脚手架
#
# 三个条件各占一张卡，互为对照 —— 把「提示/循环修好了」和「给了起始序列」
# 这两件事分开，否则无法归因：
#   118  2B  scaffold=none  新提示 + noop 续轮   ← 只改提示和循环
#   119  2B  scaffold=seed  同上 + 开场给起始序列 ← 再加脚手架
#   120  9B  scaffold=seed  同上，换大骨干        ← 尺寸效应
#
# 第一轮（111/112/113）的实测结论：两个尺寸零样本**都写不出长度正好 L 的序列**
# （2B 无工具时 181/192 给了答案、只有 1 条长度对；9B 一条都没给出来），
# 于是 RL 的 step-0 每条 rollout 同样失败、组内 reward 全同、
# DAPO 的 Dynamic Sampling 把每个组都丢掉 —— 训练没有信号。
# 所以这一轮先修环境侧，而不是去调 RL 超参。
set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/RNA || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
module load cuda/12.8.1 >/dev/null 2>&1 || true
PY=/path/to/venvs/qw35/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"

"$PY" -I -u harness/run_agentic.py \
  --model models/QW3.5-2B --entry QW35_2B \
  --targets data/rl_pool/dev.jsonl --limit 24 --min-len 30 --max-len 90 \
  --n-per-target 2 --max-turns 6 --budget 30 --scaffold seed \
  --max-new-tokens 768 --temperature 1.0 --batch-size 8 \
  --out results/agentic/v2_v2_2bseed_${SLURM_JOB_ID}.jsonl --dump-first 3
rc=$?
echo "rc=$rc end=$(date)"
exit $rc
