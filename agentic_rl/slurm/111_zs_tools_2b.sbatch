#!/bin/bash
#SBATCH --job-name=rna_zs2b
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/111_zs_tools_2b_%j.out

# 要求 ②（Agentic Tool + 骨干 Jinja 模板）的闸门实验 —— 2B，单卡。
#
# 回答的问题只有一个：**没做过 SFT 的 post-trained 骨干，拿到 5 个工具声明后会不会用？**
# 要求 ① 规定不做 SFT，所以 RL 的 step-0 策略就是骨干本身。它要是零样本连一次
# 合法的 <tool_call> 都发不出来，Dr.GRPO 的组内 reward 会全同、DAPO 的 Dynamic
# Sampling 把整个 batch 丢掉，训练根本起不来 —— 那时候该改 prompt / 工具描述，
# 而不是去调 RL 超参。所以这一步必须先于 ④。
#
# 靶标用 data/rl_pool/dev.jsonl：生成式来源、与五个 benchmark 实测零重叠（要求 ⑤）。
# 刻意**不**碰 benchmark —— 方法还没定型就去跑评测集，等于提前把评测集用掉。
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

# venv 的 ViennaRNA 是从 system-site-packages 继承来的，可能不是项目钉死的 2.8.0。
# 不悄悄放行：先打印，再显式放开，并把实际版本记进日志。
GEN_V=$("$PY" -I -c "import RNA;print(RNA.__version__)")
echo "ViennaRNA=$GEN_V（项目钉死 2.8.0；本作业的折叠都在 episode 内部，口径以此版本为准）"
export RNA_ALLOW_VERSION="$GEN_V"

echo
echo "########## 零样本 agentic rollout：2B + 5 个工具 ##########"
"$PY" -I -u harness/run_agentic.py \
  --model models/QW3.5-2B --entry QW35_2B \
  --targets data/rl_pool/dev.jsonl --limit 24 --min-len 30 --max-len 90 \
  --n-per-target 2 --max-turns 5 --budget 30 \
  --max-new-tokens 512 --temperature 1.0 --batch-size 8 \
  --out results/agentic/zeroshot_2b_tools_${SLURM_JOB_ID}.jsonl --dump-first 3
rc=$?
echo "rc=$rc end=$(date)"
exit $rc
