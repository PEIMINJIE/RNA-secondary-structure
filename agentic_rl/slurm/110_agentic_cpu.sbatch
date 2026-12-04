#!/bin/bash
# 要求 ①②④ 的 CPU 前置：四件都不需要 GPU，所以放 burst-qos，不占 GPU 池的额度。
#
#   1. 环境实况（两个 env 的 ViennaRNA 版本、DeltaNet kernel 在不在）
#   2. 工具层自测：计费 / 缓存 / 非法过滤 / 解析器 / SOLVED 判定（要求 ②）
#   3. 骨干 Jinja 模板在多轮工具循环下的前缀性质（要求 ②的关键未知量）
#   4. 与五个 benchmark 零重叠的 RL 靶标池（要求 ⑤ 在 RL 路线上的落实）
#
# 为什么第 3 件必须先做：render_sft.py 记过，折叠反馈写成普通 user 轮时
# 模板会剥掉非末轮的 think 块，150 条里 97 条前缀校验失败 —— 多轮 loss mask
# 会**静默**盖错。改成 role:"tool" 之后能不能救回来，只能实测。
# 它决定 rl_drgrpo 是按「一条线性序列」还是「每轮一条独立样本」做反传。
#
#SBATCH --job-name=rna_agent_cpu
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/110_agent_cpu_%j.out

set -uo pipefail
export TMPDIR=/tmp
export TOKENIZERS_PARALLELISM=false
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"

module load conda >/dev/null 2>&1
EVAL=/path/to/.conda/envs/rnad_eval/bin/python
QW=/path/to/venvs/qw35/bin/python

echo
echo "########## 1. 环境实况 ##########"
for P in "$EVAL" "$QW"; do
  echo "--- $P ---"
  "$P" -I -c "
import importlib
for m in ('RNA','transformers','torch','fla','causal_conv1d','jinja2'):
    try:
        mod=importlib.import_module(m); print(f'  {m:14s} {getattr(mod,\"__version__\",\"?\")}')
    except Exception as e: print(f'  {m:14s} -- {type(e).__name__}')
" 2>&1 | grep -v Warning
done

echo
echo "########## 2. 工具层自测（要求 ②）##########"
"$EVAL" -I harness/agent_loop.py --selftest
rc2=$?
echo "rc_selftest=$rc2"

echo
echo "########## 3. Jinja 模板前缀性质（要求 ②）##########"
# venv 继承的 ViennaRNA 可能不是 2.8.0；这一步只用 tokenizer，不折叠，放开版本门。
GEN_V=$("$QW" -I -c "import RNA;print(RNA.__version__)" 2>/dev/null)
export RNA_ALLOW_VERSION="$GEN_V"
echo "（本步 ViennaRNA=$GEN_V，只用 tokenizer 不折叠）"
"$QW" -I harness/template_check.py --model models/QW3.5-2B --entry QW35_2B \
      --out results/template_check_2b.json
rc3=$?
echo "rc_template=$rc3"

echo
echo "########## 4. RL 靶标池：与五个 benchmark 零重叠（要求 ⑤）##########"
unset RNA_ALLOW_VERSION
"$EVAL" -I harness/make_rl_pool.py --n 4000 --n-dev 256 --seed 20261204 \
        --out-dir data/rl_pool
rc4=$?
echo "rc_pool=$rc4"

echo
echo "########## 汇总 ##########"
echo "工具层自测 rc=$rc2   模板前缀 rc=$rc3   靶标池 rc=$rc4"
[ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ] && [ "$rc4" -eq 0 ] \
  && echo "✅ 三件前置全过，可以开 GPU 作业" \
  || echo "❌ 有前置没过，GPU 作业先别投"
echo "DONE_MARKER_110  end=$(date)"
