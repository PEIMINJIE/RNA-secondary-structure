#!/bin/bash
#SBATCH --job-name=rna_lm_b0
#SBATCH --output=/path/to/RNA/logs/70_lm_b0_%j.out
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --mem=10G
#SBATCH --time=01:00:00

# #1：预算轴的 B=0 左端点。
#
# 为什么这一格值钱：表里每个方法的 solved@B 曲线左端都悬空着 —— 搜索类方法在
# B=0 时无法产出任何东西（它们必须折叠才能挑）。LM 不一样：贪心解码一次推理
# 就出一条序列，选择阶段没得选（只有一条候选），所以**搜索阶段的折叠调用是 0**。
# 这是整张表里唯一一个真实的 B=0 数据点，也是「免费基线」的强口径。
#
# 口径要说死（否则会被当成作弊）：
#   · B=0 指的是**搜索**不花折叠调用。事后用 ViennaRNA 2.8.0 核对解没解出来，
#     那是测量，和其他所有格子一样不计进预算轴。
#   · 约束解码（--constrained_decode）保留 —— 它是方法自带的机制，只看目标结构的
#     配对表，不调用任何折叠。关掉它就不是这个方法了。
#   · GPU 时间单独记一列（#15），不折算进折叠主轴。
#
# 四个 benchmark 一次跑完：每题只出 1 条候选，总 token 量 ≈ ΣL ≈ 27 万，
# 按已标定的 0.1003 ms/(候选·token) 算 ≈ 30 s 纯解码，权重加载才是主要开销。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1

FLAVOR=${FLAVOR:-slrl}
TAG=${TAG:-b0greedy}
BENCHES=${BENCHES:-"v2 v1 taneda29 archiveii"}

OUT=$ROOT/results/campaignV2/lm
mkdir -p "$OUT"

module load cuda/12.8.1 >/dev/null 2>&1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_lm || exit 2
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "host=$(hostname) flavor=$FLAVOR benches=[$BENCHES]"
# #15：显卡型号必须落盘。这一行是该列的唯一来源。
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null

rc_all=0
for B in $BENCHES; do
    STEM=$OUT/${TAG}_${FLAVOR}_${B}
    echo
    echo "===================== $B ====================="
    T0=$(date +%s)
    python -u -I harness/run_lm.py --flavor "$FLAVOR" --bench "$B" \
        --greedy --n-repeats 1 --batch-size 256 \
        --out "${STEM}_decode.jsonl"
    rc=$?
    T1=$(date +%s)
    [ $rc -ne 0 ] && rc_all=$rc
    echo "[$B] decode rc=$rc wall=$((T1 - T0))s -> ${STEM}_decode.jsonl"

    # 自检：每题恰好 1 条，且题数等于 benchmark 全量。贪心解码没有 resume 歧义，
    # 但重投会追加写（上游 "a" 模式），所以每题多于 1 条就说明是重复产物，必须报错
    # 而不是悄悄取第一条 —— 那样会把两次不同代码版本的输出混在一格里。
    STEM_DEC="${STEM}_decode.jsonl" BENCH_NAME="$B" python3 -I - <<'PY'
import json, os, sys
from collections import Counter
ROOT = "/path/to/RNA"
BENCHES = {"v2": "data/eterna100/eterna100_v2.jsonl",
           "v1": "data/eterna100/eterna100_v1.jsonl",
           "taneda29": "data/taneda/taneda29.jsonl",
           "archiveii": "data/archiveii/archiveii1144.jsonl"}
b = os.environ["BENCH_NAME"]
want = {json.loads(l)["id"] for l in open(os.path.join(ROOT, BENCHES[b])) if l.strip()}
p = os.environ["STEM_DEC"]
per, toks = Counter(), 0
for l in open(p):
    if not l.strip():
        continue
    d = json.loads(l)
    s = d.get("designed_sequence") or ""
    if s:
        per[d["id"]] += 1
        toks += len(s)
miss, extra = sorted(want - set(per)), sorted(set(per) - want)
dup = {i: c for i, c in per.items() if c != 1}
print(f"[selfcheck/{b}] 题 {len(per)}/{len(want)}  token {toks:,}")
if miss or extra:
    print(f"[selfcheck/{b}] ❌ 缺 {miss[:20]}{'...' if len(miss) > 20 else ''}；多 {extra[:20]}")
    sys.exit(9)
if dup:
    print(f"[selfcheck/{b}] ❌ 有题不止 1 条候选（重复产物，不能混格）："
          f"{dict(list(dup.items())[:10])}")
    sys.exit(9)
print(f"[selfcheck/{b}] ✅ 每题恰好 1 条")
PY
    cv=$?
    [ $cv -ne 0 ] && rc_all=$cv
done

echo
echo "b0 greedy 全部结束 rc=$rc_all  end=$(date)"
# ⚠️ 日志要过别名清洗：transformers 的告警里会出现真实类名。
# 提交方用 --dependency=afterany 挂 slurm/53_scrub_lm_log.sbatch 扫本作业日志。
exit $rc_all
