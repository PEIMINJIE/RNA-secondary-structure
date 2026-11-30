#!/bin/bash
#SBATCH --job-name=rna_lm_b10k_tan
#SBATCH --output=/path/to/RNA/logs/71_b10k_taneda_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23

# #16 的 Rfam-Taneda 那一格：**零 GPU**。
#
# 为什么不用生成：盘上 full_slrl_taneda29_decode.jsonl 每题已有 16,000 条候选
# （= §C-4 定的 16 seed × 每 seed 1,000）。要一次 B=10,000 的运行只需要 10,000 条，
# 已经够了。lm_select.py 的切片是 cand[pid][s_i*N : (s_i+1)*N]（harness/lm_select.py:99），
# 多出来的候选直接忽略，所以 --n-repeats 10000 --n-seeds 1 就是「取前 10,000 条」。
# 采样是 i.i.d.，前 10,000 条和重新生成 10,000 条在分布上等价。
#
# 这一格的 seed 数因此是 1，不是 §C-4 定的 16 ——
# 16 seed × B=10,000 要每题 160,000 条，缺的 144,000 条值 22.6 GPU 时。报的时候必须写明。
#
# 不跑曲线：full_slrl_taneda29_curve.json 是在整个 16,000 池上算的，
# 已经覆盖 N=10,000（而且显示 N=5,000→10,000 解出题数不动，都是 24/29）。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1

OUT=$ROOT/results/campaignV2/lm
SRC=$OUT/full_slrl_taneda29_decode.jsonl
STEM=$OUT/b10k_slrl_taneda29
N=10000

[ -f "$SRC" ] || { echo "❌ 缺 $SRC"; exit 1; }
echo "host=$(hostname) src=$(basename "$SRC") ($(wc -l < "$SRC") 行) N=$N seeds=1"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1

# 前置核对：每题候选数必须 ≥ N，否则切片会悄悄给出短块（lm_select 不会报错，
# 它只是 slice 到头为止）—— 那样这一格的预算就不是 10,000 而说不清是多少。
conda activate rnad_eval >/dev/null 2>&1 || exit 2
SRC="$SRC" N=$N python3 -I - <<'PY'
import json, os, sys
from collections import Counter
per = Counter()
for ln in open(os.environ["SRC"]):
    ln = ln.strip()
    if not ln:
        continue
    d = json.loads(ln)
    if (d.get("designed_sequence") or "").strip():
        per[d["id"]] += 1
N = int(os.environ["N"])
short = {i: c for i, c in per.items() if c < N}
v = sorted(per.values())
print(f"[pre] 题 {len(per)}，每题候选 min {v[0]} / 中位 {v[len(v)//2]} / max {v[-1]}")
if short:
    print(f"[pre] ❌ 候选数不足 {N} 的题：{short}")
    sys.exit(9)
print(f"[pre] ✅ 每题候选 ≥ {N}，切前 {N} 条是满块")
PY
[ $? -ne 0 ] && { echo "前置核对失败，停"; exit 9; }

echo "=== 1. best-of-N 选择（B=10,000，1 seed）==="
conda deactivate 2>/dev/null
conda activate rnad_lm || exit 2
python -u -I harness/lm_select.py --decode "$SRC" --bench taneda29 \
    --n-repeats $N --n-seeds 1 --flavor slrl \
    --out "${STEM}.jsonl" || exit $?

echo "=== 2. 统一重验证（ViennaRNA 2.8.0）==="
conda deactivate 2>/dev/null
conda activate rnad_eval || exit 2
python -u -I harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
    --provenance "${STEM}.provenance.json" || exit $?

echo "=== 3. 和 B=1,000 那一格对比 ==="
STEM="$STEM" OUT="$OUT" python3 -I - <<'PY'
import json, os
def rate(p):
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    mfe = sum(1 for r in rows if r.get("mfe_hit"))
    umfe = sum(1 for r in rows if r.get("umfe_hit"))
    return len(rows), mfe, umfe
old = rate(os.path.join(os.environ["OUT"], "full_slrl_taneda29.verified.jsonl"))
new = rate(os.environ["STEM"] + ".verified.jsonl")
print(f"  B=1,000  × 16 seed : {old}")
print(f"  B=10,000 ×  1 seed : {new}")
print("  （行数不同是 seed 数不同，不是漏跑。解出题数要按「题」去重后比。）")
# 按题去重：16 seed 的那格取「任一 seed 命中」= 并集口径，和单 seed 不可直接比，
# 所以这里把两种口径都打出来，交给报告层挑。
for tag, p in (("B=1,000×16", os.path.join(os.environ["OUT"], "full_slrl_taneda29.verified.jsonl")),
               ("B=10,000×1", os.environ["STEM"] + ".verified.jsonl")):
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    byid = {}
    for r in rows:
        byid.setdefault(r["id"], []).append(bool(r.get("mfe_hit")))
    uni = sum(1 for v in byid.values() if any(v))
    mean = sum(sum(v) / len(v) for v in byid.values())
    print(f"  {tag:>12}: 题 {len(byid)}  并集命中 {uni}  seed 均值 {mean:.1f}")
PY

echo "end=$(date)"
