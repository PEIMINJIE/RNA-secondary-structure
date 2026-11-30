#!/bin/bash
#SBATCH --job-name=rna_lm_b0_ver
#SBATCH --output=/path/to/RNA/logs/72_b0_verify_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23

# #1 的判分：把贪心解码产物组装成 budget=0 的 campaign 行，再做权威重验证。
# GPU 侧的量（#15）从 70 号作业的日志里取，原样钉进行里：
#   显卡 NVIDIA B200 183359 MiB driver 580.196.07（logs/70_lm_b0_53284338.out）
#   解码墙钟 v2 33s / v1 18s / taneda29 17s / archiveii 26s
# 这四个数包含权重加载（每个 benchmark 各加载一次），所以是**上界**而不是纯解码时间；
# 纯解码按已标定的 0.0711 ms/(候选·token) 算，四格合计 ΣL≈27.3 万 token × 1 条 ≈ 19 s。
# 报告里要写上界这件事，别让人以为 33 s 全花在生成上。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
OUT=$ROOT/results/campaignV2/lm
GPU="NVIDIA B200 183359MiB driver580.196.07"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2

declare -A WALL=( [v2]=33 [v1]=18 [taneda29]=17 [archiveii]=26 )

rc_all=0
for B in v2 v1 taneda29 archiveii; do
    STEM=$OUT/b0greedy_slrl_${B}
    echo
    echo "===================== $B ====================="
    python -u -I harness/lm_b0_rows.py --decode "${STEM}_decode.jsonl" --bench "$B" \
        --flavor slrl --gpu "$GPU" --decode-wall-sec "${WALL[$B]}" \
        --out "${STEM}.jsonl" || { rc_all=1; continue; }
    python -u -I harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
        --provenance "${STEM}.provenance.json" || { rc_all=1; continue; }
done

echo
echo "===================== B=0 汇总 ====================="
OUT="$OUT" python3 -I - <<'PY'
import json, os
O = os.environ["OUT"]
TOT = {"v2": 100, "v1": 100, "taneda29": 29, "archiveii": 1144}
print(f"{'benchmark':>12} {'题数':>6} {'MFE 命中':>9} {'uMFE 命中':>10} {'命中率':>8}")
for b, n in TOT.items():
    p = os.path.join(O, f"b0greedy_slrl_{b}.verified.jsonl")
    if not os.path.exists(p):
        print(f"{b:>12}  缺 {p}")
        continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    mfe = sum(1 for r in rows if r.get("mfe_hit"))
    umfe = sum(1 for r in rows if r.get("umfe_hit"))
    bad = [r["id"] for r in rows if r.get("fold_budget_used")]
    print(f"{b:>12} {len(rows):>6} {mfe:>9} {umfe:>10} {100.0*mfe/len(rows):>7.1f}%")
    if bad:
        print(f"{'':>12}  ⚠️ 有 {len(bad)} 行的 fold_budget_used 不是 0 —— B=0 口径被破坏")
print()
print("口径：B=0 指搜索阶段零折叠调用（贪心解码只出 1 条候选，无可挑选）。")
print("      事后 ViennaRNA 2.8.0 核对属测量，与其他格子一样不计入预算轴。")
print("      贪心是确定性的 → 无 seed 方差（std=0 by construction，不是单 seed 抽样）。")
PY

echo "end=$(date)  rc=$rc_all"
exit $rc_all
