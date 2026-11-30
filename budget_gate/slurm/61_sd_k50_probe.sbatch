#!/bin/bash
#SBATCH --job-name=rna_sdk50p
#SBATCH --output=/path/to/RNA/logs/61_sd_k50_probe_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec §A-1 #2 的配对探针：同一批题，原文配置 (k=2500, 4 步) vs
# 预算受限配置 (k=50, 200 步)，折叠预算**完全相同**（都是 10,000）。
#
# 为什么要先探再跑全量：总折叠量守恒不等于墙钟守恒 —— 200 步的 softmax 更新和
# 线程同步次数是 4 步的 50 倍。全量是 4 个 benchmark、3,208 次运行 × 64 核，
# 猜错一个量级就是几千核时的差别。所以先在覆盖长度分布的 6 道题上实测，再外推。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
OUT=$ROOT/results/sd_k50_probe
mkdir -p "$OUT"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_sd || conda activate rnad_eval || exit 2
echo "env = $CONDA_PREFIX   cpus = ${SLURM_CPUS_PER_TASK:-?}"

echo "===================== 1/4 原配置这一轮花了多少（读已有结果） ====================="
python -I - <<'PY'
import json, glob, statistics, collections
tot = collections.defaultdict(list)
for f in sorted(glob.glob("results/campaignV2/samplingdesign_*_B10000/seed*_chunk*.jsonl")):
    bench = f.split("samplingdesign_")[1].split("_B10000")[0]
    for ln in open(f, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        try: r = json.loads(ln)
        except Exception: continue
        w = r.get("wall_sec")
        if w: tot[bench].append((r.get("length") or 0, w, r.get("cpus") or 64))
print(f"{'benchmark':<12} {'运行数':>6} {'墙钟中位':>9} {'墙钟总和':>11} {'核时':>9}")
gt = 0.0
for b, v in sorted(tot.items()):
    s = sum(x[1] for x in v); ch = sum(x[1]*x[2] for x in v)/3600
    gt += ch
    print(f"{b:<12} {len(v):>6} {statistics.median(x[1] for x in v):>8.1f}s "
          f"{s/3600:>10.2f}h {ch:>8.1f}")
print(f"{'合计':<12} {'':>6} {'':>9} {'':>11} {gt:>8.1f} 核时  ← 原配置实际花掉的")
PY

echo
echo "===================== 2/4 挑覆盖长度分布的 6 道题 ====================="
IDS=$(python -I - <<'PY'
import json
P = [json.loads(l) for l in open("data/eterna100/eterna100_v2.jsonl") if l.strip()]
P.sort(key=lambda p: p["length"])
# 最短、四分位、中位、三四分位、次长、最长 —— 长题主导总代价，必须进探针
idx = [0, len(P)//4, len(P)//2, 3*len(P)//4, len(P)-2, len(P)-1]
sel = [P[i] for i in sorted(set(idx))]
print(",".join(str(p["id"]) for p in sel))
import sys
for p in sel:
    print(f"  id={p['id']:>3}  L={p['length']:>3}  {p.get('name','')}", file=sys.stderr)
PY
)
echo "探针题号: $IDS"

run_one () {   # $1=标签  $2=额外参数
  local tag=$1; shift
  local t0=$(date +%s)
  python -I harness/run_campaign_v2.py \
      --method samplingdesign --bench v2 --seed 0 \
      --fold-budget 10000 --fuse-sec 3600 \
      --ids "$IDS" --out "$OUT/${tag}.jsonl" "$@"
  local rc=$?
  echo "  [$tag] rc=$rc  墙钟 $(( $(date +%s) - t0 ))s"
  return 0
}

echo
echo "===================== 3/4 两套配置各跑一遍（同一批题） ====================="
echo "--- A 原文配置 k=2500（4 步）---"
run_one orig_k2500
echo "--- B 预算受限 k=50（200 步）---"
run_one bl_k50 --sd-sample-size 50

echo
echo "===================== 4/4 配对比较 + 全量外推 ====================="
python -I - <<'PY'
import json, os, statistics
OUT = "results/sd_k50_probe"
def load(tag):
    p = os.path.join(OUT, f"{tag}.jsonl")
    if not os.path.exists(p): return {}
    d = {}
    for ln in open(p, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            r = json.loads(ln); d[r["id"]] = r
    return d
A, B = load("orig_k2500"), load("bl_k50")
if not A or not B:
    print("⚠️ 有一边没产出，无法比较"); raise SystemExit(1)

print(f"{'id':>4} {'L':>4} | {'A 步数':>7} {'A 样本':>7} {'A 墙钟':>8} {'A 自报p':>10} "
      f"| {'B 步数':>7} {'B 样本':>7} {'B 墙钟':>8} {'B 自报p':>10} | {'墙钟比':>7}")
ratios = []
for pid in sorted(set(A) & set(B)):
    a, b = A[pid], B[pid]
    aw, bw = a.get("wall_sec") or 0, b.get("wall_sec") or 0
    r = bw / aw if aw else None
    if r: ratios.append((a.get("length") or 0, r))
    print(f"{pid:>4} {a.get('length',0):>4} | {str(a.get('steps_done')):>7} "
          f"{str(a.get('sd_sample_size')):>7} {aw:>7.1f}s {str(a.get('gen_reported_prob'))[:10]:>10} "
          f"| {str(b.get('steps_done')):>7} {str(b.get('sd_sample_size')):>7} "
          f"{bw:>7.1f}s {str(b.get('gen_reported_prob'))[:10]:>10} "
          f"| {('%.2f' % r) if r else '—':>7}×")

# 预算守恒检查：这是 #2 能不能算「同预算」的前提
print()
for tag, D in (("A 原文", A), ("B k=50", B)):
    fb = [r.get("fold_budget_used") for r in D.values() if r.get("fold_budget_used")]
    req = {r.get("sd_sample_size_requested") for r in D.values()}
    got = {r.get("sd_sample_size") for r in D.values()}
    print(f"{tag}: fold_budget_used = {sorted(set(fb))}  请求 k={req}  上游实际 k={got}")
print("→ 两边的 fold_budget_used 必须相等，否则这不是同预算比较，#2 的前提就不成立。")

if ratios:
    med = statistics.median(r for _l, r in ratios)
    long_r = [r for l, r in ratios if l >= 200]
    print()
    print(f"墙钟比中位 {med:.2f}×" + (f"；长题(L≥200) 中位 {statistics.median(long_r):.2f}×"
                                      if long_r else ""))
    # 全量外推：用原配置的实测核时乘以墙钟比
    import glob, collections
    ch = 0.0
    for f in sorted(glob.glob("results/campaignV2/samplingdesign_*_B10000/seed*_chunk*.jsonl")):
        for ln in open(f, encoding="utf-8"):
            ln = ln.strip()
            if not ln: continue
            try: r = json.loads(ln)
            except Exception: continue
            if r.get("wall_sec"):
                ch += r["wall_sec"] * (r.get("cpus") or 64) / 3600
    worst = max(r for _l, r in ratios)
    print(f"全量 4 个 benchmark 重跑的外推代价：{ch * med:,.0f} 核时"
          f"（按最坏比 {worst:.2f}× 则 {ch * worst:,.0f} 核时）")
    print(f"参照：原配置那一轮实测 {ch:,.0f} 核时。")
PY
echo
echo "探针产物 -> results/sd_k50_probe/"
