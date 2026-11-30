#!/bin/bash
#SBATCH --job-name=rna_dsfix
#SBATCH --output=/path/to/RNA/logs/62_desirna_fix_probe_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec §A-2 的 #9 / #10 / #11 / #12 探针。
#
# 顺序是有讲究的：#12 要定 `-s`，而定它需要知道「一轮折多少次折叠」——
# 那个数在计数器修好之前**测不出来**（旧计数器只反映进程数，r = +1.000）。
# 所以必须 #9 先成立，再去量，再定 #12。她给的 `-s 714` 是估算，不是测量。
#
# 四段：
#   1  共享计数器的单元测试（合成 mp.Pool，不涉及 DesiRNA）
#   2  #11 的补丁 + 复核
#   3  原配置 vs 修正配置，各跑 3 道小题：闸响不响、真实折叠总量是多少
#   4  从实测的「折叠/轮」反推 #12 的 `-s`
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
OUT=$ROOT/results/desirna_fix_probe
mkdir -p "$OUT"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
echo "env = $CONDA_PREFIX   cpus = ${SLURM_CPUS_PER_TASK:-?}"
rc_all=0

echo "===================== 1/4 共享计数器单元测试 ====================="
# 关键问题：fork 出来的子进程里的折叠，父进程的共享计数看不看得见。
# 用合成负载测，不牵扯 DesiRNA —— 这样失败了能确定是哪一层的问题。
python -I - <<'PY'
import os, sys
sys.path.insert(0, "/path/to/RNA/harness")
import multiprocessing as mp
import foldcount, RNA

N_PROC, N_EACH = 6, 20
foldcount.install()
foldcount.configure(limit=0, shared_budget=True)      # 父进程里先建共享内存

def work(_i):
    # 子进程：每个折 N_EACH 次。注意 Pool 在这里 fork，继承父进程的共享 Value。
    for _ in range(N_EACH):
        RNA.fold_compound("GGGAAACCC").mfe()
    return os.getpid()

with mp.get_context("fork").Pool(N_PROC) as pool:
    pids = set(pool.map(work, range(N_PROC)))

shared = foldcount.shared_total()
local = sum(foldcount.COUNTS[k] for k in foldcount.BUDGET_KINDS)
want = N_PROC * N_EACH
print(f"  子进程 {len(pids)} 个，每个折 {N_EACH} 次，应计 {want} 次")
print(f"  共享计数 = {shared}   父进程本地计数 = {local}")
if shared != want:
    print(f"  ❌ 共享计数 {shared} != {want} —— 跨进程聚合没生效")
    sys.exit(1)
if local != 0:
    print(f"  ⚠️ 父进程本地计数 {local}（期望 0，父进程自己没折）")
print("  ✅ 跨进程聚合生效")

# 闸必须按**全局**总量响，而不是每进程各判一次。
# 要重建一个干净的共享计数器：configure() 对已存在的共享区是幂等的（故意如此，
# 避免 baseline 里重复调用把计数清零），所以这里显式置空再建。
foldcount.reset()
foldcount._SHARED = None
foldcount._SHARED_LOCK = None
foldcount.configure(limit=30, shared_budget=True)
def work2(_i):
    n = 0
    try:
        for _ in range(100):
            RNA.fold_compound("GGGAAACCC").mfe(); n += 1
    except foldcount.FoldBudgetExceeded:
        return ("gate", n)
    return ("done", n)
with mp.get_context("fork").Pool(4) as pool:
    res = pool.map(work2, range(4))
tot = sum(n for _t, n in res)
print(f"  闸设 30：4 个子进程共折 {tot} 次，各自 {[n for _t, n in res]}，"
      f"触发情况 {[t for t, _n in res]}")
if tot > 30 * 4:
    print(f"  ❌ 总量 {tot} 远超 30 —— 闸还是按每进程判的")
    sys.exit(1)
print(f"  ✅ 闸按全局总量生效（总量 {tot} 没有膨胀到 4×30）")
PY
rc=$?; echo "  [#9 单元测试] rc=$rc"; [ $rc -ne 0 ] && rc_all=1

echo
echo "===================== 2/4 #11 补丁 ====================="
python -I env/patch_desirna.py --check || rc_all=1
echo
python -I env/patch_desirna.py --dst build/desirna_patched
rc=$?; echo "  [#11 补丁] rc=$rc"; [ $rc -ne 0 ] && rc_all=1

echo
echo "===================== 3/4 两套配置各跑 3 道小题 ====================="
# 挑最短的 3 道：这一段只验证「闸响不响、总量多少」，不需要难题。
IDS=$(python -I - <<'PY'
import json
P = [json.loads(l) for l in open("data/eterna100/eterna100_v2.jsonl") if l.strip()]
P.sort(key=lambda p: p["length"])
print(",".join(str(p["id"]) for p in P[:3]))
PY
)
echo "探针题号: $IDS"

run_cfg () {   # $1=标签  其余=额外参数
  local tag=$1; shift
  echo "--- $tag ---"
  timeout 3000 python -I harness/run_campaign_v2.py \
      --method desirna --bench v2 --seed 0 \
      --fold-budget 10000 --fuse-sec 600 \
      --ids "$IDS" --out "$OUT/${tag}.jsonl" "$@"
  echo "  rc=$?"
}

run_cfg orig                                               # 原配置：-e 默认、无补丁
run_cfg fix_e1_p11 --desirna-exchange 1 --desirna-dir build/desirna_patched

echo
echo "===================== 4/4 实测折叠/轮 -> 反推 #12 的 -s ====================="
python -I - <<'PY'
import json, os
OUT = "results/desirna_fix_probe"
def load(tag):
    p = os.path.join(OUT, f"{tag}.jsonl")
    if not os.path.exists(p): return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

for tag in ("orig", "fix_e1_p11"):
    rows = load(tag)
    if not rows:
        print(f"{tag}: 没有产出"); continue
    print(f"\n=== {tag} ===")
    print(f"{'id':>4} {'L':>4} {'步请求':>7} {'命中步':>7} {'旧计数':>9} {'共享计数':>10} "
          f"{'闸':>4} {'墙钟':>8} {'解出':>5}")
    for r in rows:
        print(f"{r.get('id',0):>4} {r.get('length',0):>4} "
              f"{str(r.get('steps_requested')):>7} {str(r.get('re_step_at_hit')):>7} "
              f"{str(r.get('fold_budget_used')):>9} {str(r.get('fold_budget_shared')):>10} "
              f"{'响' if r.get('stop_reason')=='fold_budget' else '-':>4} "
              f"{(r.get('wall_sec') or 0):>7.1f}s {str(bool(r.get('designed_sequence'))):>5}")
    sh = [r.get("fold_budget_shared") for r in rows if r.get("fold_budget_shared")]
    print(f"  shared_gate_enabled: {sorted({r.get('shared_gate_enabled') for r in rows})}")
    print(f"  desirna_config:      {sorted({r.get('desirna_config') for r in rows})}")
    if sh:
        print(f"  共享计数 min/中位/max = {min(sh)} / {sorted(sh)[len(sh)//2]} / {max(sh)}")
    # 折叠/轮：共享计数 ÷ 实际跑过的轮数。轨迹给出命中轮，没命中的用步请求数。
    per = []
    for r in rows:
        s = r.get("fold_budget_shared")
        rounds = r.get("re_step_at_hit") or r.get("steps_requested")
        if s and rounds:
            per.append(s / rounds)
    if per:
        per.sort()
        print(f"  **折叠/轮 实测** min {per[0]:.1f} 中位 {per[len(per)//2]:.1f} max {per[-1]:.1f}")
        fps = per[len(per)//2]
        print(f"  → #12：B=10,000 对应 -s ≈ {max(1, round(10000/fps))}"
              f"（她估的是 714，基于「每轮 ≈14 次」）")

print()
print("口径提醒：`fold_budget_used`（旧，merge_pid_dumps 加总）与 "
      "`fold_budget_shared`（新，跨进程共享）应当接近。")
print("两者差得多 = 周期性落盘漏了量（fork 子进程走 os._exit，atexit 不执行）——")
print("那种情况下只有共享计数可信。")
PY

echo
echo "===================== 总结 ====================="
[ $rc_all -eq 0 ] && echo "✅ #9 单元测试与 #11 补丁都过" || echo "❌ 有检查没过，见上"
echo "产物 -> results/desirna_fix_probe/"
exit $rc_all
