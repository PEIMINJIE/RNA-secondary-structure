#!/bin/bash
#SBATCH --job-name=rna_ds12
#SBATCH --output=/path/to/RNA/logs/63_desirna_s12_measure_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec #12（定 DesiRNA 的 `-s`）的**真正**测量，以及 #9 两个计数器
# 口径差异的归因。
#
# 为什么要重测：62 号探针第 4 段的算法是循环论证。它把
#     折叠/轮 := 共享计数 / **步请求数**
# 然后  -s := B / (折叠/轮) = B × 步请求数 / 共享计数
# 当共享计数 ≈ B（闸正好响在 B）时，这个式子恒等于步请求数本身。实测打出
# 「-s ≈ 148」而输入正是 148 —— 那不是测量，是把输入抄了一遍。
# 修正配置那一侧同样坏：命中在第 0 轮，`re_step_at_hit or steps_requested`
# 里 0 是假值，于是又回落到 148，给出 -s ≈ 24667 的垃圾数。
#
# 正确测法：**分母必须是实际跑完的轮数**，从轨迹文件读
#     rounds_done = traj_sim_step_max / traj_sim_steps_per_re_step
# 轨迹只在 DesiRNA 活到写它的时候才有。B=10,000 那一轮闸在约 5 轮就响了，
# 进程被打断，traj_path_found=false —— 所以必须把闸让开（B 给到够大）、
# 用 --steps-override 钉死轮数，让它正常跑完再读。
#
# 题目也要换：62 号用的是最短的 3 道（L=12..17），修正配置下它们第 0 轮就解出，
# 一轮都没跑满，分母是 0，什么都测不出来。这里改用中长题。
#
# 四段：
#   1  #9 计数器口径归因（合成实验，不涉及 DesiRNA）
#   2  原文配置：钉死 20 轮，让闸，测折叠/轮
#   3  修正配置（-e 1 + #11 补丁）：同上
#   4  由实测折叠/轮 反推 B=10,000 对应的 -s，并与她估的 714 对照
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
OUT=$ROOT/results/desirna_s12_measure
mkdir -p "$OUT"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
echo "env = $CONDA_PREFIX   cpus = ${SLURM_CPUS_PER_TASK:-?}"
rc_all=0

ROUNDS=20                 # 钉死的 RE 轮数（--steps-override）
BIG=100000000             # 让闸够不着：这一段测的是「一轮多少折叠」，不是预算行为

echo "===================== 1/4 两个计数器为什么不一致 ====================="
# 62 号探针留下的异常：同一次运行里
#   修正配置  fold_budget_used = 80    fold_budget_shared = 60    （旧 > 新，差 20）
#   原文配置  fold_budget_used = 6847  fold_budget_shared = 10001  （旧 < 新，差 3154）
# 两个方向相反 —— 所以不可能是同一个原因，至少有两个机制。
# 假设 A（旧计数**虚高**）：fork 复制父进程当前的 COUNTS，子进程不是从 0 起步，
#        于是 merge_pid_dumps 把父进程 fork 前的那一段，按子进程个数重复加了。
# 假设 B（旧计数**虚低**）：fork 子进程走 os._exit，atexit 不执行，最后一段没落盘。
# 下面把 A 单独做出来：父进程先折 P 次，再 fork N 个各折 C 次的子进程。
#   旧口径期望 = P×(N+1) + N×C      新口径期望 = P + N×C
python -I - <<'PY'
import os, sys, glob, tempfile
sys.path.insert(0, "/path/to/RNA/harness")
import multiprocessing as mp
import foldcount, RNA

P, N, C = 20, 4, 15
d = tempfile.mkdtemp(prefix="cntA_", dir="/tmp")
pref = os.path.join(d, "cnt")
foldcount.install()
foldcount.configure(prefix=pref, flush_every=1, limit=0, shared_budget=True)

for _ in range(P):                      # 父进程 fork 前的那一段
    RNA.fold_compound("GGGAAACCC").mfe()

def work(_i):
    for _ in range(C):
        RNA.fold_compound("GGGAAACCC").mfe()
    foldcount._flush()                  # 显式落盘，模拟正常子进程（排除假设 B）
    return os.getpid()

with mp.get_context("fork").Pool(N) as pool:
    pool.map(work, range(N))
foldcount._flush()

merged = foldcount.merge_pid_dumps(pref)
old = merged["budget_total"]
new = foldcount.shared_total()
true_folds = P + N * C
exp_old_if_A = P * (N + 1) + N * C
print(f"  父进程 fork 前折 {P} 次，{N} 个子进程各折 {C} 次")
print(f"  真实折叠总数            = {true_folds}")
print(f"  共享计数（新口径）      = {new}")
print(f"  pid dump 加总（旧口径） = {old}   （dump 文件 {len(glob.glob(pref + '.*.json'))} 个）")
print(f"  假设 A 预测的旧口径     = P×(N+1) + N×C = {exp_old_if_A}")
ok = True
if new != true_folds:
    print(f"  ❌ 共享计数 {new} != 真实 {true_folds}"); ok = False
else:
    print("  ✅ 共享计数等于真实折叠数")
if old == exp_old_if_A:
    print(f"  ✅ 旧口径虚高 {old - true_folds} = 父进程 fork 前的 {P} 次 × 额外 {N} 份"
          f" —— 假设 A 成立：fork 复制了父进程的计数器")
elif old == true_folds:
    print("  ⚠️ 旧口径这次没虚高 —— 假设 A 不成立，62 号那 20 的差要另找原因"); ok = False
else:
    print(f"  ⚠️ 旧口径 {old} 既不等于 {true_folds} 也不等于 {exp_old_if_A} —— 还有第三个机制"); ok = False
print()
print("  结论要写进报告的部分：`fold_budget_used` 对多进程方法同时受两个"
      "**方向相反**的偏差影响（fork 前缀重复加 / os._exit 丢尾），")
print("  所以它既不是上界也不是下界，偏差大小无法从它本身推出来。")
print("  DesiRNA 的折叠量只能用 `fold_budget_shared`。")
sys.exit(0 if ok else 1)
PY
rc=$?; echo "  [#9 口径归因] rc=$rc"; [ $rc -ne 0 ] && rc_all=1

echo
echo "===================== 2/4 挑题（要够长，别第 0 轮就解出） ====================="
IDS=$(python -I - <<'PY'
import json
P = [json.loads(l) for l in open("data/eterna100/eterna100_v2.jsonl") if l.strip()]
P.sort(key=lambda p: p["length"])
# 取长度分布的中段：既不会第 0 轮解出（那样分母是 0），又能在 20 轮里跑完。
# 另外带一道最短的做对照 —— 它应当第 0 轮就解出，用来验证「分母为 0」这件事
# 是题目性质而不是代码问题。
mid = [p for p in P if 60 <= p["length"] <= 260]
pick = [P[0]] + [mid[i] for i in (0, len(mid) // 3, 2 * len(mid) // 3, len(mid) - 1)]
for p in pick:
    print(f"  id={p['id']:>3}  L={p['length']:>3}  {p.get('name','')}", file=__import__("sys").stderr)
print(",".join(str(p["id"]) for p in pick))
PY
)
echo "探针题号: $IDS"

run_cfg () {   # $1=标签  其余=额外参数
  local tag=$1; shift
  echo "--- $tag ---"
  timeout 10800 python -u -I harness/run_campaign_v2.py \
      --method desirna --bench v2 --seed 0 \
      --fold-budget "$BIG" --fuse-sec 2400 --steps-override "$ROUNDS" \
      --ids "$IDS" --out "$OUT/${tag}.jsonl" "$@"
  echo "  rc=$?"
}

echo
echo "===================== 3/4 两套配置各钉死 $ROUNDS 轮 ====================="
run_cfg orig
run_cfg fix_e1_p11 --desirna-exchange 1 --desirna-dir build/desirna_patched

echo
echo "===================== 4/4 实测折叠/轮 -> #12 的 -s ====================="
ROUNDS=$ROUNDS python -I - <<'PY'
import json, os
OUT = "results/desirna_s12_measure"
ROUNDS = int(os.environ.get("ROUNDS", "20"))
B_TARGET = 10_000
HER_ESTIMATE = 714          # 她在 #12 里给的 -s，依据「配合 -e 1 后每轮 ≈14 次折叠」

def load(tag):
    p = os.path.join(OUT, f"{tag}.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

for tag in ("orig", "fix_e1_p11"):
    rows = load(tag)
    print(f"\n=== {tag} ===")
    if not rows:
        print("  没有产出"); continue
    print(f"{'id':>4} {'L':>4} {'轨迹':>5} {'sim_max':>8} {'每轮sim':>8} "
          f"{'实跑轮数':>9} {'共享折叠':>9} {'折叠/轮':>9} {'命中轮':>7} {'墙钟':>8}")
    per = []
    for r in rows:
        smax = r.get("traj_sim_step_max")
        per_re = r.get("traj_sim_steps_per_re_step")
        hit = r.get("re_step_at_hit")
        sh = r.get("fold_budget_shared")
        # 实跑轮数：轨迹里的最大 sim_step 折算成 RE 轮。+1 因为 sim_step 从 0 起。
        rounds = None
        if smax is not None and per_re:
            rounds = smax / per_re + 1
        fpr = (sh / rounds) if (sh and rounds) else None
        if fpr:
            per.append((fpr, r.get("id"), rounds))
        print(f"{r.get('id',0):>4} {r.get('length',0):>4} "
              f"{str(bool(r.get('traj_path_found'))):>5} {str(smax):>8} {str(per_re):>8} "
              f"{(f'{rounds:.1f}' if rounds else '—'):>9} {str(sh):>9} "
              f"{(f'{fpr:.0f}' if fpr else '—'):>9} {str(hit):>7} "
              f"{(r.get('wall_sec') or 0):>7.1f}s")
    print(f"  stop_reason: {sorted({r.get('stop_reason') for r in rows})}")
    print(f"  desirna_config: {sorted({r.get('desirna_config') for r in rows})}")
    # 分母为 0 的行（第 0 轮解出）测不出折叠/轮，这是题目性质，不是故障 —— 明说。
    zero = [r.get("id") for r in rows if r.get("re_step_at_hit") == 0]
    if zero:
        print(f"  第 0 轮就解出、因而测不出折叠/轮的题: {zero}（预期最短那道在列）")
    if not per:
        print("  ❌ 一道都没测出折叠/轮 —— 题目全在第 0 轮解出或轨迹没写出来，要换题重测")
        continue
    vals = sorted(f for f, _i, _r in per)
    med = vals[len(vals) // 2]
    print(f"  **折叠/轮 实测**（{len(vals)} 道）min {vals[0]:.0f} 中位 {med:.0f} max {vals[-1]:.0f}")
    s_needed = max(1, round(B_TARGET / med))
    print(f"  → B={B_TARGET:,} 能跑完的轮数 ≈ {B_TARGET / med:.1f}")
    print(f"  → #12 的 -s（按中位）= {s_needed}")
    print(f"     她估的是 {HER_ESTIMATE}（≈14 折叠/轮）；实测中位 {med:.0f} 折叠/轮，"
          f"差 {med / 14:.0f}×")
    if tag == "orig":
        print(f"  ⇒ #11 的理由在这里独立成立第二次：原文配置下 B={B_TARGET:,} 只够约 "
              f"{B_TARGET / med:.1f} 轮，而 `% 10` 把第一次「是否解出」的检查放在第 10 轮 —— "
              f"结构上到不了，所以那一格不是同预算的数。")
PY
rc=$?; echo "  [#12 测算] rc=$rc"; [ $rc -ne 0 ] && rc_all=1

echo
echo "===================== 总结 ====================="
[ $rc_all -eq 0 ] && echo "✅ 全过" || echo "❌ 有检查没过，见上"
echo "产物 -> results/desirna_s12_measure/"
exit $rc_all
