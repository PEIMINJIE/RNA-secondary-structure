#!/bin/bash
#SBATCH --job-name=rna_sdthr
#SBATCH --output=/path/to/RNA/logs/65_sd_thread_scaling_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23

# k=50 配置下 SamplingDesign 的线程标定。
#
# 动机：k=2500 时 32 个 OpenMP 线程每个分到约 78 个样本；k=50 时每个只分到约 1.5 个，
# 并行效率必然很差 —— 这也解释了为什么 50× 的步数只换来 2× 的墙钟。
# 如果 8 线程的墙钟和 32 线程差不多，那 k=50 全量的核时能从 784 降到约 200，
# 而且 8 核任务比 32 核任务好调度得多（现在 119 个 32 核任务只拿到 4 个并发）。
#
# 但省钱不是唯一的问题。**必须同时查「改线程数会不会改结果」**：
# SamplingDesign 走 omp_set_num_threads，采样在并行区里做。如果每线程各有 RNG，
# 线程数就会改采样流 → 同一个 seed 出不同的设计。NEMO 就是因为 RNG 非线程安全
# 才被钉死 OMP_NUM_THREADS=1（spec §6）。
# 所以这里逐题逐线程比**设计序列本身**是否逐字节相同。不同的话，线程数就是
# 实验条件的一部分，不能在跑着的全量中途改 —— 省下的核时不值这个代价。
#
# 做法：一个 32 核作业内部改 SLURM_CPUS_PER_TASK（run_campaign_v2 从它读
# --num_threads），其余一切不变。同题、同 seed、同 B、同 k。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
OUT=$ROOT/results/sd_thread_scaling
mkdir -p "$OUT"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_sd || exit 2
echo "env = $CONDA_PREFIX   分配到的核 = ${SLURM_CPUS_PER_TASK:-?}"

# 和 61 号探针同一批题（覆盖长度分布），这样两个探针的数能互校
IDS=$(python -I - <<'PY'
import json
P = [json.loads(l) for l in open("data/eterna100/eterna100_v2.jsonl") if l.strip()]
P.sort(key=lambda p: p["length"])
n = len(P)
pick = [P[0], P[n // 4], P[n // 2], P[3 * n // 4], P[n - 2], P[n - 1]]
print(",".join(str(p["id"]) for p in pick))
PY
)
echo "探针题号: $IDS"

ALLOC=${SLURM_CPUS_PER_TASK:-32}
for T in 32 16 8 4; do
  echo
  echo "===================== $T 线程 ====================="
  # run_campaign_v2 从 SLURM_CPUS_PER_TASK 读 --num_threads，这里逐次覆盖。
  # 分配的核始终是 $ALLOC，所以 4 线程那一轮不是「只有 4 核可用」，
  # 测的是**线程数**的效应而不是机器变小 —— 这正是我们要的那个变量。
  SLURM_CPUS_PER_TASK=$T python -u -I harness/run_campaign_v2.py \
      --method samplingdesign --bench v2 --seed 0 \
      --fold-budget 10000 --fuse-sec 3600 --sd-sample-size 50 \
      --ids "$IDS" --out "$OUT/t${T}.jsonl"
  echo "  rc=$?"
done

echo
echo "===================== 汇总：墙钟、核时、以及结果是否改变 ====================="
ALLOC=$ALLOC python -I - <<'PY'
import json, os

OUT = "results/sd_thread_scaling"
THREADS = [32, 16, 8, 4]
ALLOC = int(os.environ.get("ALLOC", "32"))

def load(t):
    p = os.path.join(OUT, f"t{t}.jsonl")
    if not os.path.exists(p):
        return {}
    return {json.loads(l)["id"]: json.loads(l)
            for l in open(p, encoding="utf-8") if l.strip()}

data = {t: load(t) for t in THREADS}
have = [t for t in THREADS if data[t]]
if not have:
    print("没有产出"); raise SystemExit(2)
ids = sorted(set().union(*(set(data[t]) for t in have)))
ref = have[0]

print(f"{'id':>4} {'L':>4} " + " ".join(f"{str(t) + '线程墙钟':>12}" for t in have))
tot = {t: 0.0 for t in have}
for pid in ids:
    row = f"{pid:>4} {data[ref].get(pid, {}).get('length', 0):>4} "
    for t in have:
        w = (data[t].get(pid) or {}).get("wall_sec")
        tot[t] += (w or 0.0)
        row += f"{(f'{w:.1f}s' if w is not None else '—'):>12} "
    print(row)
print()
print(f"{'线程':>5} {'总墙钟':>10} {'相对 32 线程':>13} {'线程×墙钟':>12} "
      f"{'全量外推核时':>14}")
base = tot[ref] if tot[ref] else 1.0
# 全量外推：61 号探针量到原配置 k=2500 全量是 492 核时（按 cpus=32 记账）。
# 这 6 道题在 32 线程 k=50 下的墙钟 / 它们在 k=2500 下的墙钟 = 墙钟比，
# 这里直接用线程×墙钟的比例缩放 784（已标定的 k=50 全量核时）。
CAL_CORE_H = 784.0
for t in have:
    ch = t * tot[t]
    print(f"{t:>5} {tot[t]:>9.1f}s {tot[t] / base:>12.2f}× {ch:>11.0f} "
          f"{CAL_CORE_H * ch / (ref * base):>13.0f}")
print()
print(f"注：分配的核始终是 {ALLOC}，所以上面测的是线程数的效应，不是机器大小。")
print("「全量外推核时」= 已标定的 784 核时 × (线程×墙钟) 的相对值。")

print()
print("=== 结果是否随线程数改变（这一条比省钱重要）===")
print(f"{'id':>4} " + " ".join(f"{'t' + str(t):>8}" for t in have) + "   判定")
all_same = True
for pid in ids:
    seqs = [(data[t].get(pid) or {}).get("designed_sequence") for t in have]
    ps = [(data[t].get(pid) or {}).get("p_target_selfreport")
          or (data[t].get(pid) or {}).get("p_target") for t in have]
    uniq = {s for s in seqs if s}
    same = len(uniq) <= 1
    all_same &= same
    mark = "相同" if same else "**不同**"
    print(f"{pid:>4} " + " ".join(f"{(s or '—')[:8]:>8}" for s in seqs) + f"   {mark}")
    if not same:
        print(f"       自报 p: {ps}")
if all_same:
    print()
    print("✅ 全部逐字节相同 —— 线程数不进入实验条件，可以当纯资源旋钮调。")
else:
    print()
    print("❌ 设计随线程数变 —— 线程数是实验条件的一部分。")
    print("   那就**不能**为了省核时在跑着的全量中途改线程数：")
    print("   同一个格子里前后用不同线程数，格子内部就不自洽了。")
    print("   要改只能整格重跑，并且把线程数写进 provenance。")
PY
rc=$?
echo
echo "产物 -> results/sd_thread_scaling/   rc=$rc"
exit 0
