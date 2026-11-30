#!/bin/bash
#SBATCH --job-name=rna_sdcnt
#SBATCH --output=/path/to/RNA/logs/80_sd_foldcount_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:50:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec #6：给 SamplingDesign 加折叠调用计数器，并证明它是**纯测量**。
#
# 为什么非插桩不可（这条值得写进报告）：
#   campaign 里 SamplingDesign 的折叠数是 `wall ÷ 标定单次 mfe 耗时` 估出来的
#   （run_campaign.py:219-223 自己标了 "估计值"），而不是测量。而它的真实折叠数
#   **原理上无法解析推导**：Sampling.cpp:60-98 对 sample_size=2500 条采样序列折叠，
#   但外面套了一层跨步共享的 `samples_cache`（上限 CACHE_LIMIT）。真实折叠数 =
#   缓存未命中数 —— 早期分布弥散，未命中≈2500；后期分布收紧，未命中远少于 2500。
#   这个衰减曲线依赖题目和随机种子，只能测。
#
# 这个作业做三件事：
#   1. 编译插桩版到 bin/main_cnt（**不碰 bin/main**，官方版留着跑 #18 的参考列）
#   2. 保真度检查：同种子、同步数、单线程下，官方版与插桩版的 Best Design 必须逐字节
#      相同。不相同就说明计数器改了行为，整个插桩作废。
#   3. 量出每步的真实折叠数 → #7 的闸放在步边界会超额多少，有了这个数才能定。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
SD=$ROOT/third_party/samplingdesign
cd "$SD" || exit 1

STEPS=${STEPS:-10}
SEED=${SEED:-1}

echo "host=$(hostname)  cpus=${SLURM_CPUS_PER_TASK:-?}  steps=$STEPS  seed=$SEED"
echo "上游 commit: $(git rev-parse --short HEAD 2>/dev/null)"
echo

echo "=== 0. 改动清单（上游代码，必须可审计）==="
git diff --stat 2>&1
echo

echo "=== 1. 编译插桩版 -> bin/main_cnt ==="
# 和 Makefile 的 `main` 目标同参数，只换输出名
T0=$(date +%s)
g++ src/main.cpp -std=c++17 -O3 -fopenmp -Dlpv -DSPECIAL_HP -o bin/main_cnt 2>&1 | tail -30
rc=${PIPESTATUS[0]}
echo "[timing] 编译 $(( $(date +%s) - T0 )) s  rc=$rc"
if [ $rc -ne 0 ] || [ ! -x bin/main_cnt ]; then
    echo "❌ 编译失败"; exit 1
fi
ls -la bin/
echo

echo "=== 2. 取两道短题做保真度检查 ==="
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval >/dev/null 2>&1 || exit 2

mapfile -t TARGETS < <(python3 -I - <<'PY'
import json, os, sys
# BENCHES 里是相对 ROOT 的路径，而这个作业 cd 在 third_party/samplingdesign，
# 所以必须先回 ROOT（上一版就是栽在这里）。
os.chdir("/path/to/RNA")
sys.path.insert(0, "/path/to/RNA/harness")
from run_campaign_v2 import BENCHES
rows = [json.loads(l) for l in open(BENCHES["taneda29"]) if l.strip()]
# 字段是 target_structure / length（不是 target）
rows.sort(key=lambda r: r["length"])
for r in rows[:2]:
    print(f"{r['id']}\t{r['length']}\t{r['target_structure']}")
PY
)
[ ${#TARGETS[@]} -eq 2 ] || { echo "❌ 没取到两道题"; exit 3; }

for t in "${TARGETS[@]}"; do
    echo "  题 $(echo "$t" | cut -f1)  L=$(echo "$t" | cut -f2)"
done
echo

# 注意参数名：包装器定义的是 `num_threads`（main:56），**没有** `num_thread`。
# harness/run_campaign.py:189 传的是 `--num_thread 1` —— 这一条单独记进报告去查，
# 这里用规范名。单线程是为了去掉 samples_cache 的并发竞争，让运行可重复。
SDARGS=(--step "$STEPS" --num_threads 1 --seed "$SEED")
echo "调用参数: ${SDARGS[*]}"
echo

run_sd () {  # $1=二进制名 $2=输出文件 $3=靶标
    SD_EXE="bin/$1" python3 -u ./main "${SDARGS[@]}" <<<"$3" > "$2" 2>&1
}

FAIL=0
for t in "${TARGETS[@]}"; do
    PID=$(echo "$t" | cut -f1); L=$(echo "$t" | cut -f2); TGT=$(echo "$t" | cut -f3)
    echo "--- 题 $PID (L=$L) ---"
    A1="$TMPDIR/sd_A1_$$.txt"; A2="$TMPDIR/sd_A2_$$.txt"; B="$TMPDIR/sd_B_$$.txt"

    # A/A 对照：官方版跑两遍。**必须先过这一关** —— 没有它的话，官方 vs 插桩
    # 一旦不一致就无法区分「插桩改了行为」和「程序本身不可重复」。
    T0=$(date +%s); run_sd main     "$A1" "$TGT"; WA1=$(( $(date +%s) - T0 ))
    T0=$(date +%s); run_sd main     "$A2" "$TGT"; WA2=$(( $(date +%s) - T0 ))
    T0=$(date +%s); run_sd main_cnt "$B"  "$TGT"; WB=$((  $(date +%s) - T0 ))

    bestof () { command grep -m1 "Best Design:" "$1" | sed 's/^ *//'; }
    echo "  [官方 A1] ${WA1}s  $(bestof "$A1")"
    echo "  [官方 A2] ${WA2}s  $(bestof "$A2")"
    echo "  [插桩 B ] ${WB}s  $(bestof "$B")"

    # 上一版的判据是「整份 stdout 逐字节相同」，结果 A/A 就不过 —— 因为输出里有
    # 墙钟字段（每步的 `time:` 和末尾的 `Total Time:`），两次跑永远不会一样。
    # 那不是「程序不可重复」，是判据写错了。这里先把计时字段规范化掉，
    # 并且**把原始差异打出来**，不靠猜。
    norm () { command grep -v "^CNT:" "$1" \
              | sed -E 's/time: [0-9.e+-]+/time: <T>/g; s/Total Time: [0-9.e+-]+/Total Time: <T>/g'; }

    echo "  [A/A 原始差异] 行数 $(diff "$A1" "$A2" | command grep -c '^[<>]')，前 6 行:"
    diff "$A1" "$A2" | head -6 | sed 's/^/      /'

    if ! diff <(norm "$A1") <(norm "$A2") >/dev/null 2>&1; then
        echo "  ⚠️ 规范化计时后 A/A 仍不一致 → 程序确实不可重复，保真度判据对它无定义"
        diff <(norm "$A1") <(norm "$A2") | head -10 | sed 's/^/      /'
        FAIL=2
    else
        echo "  ✅ 规范化计时后 A/A 一致 → 运行可重复（差异全在墙钟字段），判据有效"
        if diff <(norm "$B") <(norm "$A1") >/dev/null 2>&1; then
            echo "  ✅ 保真：插桩版去掉 CNT 行、规范化计时后与官方版完全相同"
        else
            echo "  ❌ 不保真！插桩改变了行为，这份计数不可用"
            diff <(norm "$B") <(norm "$A1") | head -12 | sed 's/^/      /'
            FAIL=1
        fi
    fi
    # 结果层面的独立判据：设计序列本身必须一字不差
    for f in "$A2" "$B"; do
        [ "$(bestof "$A1")" = "$(bestof "$f")" ] || { echo "  ❌ Best Design 不一致: $f"; FAIL=1; }
    done
    [ $FAIL -eq 0 ] && echo "  ✅ 三次跑的 Best Design 一字不差"
    echo "  计数行:"
    command grep "^CNT:" "$B" | sed 's/^/      /'
    echo
done

echo "=== 3. 每步真实折叠数（给 #7 的闸定位置）==="
echo "（下面用最后一题 $(echo "${TARGETS[-1]}" | cut -f1)，L=$(echo "${TARGETS[-1]}" | cut -f2)）"
python3 -I - "$TMPDIR/sd_B_$$.txt" <<'PY'
import re, sys
rows = []
for ln in open(sys.argv[1]):
    m = re.match(r"CNT: step=(\d+) pf=(\d+) mfe=(\d+)", ln)
    if m:
        rows.append(tuple(int(x) for x in m.groups()))
if not rows:
    print("  ❌ 没抓到 CNT: step= 行")
    sys.exit(0)
print(f"  {'步':>4} {'累计 pf':>10} {'本步 pf':>9} {'累计 mfe':>9}")
prev = 0
deltas = []
for s, pf, mfe in rows:
    d = pf - prev
    deltas.append(d)
    print(f"  {s:>4} {pf:>10,} {d:>9,} {mfe:>9,}")
    prev = pf
print()
NOCACHE = 2501   # sample_size 默认 2500 条样本 + 1 条 x*
print(f"  若零缓存命中，每步应折 {NOCACHE} 次")
print(f"  实测每步: 首步 {deltas[0]:,}，末步 {deltas[-1]:,}，均值 {sum(deltas)/len(deltas):,.0f}")
hits = sum(NOCACHE - d for d in deltas)
print(f"  累计缓存命中 = {hits:,} 次（= 应折 {NOCACHE*len(deltas):,} − 实折 {sum(deltas):,}）")
if hits == 0:
    print(f"  → **零缓存命中**。所以在这个步数范围内折叠数就是 步数 × {NOCACHE}，")
    print(f"     是可解析预测的。（只说测到的范围；步数更大时分布收紧，命中率可能上升，")
    print(f"     那要靠第 4 节的长跑来判。）")
else:
    r = deltas[-1] / deltas[0] if deltas[0] else float('nan')
    print(f"  → 衰减比 末步/首步 = {r:.3f} → 有缓存命中，折叠数**不是** 步数 × {NOCACHE}")
print()
print(f"  #7 的闸放在步边界的超额上界 = 一个步的折叠数 = {deltas[-1]:,} 次。")
print(f"  B=10,000 时超额上界 {deltas[-1]/10000*100:.1f}% —— 这个数太大，所以闸不能只放在步边界。")
print()
print(f"  ⚠️ 顺带一个硬约束：B=10,000 ÷ {deltas[-1]:,} 次/步 = **只够走 {10000//deltas[-1]} 步**。")
print(f"     而 harness/run_campaign.py:189 请求的是 --step 2000。")
print(f"     这就把 §D-2「SamplingDesign 预算低于它的地板」量化了：地板 = 1 步 = {deltas[-1]:,} 次折叠。")
PY

echo
echo "=== 4. 长跑：samples_cache 到后期会不会开始命中 ==="
# 第 3 节只测到 10 步，零命中。但 SamplingDesign 的分布是随步数收紧的，
# 命中率可能在更晚才起来。用最短那题跑 LONGSTEPS 步来判。
LONGSTEPS=${LONGSTEPS:-100}
LT=$(echo "${TARGETS[0]}" | cut -f3)
LPID=$(echo "${TARGETS[0]}" | cut -f1); LL=$(echo "${TARGETS[0]}" | cut -f2)
echo "题 $LPID (L=$LL)，$LONGSTEPS 步"
LONGOUT="$TMPDIR/sd_long_$$.txt"
T0=$(date +%s)
SD_EXE=bin/main_cnt python3 -u ./main --step "$LONGSTEPS" --num_threads 1 --seed "$SEED" \
    <<<"$LT" > "$LONGOUT" 2>&1
echo "[timing] 长跑 $(( $(date +%s) - T0 )) s"
python3 -I - "$LONGOUT" <<'PY'
import re, sys
rows = [tuple(int(x) for x in m.groups())
        for ln in open(sys.argv[1])
        if (m := re.match(r"CNT: step=(\d+) pf=(\d+) mfe=(\d+)", ln))]
if not rows:
    print("  ❌ 没抓到 CNT 行"); sys.exit(0)
NOCACHE = 2501
prev, deltas = 0, []
for s, pf, mfe in rows:
    deltas.append(pf - prev); prev = pf
n = len(deltas)
print(f"  共 {n} 步。每 10 步抽一个看本步折叠数：")
print(f"  {'步':>5} {'本步 pf':>9} {'该步缓存命中':>13}")
for i in range(0, n, max(1, n // 10)):
    print(f"  {i:>5} {deltas[i]:>9,} {NOCACHE - deltas[i]:>13,}")
print(f"  {n-1:>5} {deltas[-1]:>9,} {NOCACHE - deltas[-1]:>13,}   ← 末步")
hits = sum(NOCACHE - d for d in deltas)
print()
print(f"  累计缓存命中 {hits:,} / 应折 {NOCACHE*n:,} = {hits/(NOCACHE*n)*100:.2f}%")
if hits == 0:
    print(f"  → **{n} 步内始终零命中**。结论：SamplingDesign 的折叠数 = 步数 × {NOCACHE}，")
    print(f"     是精确可预测的。我先前推测「真实折叠数 = 缓存未命中数、随步数衰减」**被推翻**。")
    print(f"     最可能的原因：采样空间远大于 2500 —— 每步从一个尚未退化的分布里抽 2500 条，")
    print(f"     撞上前面步抽过的同一条序列的概率可忽略，所以缓存几乎不起作用。")
else:
    print(f"  → 有命中，折叠数低于 步数 × {NOCACHE}，需要按题逐个标定。")
PY

echo
case $FAIL in
  0) echo "✅ #6 完成：A/A 对照一致 + 插桩保真，bin/main_cnt 可用，bin/main 官方版未被触碰" ;;
  1) echo "❌ 插桩改变了行为 —— 计数不可用，必须查出哪一处改动导致的"; exit 4 ;;
  2) echo "⚠️ 程序本身不可重复 —— 保真度无法用单次输出判定。"
     echo "   下一步应改判据：同一组种子各跑 n 次，比解出题数与折叠数的分布。"
     exit 5 ;;
esac
echo "end=$(date)"
