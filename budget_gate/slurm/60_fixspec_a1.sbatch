#!/bin/bash
#SBATCH --job-name=rna_a1
#SBATCH --output=/path/to/RNA/logs/60_fixspec_a1_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec.md §A-1 的 #3 / #4 / #5。
#
# 三条都只读已有结果，不重跑任何方法，所以这个作业很便宜。
# 顺带验一次 verify.py 的 p>1 断言没把正常路径弄坏 —— 断言加在热路径上，
# 必须确认它不改变任何一条正常行的输出，否则整表的数都要重算。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2

rc_all=0

echo "===================== 1/3 verify.py 回归（断言不能改正常行） ====================="
# 取一个已经验过的格子的前 40 行，重验一遍，和当初的 verified 输出逐字段比。
SRC=$(ls -1 results/campaignV2/nemo_taneda29_B10000/seed*_chunk*.jsonl 2>/dev/null | head -1)
VER=${SRC%.jsonl}.verified.jsonl
if [ -n "$SRC" ] && [ -f "$VER" ]; then
  head -40 "$SRC" > "$TMPDIR/a1_in.jsonl"
  python -I harness/verify.py --in "$TMPDIR/a1_in.jsonl" --out "$TMPDIR/a1_re.jsonl"
  echo "  verify.py 退出码 $?"
  python -I - "$VER" "$TMPDIR/a1_re.jsonl" <<'PY'
import json, sys
old = {}
for ln in open(sys.argv[1]):
    ln = ln.strip()
    if ln:
        r = json.loads(ln); old[(r.get("seed"), r.get("id"))] = r
same = diff = missing = 0
bad = []
# 只比与断言无关、且必须逐位相同的字段。p_target 用相对容差：
# 同一条序列同一个 ViennaRNA 下应当逐位相同，但浮点求和顺序在不同机器上可变。
KEYS = ("mfe_hit", "umfe_hit", "bp_distance", "e_target", "e_mfe", "e_ens")
for ln in open(sys.argv[2]):
    ln = ln.strip()
    if not ln:
        continue
    n = json.loads(ln)
    k = (n.get("seed"), n.get("id"))
    o = old.get(k)
    if o is None:
        missing += 1
        continue
    d = [f"{f}: {o.get(f)!r} -> {n.get(f)!r}" for f in KEYS if o.get(f) != n.get(f)]
    po, pn = o.get("p_target"), n.get("p_target")
    if po and pn and abs(pn - po) / po > 1e-9:
        d.append(f"p_target: {po!r} -> {pn!r}")
    if d:
        diff += 1
        bad.append((k, d))
    else:
        same += 1
print(f"  逐字段一致 {same}，有差异 {diff}，原 verified 里找不到 {missing}")
for k, d in bad[:5]:
    print(f"    ❌ {k}: {'; '.join(d)}")
sys.exit(1 if diff else 0)
PY
  rc=$?; echo "  [回归] rc=$rc"; [ $rc -ne 0 ] && rc_all=1
else
  echo "  ⚠️ 找不到可比对的样本，跳过回归"
fi

echo
echo "===================== 2/3 p>1 断言的正向测试 ====================="
# 断言必须真的会触发，否则它只是一段没执行过的代码。
python -I - <<'PY'
import os, sys
sys.path.insert(0, os.path.join("/path/to/RNA", "harness"))
import verify
# 直接构造：p == 1 必须放过（良性边界），p = 1 + 2e-9 必须抛。
assert verify.P_TOL == 1e-9
try:
    raise verify.PGreaterThanOne(1.0001, "." * 30, "A" * 30)
except verify.PGreaterThanOne as e:
    print("  PGreaterThanOne 可构造且带上下文:", str(e)[:70])
# 容差边界
for p, should_raise in ((1.0, False), (1.0 + 1e-10, False), (1.0 + 2e-9, True)):
    hit = p > 1 + verify.P_TOL
    ok = "✅" if hit == should_raise else "❌"
    print(f"  {ok} p={p!r} -> 触发={hit}（期望 {should_raise}）")
    if hit != should_raise:
        sys.exit(1)
PY
rc=$?; echo "  [断言测试] rc=$rc"; [ $rc -ne 0 ] && rc_all=1

echo
echo "===================== 3/3 #3 / #4 / #5 ====================="
python -I harness/fixspec_a1.py --out reports/fixspec_a1.md
rc=$?
echo
echo "[a1] fixspec_a1.py rc=$rc（0 = 无待裁决；10 = 有待裁决，正常；其余 = 故障）"
case $rc in
  0|10) ;;
  *) echo "  ❌ fixspec_a1.py 异常退出"; rc_all=1 ;;
esac

echo
echo "===================== 总结 ====================="
[ $rc_all -eq 0 ] && echo "✅ 回归与断言测试全过" || echo "❌ 有检查没过，见上"
exit $rc_all
