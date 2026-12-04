#!/bin/bash
# handoff §6.5⑤① 和 §1 的「搭车不另计费」这两条**互相矛盾**，这里实测定案：
#   §6.5⑤① 说 compute_bpp=0 实测 1.9x 加速；
#   §1 说 pf() 之后 ensemble_defect(y) 搭车、成本 0.001。
# 而 2026-12-04 的 fuzz 输出里 ensemble 返回了 ned=-1.000 —— 怀疑
# ensemble_defect 需要配对概率矩阵，compute_bpp=0 时它根本算不出来。
# 这件事有后果：§6.4 的早期阶段 reward 就是靠 NED（p 下溢时只有它有区分度），
# NED 要是恒等于 -1，那条信号是死的，而训练曲线上看不出来。
#SBATCH --job-name=rna_bppned
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/123_bppned_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I - <<'PY'
import sys, time, statistics
sys.path.insert(0, "harness")
import RNA, rnaenv
rnaenv.pin_env()
print("ViennaRNA", RNA.__version__)

cases = [
    ("(((((.....))..((.........)))))", "GGCGCUAAAUGCAACGGAAAAAAAACGGCC"),
]
# 再造几条不同长度的
import random
rng = random.Random(1)
for L in (60, 100, 150):
    st = "(" * (L // 4) + "." * (L - 2 * (L // 4)) + ")" * (L // 4)
    sq = "".join(rng.choice("ACGU") for _ in range(L))
    cases.append((st, sq))

print(f"\n{'L':>5} {'bpp':>4} {'p(target)':>12} {'NED':>9} {'ens_dG':>9}")
for st, sq in cases:
    for bpp in (0, 1):
        md = RNA.md(); md.compute_bpp = bpp
        fc = RNA.fold_compound(sq, md)
        e = fc.pf()[1]
        p = fc.pr_structure(st)
        try:
            ned = fc.ensemble_defect(st)
        except Exception as ex:
            ned = f"EXC:{type(ex).__name__}"
        print(f"{len(st):>5} {bpp:>4} {p:>12.3e} {str(round(ned,4) if isinstance(ned,float) else ned):>9} {e:>9.2f}")

print("\n--- 计时（每个配置 20 次，取中位）---")
for st, sq in cases:
    row = []
    for bpp in (0, 1):
        ts = []
        for _ in range(20):
            md = RNA.md(); md.compute_bpp = bpp
            t0 = time.perf_counter()
            fc = RNA.fold_compound(sq, md); fc.pf(); fc.pr_structure(st)
            ts.append(time.perf_counter() - t0)
        row.append(statistics.median(ts))
    # mfe 基准
    tm = []
    for _ in range(20):
        t0 = time.perf_counter(); RNA.fold_compound(sq).mfe(); tm.append(time.perf_counter() - t0)
    mfe = statistics.median(tm)
    print(f"L={len(st):>4}  pf(bpp=0) {row[0]*1e3:7.3f} ms   pf(bpp=1) {row[1]*1e3:7.3f} ms   "
          f"加速 {row[1]/row[0]:.2f}x   mfe {mfe*1e3:7.3f} ms   "
          f"→ pf/mfe: bpp=0 {row[0]/mfe:.3f}  bpp=1 {row[1]/mfe:.3f}")
print("\n口径提示：§1 的 ensemble 价格 0.854 是在 bpp=0 下测的。"
      "若为了拿到可用的 NED 改成 bpp=1，价格必须按上面实测的 pf/mfe 比值重报。")
PY
echo "rc=$?"
echo "DONE_MARKER_123 end=$(date)"
