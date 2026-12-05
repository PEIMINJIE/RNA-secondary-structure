#!/usr/bin/env bash
# 一键收集 RL 训练靶标池（Rfam 天然序列）。
#
#   下载五个源文件 → 按规格校验 → 建排除表 → 并行建池 → 五项验收
#
# 按《RNA 训练靶标池构建规格（Rfam 天然序列）》实现，细节见 harness/make_rfam_pool.py。
#
# 用法：
#   bash agentic_rl/collect_rfam_pool.sh                 # 全跑，用全部 CPU
#   JOBS=32 bash agentic_rl/collect_rfam_pool.sh         # 限制并行数
#   SKIP_ACCEPT=1 bash agentic_rl/collect_rfam_pool.sh   # 只建池不验收
#   FAMILY_CAP=200 bash agentic_rl/collect_rfam_pool.sh  # 每家族限额（默认不限）
#
# 环境：必须用 ViennaRNA 2.8.0 的那个 venv（rnad_eval），规格要求折叠参数和评测完全一致。
set -euo pipefail

PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)       # agentic_rl/
RAW=${RAW:-$PKG/data/rfam/raw}
OUT=${OUT:-$PKG/data/rl_pool_rfam}
PY=${PY:-/root/venvs/rnad_eval/bin/python}
JOBS=${JOBS:-$(nproc)}
FAMILY_CAP=${FAMILY_CAP:-0}
MIN_LEN=${MIN_LEN:-30}
MAX_LEN=${MAX_LEN:-450}

[ -x "$PY" ] || { echo "❌ 找不到 python：$PY（设 PY=... 指过去）" >&2; exit 1; }
v=$("$PY" -I -c 'import RNA; print(RNA.__version__)')
[ "$v" = "2.8.0" ] || { echo "❌ ViennaRNA 是 $v，规格钉死 2.8.0（用 rnad_eval 环境）" >&2; exit 1; }

echo "=============== 1/4 下载源文件 ==============="
mkdir -p "$RAW"
RFAM=https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1
GH=https://raw.githubusercontent.com
for u in "$RFAM/Rfam.seed.gz" \
         "$RFAM/database_files/family.txt.gz" \
         "$RFAM/database_files/clan_membership.txt.gz" \
         "$RFAM/database_files/clan.txt.gz" \
         "$GH/eternagame/eterna100-benchmarking/master/data/eterna100_puzzles.tsv" \
         "$GH/shanry/RNA-Undesign/main/data/archiveii1144.txt" \
         "$GH/shanry/SAMFEO/main/data/Rfam/rf27.txt" \
         "$GH/shanry/SAMFEO/main/data/Rfam/rf29.txt"; do
  f=$RAW/${u##*/}
  if [ -s "$f" ]; then echo "  已有 ${u##*/}"; else
    echo "  下载 ${u##*/}"; curl -sSL -m 900 -o "$f" "$u"
  fi
done

echo "=============== 2/4 校验源文件 ==============="
# 规格：ArchiveII 的两个校验值要和 campaign_v2/harness/build_benchmarks_v2.py 的规格一致
# （max(L) == 234 and round(med) == 116），对不上说明取错了版本，停下来问。
"$PY" -I - "$RAW" <<'PYEOF'
import statistics, sys, gzip
raw = sys.argv[1]
ok = True
a = [l.strip() for l in open(f"{raw}/archiveii1144.txt") if l.strip()]
L = [len(s) for s in a]
got = (len(a), max(L), round(statistics.median(L)))
print(f"  archiveii1144.txt  {got[0]} 行 / max {got[1]} / 中位 {got[2]}", end="  ")
print("✅" if got == (1144, 234, 116) else "❌ 与规格 (1144, 234, 116) 不符"); ok &= got == (1144, 234, 116)
for f, n in (("rf27.txt", 27), ("rf29.txt", 29)):
    k = sum(1 for l in open(f"{raw}/{f}") if l.strip())
    print(f"  {f:18s} {k} 行", end="  "); print("✅" if k == n else f"❌ 应为 {n}"); ok &= k == n
k = sum(1 for l in open(f"{raw}/eterna100_puzzles.tsv")) - 1
print(f"  eterna100_puzzles.tsv  {k} 行", end="  "); print("✅" if k == 100 else "❌ 应为 100"); ok &= k == 100
nf = sum(1 for l in gzip.open(f"{raw}/Rfam.seed.gz", "rt", encoding="latin-1") if l.startswith("#=GF AC"))
print(f"  Rfam.seed.gz       {nf} 个家族", end="  "); print("✅ Rfam 15.1" if nf == 4227 else f"❌ 应为 4227"); ok &= nf == 4227
sys.exit(0 if ok else 1)
PYEOF

echo "=============== 3/4 建池 ==============="
"$PY" -I "$PKG/harness/make_rfam_pool.py" \
  --raw "$RAW" --out "$OUT" -j "$JOBS" \
  --min-len "$MIN_LEN" --max-len "$MAX_LEN" --family-cap "$FAMILY_CAP"

if [ "${SKIP_ACCEPT:-0}" = 1 ]; then
  echo "（SKIP_ACCEPT=1，跳过验收）"; exit 0
fi
echo "=============== 4/4 验收 ==============="
"$PY" -I "$PKG/harness/rfam_pool_accept.py" --pool "$OUT" --raw "$RAW" -j "$JOBS"
rc=$?

echo
echo "产出："
ls -la "$OUT" | awk 'NR>3{printf "  %10s  %s\n", $5, $9}'
echo
echo "⚠️  排除表 $OUT/exclusion_table.tsv 规格要求**人工过目后再用这个池训练**。"
echo "⚠️  rl_drgrpo.py 加载时会再过一遍长度：训练命令里的 --min-len / --max-struct-len"
echo "    必须跟着改成 $MIN_LEN / $MAX_LEN，否则建池白做。"
exit $rc
