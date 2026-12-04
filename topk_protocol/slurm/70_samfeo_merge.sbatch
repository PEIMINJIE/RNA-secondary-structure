#!/bin/bash
# 把 samfeo 的 10 个 5 题子块按题号顺序合并回标准产物，并重验证。
#
# 合并的合法性依据（作业 54087693 实测）：samfeo 每题起全新 subprocess、
# 种子由官方 --start <seed> 决定，单题结果与分块边界无关 →
# 已完成权威项 seed1/chunk0 的前 5 题单独跑，designed_sequence **5/5 逐字节相同**。
# 所以「10 个子块按题号拼起来」与「单进程跑整块」产出同一组记录。
#
# 自检（任一不过就不写主产物，直接非零退出）：
#   · 行数必须等于 expected_n（末块 c22 只有 44 题，不是 50）
#   · 题号集合必须恰好等于本块应有的题号，无缺无重
#
# 用法：sbatch --dependency=afterok:<子块作业号> \
#         --export=ALL,SEED=7,CHUNK=10,NEXP=50 slurm/70_samfeo_merge.sbatch
#SBATCH --job-name=sf_mrg
#SBATCH --output=/path/to/RNA/logs/70_sfmrg_%j.out
#SBATCH --partition=hpg-default --qos=YOUR_BURST_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=1:00:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA
module load conda >/dev/null 2>&1
conda activate rnad_eval

: "${SEED:?要 SEED}" "${CHUNK:?要 CHUNK}" "${NEXP:?要 NEXP}"
CS=50
D=results/campaignV2/samfeo_archiveii_B10000_fix_s19
STEM="$D/seed${SEED}_chunk${CHUNK}"
FROM=$(( CHUNK * CS + 1 ))
TO=$(( CHUNK * CS + NEXP ))
echo "合并 seed$SEED chunk$CHUNK　应有题号 $FROM..$TO（$NEXP 题）"

PARTS=$(ls -1 "${STEM}"_sub[0-9][0-9].jsonl 2>/dev/null)
if [ -z "$PARTS" ]; then echo "❌ 没找到子块文件"; exit 1; fi
echo "子块文件 $(echo "$PARTS" | wc -l) 个"

TMP="${STEM}.merge.tmp"
: > "$TMP"
for f in $PARTS; do cat "$f" >> "$TMP"; done

python - "$TMP" "$FROM" "$TO" <<'PY'
import json, sys
tmp, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
for ln in open(tmp):
    ln = ln.strip()
    if not ln:
        continue
    rows.append(json.loads(ln))
ids = [r.get("id") for r in rows]
want = list(range(lo, hi + 1))
dup = len(ids) - len(set(ids))
missing = sorted(set(want) - set(ids))
extra = sorted(set(ids) - set(want))
print(f"  合并得 {len(rows)} 条，去重后 {len(set(ids))} 个题号")
if dup or missing or extra:
    print(f"  ❌ 自检不过：重复 {dup}　缺 {missing[:20]}　多 {extra[:20]}")
    sys.exit(2)
rows.sort(key=lambda r: r["id"])
with open(tmp + ".sorted", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"  ✅ 自检通过，按题号排好序")
PY
rc=$?
if [ "$rc" -ne 0 ]; then echo "❌ 自检失败 rc=$rc，不写主产物"; exit "$rc"; fi

mv -f "${TMP}.sorted" "${STEM}.jsonl"
rm -f -- "${TMP:?}"
echo "已写 ${STEM}.jsonl（$(wc -l < "${STEM}.jsonl") 行）"

# 重验证这一步仍严格要 ViennaRNA 2.8.0（不设 RNA_ALLOW_VERSION）
python harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
  --provenance "${STEM}.provenance.json"
echo "verified $(wc -l < "${STEM}.verified.jsonl") 行（应为 $NEXP）"
[ "$(wc -l < "${STEM}.verified.jsonl")" -eq "$NEXP" ] || { echo "❌ 验证行数不对"; exit 3; }

# 产物完整后，把"子块进行中"的标记撤掉（认领目录保留 = 已完成，符合不变量）
for i in $(command grep -n "^samfeo archiveii ${SEED} ${CHUNK} " results/topk/queue_archiveii_s19_sd8.txt | cut -d: -f1); do
  idx=$(( i - 1 ))
  rm -f -- "results/topk/claim_archiveii_s19/${idx}/SUBCHUNK.txt"
  echo "撤掉项 $idx 的 SUBCHUNK 标记"
done
echo "✅ seed$SEED chunk$CHUNK 完成"
