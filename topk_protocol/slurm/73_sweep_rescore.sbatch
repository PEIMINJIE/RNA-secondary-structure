#!/bin/bash
# 产物普查 + samfeo 子块一致性核对 + 用修过的代码重新打分（ArchiveII / Taneda29）。
#
# 本次要修的三件事（都在 2026-12-04 发现）：
#  1) topk_paired.py 的二项检验在 N=1144 上 OverflowError（comb*0.5**n），
#     ArchiveII 的两套配对检验整个没出 → 已改到 log10 域。
#  2) topk_eval._expand 的 glob 'seed*_chunk*.jsonl' 把 samfeo 的 49 个残留子块
#     文件也读进来，撞了 244 个 (seed,id)（报表上的「重复行 244」）→ 已改严格正则。
#     本作业 B 部分先**证明**这些子块内容与合并产物逐字节一致，再说它无害。
#  3) topk_eval 的 merged 只遍历 raw，于是 desirna s1/c22 那 44 条
#     「raw 被 purge 删了、verified 还在」的记录被当成空位记 0 分
#     → 已改成遍历 raw ∪ verified 并显式上报。
#SBATCH --job-name=rna_sweep
#SBATCH --output=/path/to/RNA/logs/73_sweep_%j.out
#SBATCH --partition=hpg-default --qos=YOUR_BURST_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G --time=2:00:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA
module load conda >/dev/null 2>&1
conda activate rnad_eval

echo "################ A) 产物完整性普查 ################"
python -u -I harness/artifact_sweep.py
echo "普查退出码 $?"

echo
echo "################ B) samfeo 残留子块 vs 合并产物 ################"
python -u -I - <<'PY'
import glob, json, os, re
D = "results/campaignV2/samfeo_archiveii_B10000_fix_s19"
subs = sorted(glob.glob(os.path.join(D, "seed*_chunk*_sub*.jsonl")))
print(f"残留子块文件 {len(subs)} 个")
tot = same = 0
bad = []
for f in subs:
    m = re.match(r"^seed(\d+)_chunk(\d+)_sub(\d+)\.jsonl$", os.path.basename(f))
    main = os.path.join(D, f"seed{m.group(1)}_chunk{m.group(2)}.jsonl")
    if not os.path.exists(main):
        bad.append((f, "合并产物不存在")); continue
    A = {json.loads(l)["id"]: json.loads(l) for l in open(main) if l.strip()}
    for l in open(f):
        if not l.strip():
            continue
        r = json.loads(l)
        tot += 1
        a = A.get(r["id"])
        if a is None:
            bad.append((f, f"id {r['id']} 不在合并产物里")); continue
        if a.get("designed_sequence") == r.get("designed_sequence"):
            same += 1
        else:
            bad.append((f, f"id {r['id']} 序列不同"))
print(f"designed_sequence 逐字节相同 {same}/{tot}")
if bad:
    print(f"❌ {len(bad)} 处异常，例：{bad[:5]}")
else:
    print("✅ 残留子块与合并产物完全一致 → 旧 glob 读进来的 244 条重复没有改变分数；"
          "但严格正则仍是必要的（read_runs 是后读覆盖先读）")
PY

echo
echo "################ C) 重新打分 ################"
mkdir -p results/topk/out
for spec in "archiveii:" "taneda29:16,23"; do
  b=${spec%%:*}; ex=${spec##*:}
  echo "======== $b ========"
  python -u -I harness/topk_eval.py --bench "$b" ${ex:+--exclude-ids "$ex"} \
    --out "results/topk/out/${b}.json" || { echo "❌ $b 评分失败"; continue; }
  for key in score top10; do
    echo "---- 配对检验（$key）----"
    python -u -I harness/topk_paired.py --input "results/topk/out/${b}.json" \
      --key "$key" --out "results/topk/out/${b}_paired_${key}.json" \
      || echo "❌ $b/$key 配对检验失败"
  done
done

echo
echo "################ D) §7 报告表 ################"
python -u -I harness/topk_table.py \
  --inputs results/topk/out/archiveii.json results/topk/out/taneda29.json \
  --out results/topk/out/table_s7.md
echo "✅ 全部完成"
