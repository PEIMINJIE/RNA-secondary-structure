#!/bin/bash
# 更正重算（2026-12-04）：V1/V2 + **四个 benchmark 一起的 §7 报告表**。
#
# 为什么要这个作业：我先用 slurm/153（派生自 72_）重算，但 72_ 的建表只喂
# archiveii + taneda29 两个输入 → 生成的 table_s7.md 从 4 段变成 2 段，
# **V1/V2 两段被截掉了**。83_ 才是四个输入一起建表的那个作业，本文件由它派生。
# ArchiveII 与 Taneda 的 json 已由 153 用修好的字段重算过（时间戳 15:43），
# 这里补算 V1/V2（含敏感性口径）并重建四段表。
#
# 修的是什么：DesiRNA 的折叠预算列原先读 `fold_budget_used`，
# 实测在全部 3,208 条记录上恒等于 80（r(长度)=0.000，连跑满步数没解出的也是 80）——
# 每进程 dump 漏掉了 -R 10 的 replica worker（n_counting_processes=2）。
# 改成优先读 `fold_budget_shared`，并新增 `fold_budget_field` 把「这一列实际读的是
# 哪个字段」随数报出。已重算：ArchiveII 800 → 10,340（**字段混用，是下界**）、
# Taneda 800 → 1,380。
#
# ⚠️ 本作业继承 83_ 的 QOS（本来就是 burst-qos）。
#    上一次我用 sed 去改它，结果把 burst-qos 改成了 burst-qos-b 导致提交失败 ——
#    `\b` 在 `-` 前也算词边界。从旧脚本派生时不要盲改 QOS 行。
#SBATCH --job-name=rna_tblnote
#SBATCH --output=/path/to/RNA/logs/157_tbl_note_%j.out
#SBATCH --partition=hpg-default --qos=YOUR_BURST_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=12G --time=2:00:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA
module load conda >/dev/null 2>&1
conda activate rnad_eval

echo "################ 0) 语法自检 ################"
python -I -m py_compile harness/topk_eval.py || { echo "❌ topk_eval.py 语法错"; exit 1; }
echo "  ✅ topk_eval.py"

mkdir -p results/topk/out
for b in v1 v2; do
  echo
  echo "################ 主口径 $b（plain,rerun,parts,uniform）################"
  python -u -I harness/topk_eval.py --bench "$b" \
    --variant-priority plain,rerun,parts,uniform \
    --out "results/topk/out/${b}.json" || { echo "❌ $b 主口径失败"; continue; }
  for key in score top10; do
    echo "---- 配对检验（$key）----"
    python -u -I harness/topk_paired.py --input "results/topk/out/${b}.json" \
      --key "$key" --out "results/topk/out/${b}_paired_${key}.json" \
      || echo "❌ $b/$key 配对检验失败"
  done

  echo
  echo "################ 敏感性 $b（uniform 优先于 parts）################"
  python -u -I harness/topk_eval.py --bench "$b" \
    --variant-priority plain,rerun,uniform,parts \
    --out "results/topk/out/${b}_uniformarm.json" || echo "❌ $b 敏感性口径失败"
done

echo
echo "################ 两套口径的 Score 差 ################"
python -u -I - <<'PY'
import json, os
for b in ("v1", "v2"):
    A = f"results/topk/out/{b}.json"
    B = f"results/topk/out/{b}_uniformarm.json"
    if not (os.path.exists(A) and os.path.exists(B)):
        print(f"{b}: 缺文件，跳过"); continue
    a, c = json.load(open(A)), json.load(open(B))
    print(f"\n## {b}（N={a['n_targets']}）主口径 vs uniform 口径")
    print("| 方法 | 主口径 Score | uniform 口径 Score | 差 |")
    print("|---|---:|---:|---:|")
    for m in a["methods"]:
        ra, rb = a["methods"][m], c["methods"].get(m, {})
        if ra.get("status") != "ok" or rb.get("status") != "ok":
            continue
        sa = ra["final_score"]["mean"]; sb = rb["final_score"]["mean"]
        print(f"| {m} | {sa:.4f} | {sb:.4f} | {sb - sa:+.4f} |")
PY

echo
echo "################ §7 报告表（四个 benchmark 一起）################"
python -u -I harness/topk_table.py \
  --inputs results/topk/out/archiveii.json results/topk/out/v1.json \
           results/topk/out/v2.json results/topk/out/taneda29.json \
  --out results/topk/out/table_s7.md
echo "✅ 完成"
