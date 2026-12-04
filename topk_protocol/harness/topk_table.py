"""把 topk_eval.py 的 json 汇成协议 §7 要求的报告表。

协议 §7 要求报的字段，逐项对应：
  Mean Top-1 / Mean Top-5 / Mean Top-10 / Final Score / Standard Deviation /
  Runtime / Number of Generated Candidates / Number of Folding Evaluations /
  Number of Unique Sequences / Sequence Diversity
并按长度分组（协议 §7 末句的建议）。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st

NAME = {"nemo": "NEMO", "rnainverse": "RNAinverse-pf", "samfeo": "SAMFEO",
        "desirna": "DesiRNA", "samplingdesign": "SamplingDesign", "lm": "RNA-Design-LM (B,重切)", "lm_rank": "RNA-Design-LM (C,自身ranking)"}
BN = {"v2": "Eterna100-V2", "v1": "Eterna100-V1", "taneda29": "Rfam-Taneda(29)",
      "taneda27": "Rfam-Taneda(27)", "archiveii": "ArchiveII(1144)"}
BINS = [(0, 50), (50, 100), (100, 200), (200, 1000)]


def fmt(x, n=4):
    return f"{x:.{n}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    L = []
    L.append("# 统一 Top-K 协议下的 baseline 结果\n")
    L.append("> 协议：Unified Evaluation Protocol（UEP），2026-12-03 版。")
    L.append("> `Score = 0.5·Top-1 + 0.3·Top-5 + 0.2·Top-10`，权重与 Top-K 定义未作任何改动。")
    L.append("> `q_i = p(y*|x_i)` 为 ViennaRNA 配分函数的**精确玻尔兹曼概率**")
    L.append("> （`pr_structure`，2.8.0 / Turner 2004 / 37 °C / dangles=2 / noLP=0），")
    L.append("> 不是结构相似度、也不是模型置信度 —— 协议 §9.9 要求确认这一点。\n")

    for path in a.inputs:
        d = json.load(open(path))
        b = d["bench"]
        oks = {m: r for m, r in d["methods"].items() if r.get("status") == "ok"}
        if not oks:
            continue
        L.append(f"\n## {BN.get(b, b)}　N = {d['n_targets']} 题"
                 f"　候选顺序 = seed {d['seed_order'][0]}..{d['seed_order'][-1]}\n")
        L.append("| 方法 | Case | Mean Top-1 | Mean Top-5 | Mean Top-10 | **Final Score** "
                 "| SD(题间) | SEM | 空位 | 唯一序列 | 多样性(10位) "
                 "| 折叠预算(中位/题) | 计数方式 | 核时 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for m, r in sorted(oks.items(), key=lambda kv: -kv[1]["final_score"]["mean"]):
            fb = int(r.get("fold_budget_used_median_per_target") or 0)
            cl = ",".join(c.replace("_", " ")[:26] for c in (r.get("counting") or []) if c)
            L.append(f"| {NAME.get(m, m)} | {r['case'][0]} | {fmt(r['top1']['mean'])} "
                     f"| {fmt(r['top5']['mean'])} | {fmt(r['top10']['mean'])} "
                     f"| **{fmt(r['final_score']['mean'])}** | {fmt(r['final_score']['sd'])} "
                     f"| {fmt(r['final_score']['sem'])} | {r['empty_slots_total']} "
                     f"| {fmt(r['n_unique']['mean'], 2)} "
                     f"| {fmt(r['diversity_all10']['mean'], 3)} "
                     f"| {fb:,} | {cl} | "
                     + ("—" if r.get("runtime_core_sec_total") is None
                        else f"{r['runtime_core_sec_total']/3600:.1f}") + " |")
        L.append("\n多样性 = 10 个位置两两平均 Hamming 距离 / 长度（重复位算 0，空位算 1）。"
                 "协议 §7 没给多样性的定义，另一个口径（只在去重后的序列之间两两平均）"
                 "在 json 的 `diversity` 字段里。\n")
        L.append("\n折叠预算列 = 各方法自报的决策折叠数 `fold_budget_used` 的每题中位数"
                 "（10 次运行合计）。**必须连「计数方式」一起看**："
                 "`exact_*` 是精确计数；`lower_bound_c_internal_invisible` 表示折叠发生在 C 内部、"
                 "Python 计数器数不到，报的是下界；`structural_*` 是结构性恒等式而非插桩。"
                 "（先前这一列用的是 `fold_counts`，会把 RNAinverse 报成 0 次折叠 —— 已改。）\n"
                 "原来的 `mfe/pf/subopt` 三类明细仍在 json 的 `fold_calls_median_per_target` 里。"
                 "空位 = 该 seed 没有吐出序列的输出位置数（按 q=0 计入，协议未规定，这里取"
                 "「没提交就是 0 分」的字面读法）。\n")

        # ranking 诊断
        L.append("### 有 ranking 能多拿多少（诊断，不是协议分）\n")
        L.append("| 方法 | 协议 Score | 按 q 降序重排的 Score | 差 |")
        L.append("|---|---:|---:|---:|")
        for m, r in sorted(oks.items(), key=lambda kv: -kv[1]["final_score"]["mean"]):
            s, o = r["final_score"]["mean"], r["score_oracle_order"]["mean"]
            L.append(f"| {NAME.get(m, m)} | {fmt(s)} | {fmt(o)} | **{o-s:+.4f}** |")
        L.append("\n这 5 个方法都没有自身的 ranking 机制（协议 Case B），所以第 1 位是"
                 "**随机**的某一次运行。右列是把同样这 10 条按 q 降序排后的 Score ——"
                 "它不是协议分，只用来量化「一个会排序的方法能白拿多少」。\n")

        # 分组
        L.append("### 按靶标长度分组的 Final Score\n")
        hdr = "| 方法 | " + " | ".join(f"{lo}–{hi} nt" for lo, hi in BINS) + " |"
        L.append(hdr)
        L.append("|---" * (len(BINS) + 1) + "|")
        for m, r in sorted(oks.items(), key=lambda kv: -kv[1]["final_score"]["mean"]):
            cells = []
            for lo, hi in BINS:
                v = [t["score"] for t in r["per_target"] if lo <= t["length"] < hi]
                cells.append(f"{st.mean(v):.4f} (n={len(v)})" if v else "—")
            L.append(f"| {NAME.get(m, m)} | " + " | ".join(cells) + " |")
        L.append("")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
