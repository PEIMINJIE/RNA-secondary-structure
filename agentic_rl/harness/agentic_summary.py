"""把 111/112/113 三个零样本作业的结果汇成一张可比的表。

三个作业刻意跑在三张**不同**的卡上、互不依赖，所以汇总必须由这里做，
而不是靠人去读三份日志。

比较的轴只有两条，都是为了归因：
  - **骨干尺寸**（2B vs 9B）：零样本工具调用是涌现性很强的能力，
    2B 不会用不代表 9B 不会用。只测小模型就下「路线不成立」的结论是错的。
  - **有无工具**：没有无工具对照，agentic 的数字无法归因 ——
    审稿人第一句就是「是工具在起作用，还是这个骨干本来就会？」
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def digest(rows, label):
    n = len(rows)
    if not n:
        return None
    any_call = sum(1 for r in rows if any(t.get("n_calls", 0) for t in r["turns"]))
    names = {}
    for r in rows:
        for t in r["turns"]:
            for nm in t.get("names", []):
                names[nm] = names.get(nm, 0) + 1
    # 给出序列 / 长度对 / 配对全互补
    n_ans = n_len = n_leg = 0
    for r in rows:
        s = r.get("final_seq") or r.get("best_seq") or r.get("first_seq")
        if not s:
            continue
        n_ans += 1
        lg = T.legality(r["target"], s)
        n_len += bool(lg["len_ok"] and lg["alpha_ok"])
        n_leg += bool(lg["len_ok"] and lg["pairs_ok"])
    hits = {}
    for tag in ("first", "final", "best"):
        v = [r.get(f"offline_{tag}_mfe_hit") for r in rows]
        have = [x for x in v if x is not None]
        hits[tag] = (sum(1 for x in have if x), len(have))
    pref = [r.get("prefix", {}).get("prefix_ok") for r in rows if r.get("prefix")]
    return {
        "label": label, "n": n,
        "tool_call_rate": any_call / n,
        "tool_names": names,
        "solved_in_episode": sum(1 for r in rows if r["solved_at_turn"] is not None),
        "gave_seq": n_ans, "len_ok": n_len, "pairs_legal": n_leg,
        "legal_rate": (n_leg / n_ans) if n_ans else None,
        "charged_mean": sum(r["mfe_equiv_charged"] for r in rows) / n,
        "charged_max": max(r["mfe_equiv_charged"] for r in rows),
        "malformed_total": sum(r["n_malformed"] for r in rows),
        "turns_mean": sum(r["n_turns"] for r in rows) / n,
        "hits": hits,
        "prefix_ok": (sum(1 for x in pref if x), len(pref)) if pref else None,
        "stops": {k: sum(1 for r in rows if r["stop"] == k)
                  for k in sorted({r["stop"] for r in rows})},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/agentic")
    ap.add_argument("--out", default="results/agentic/summary.json")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, a.dir, "zeroshot_*.jsonl")))
    files = [f for f in files if not f.endswith("_convo.txt")]
    if not files:
        print(f"❌ {a.dir} 下没有 zeroshot_*.jsonl")
        return 3

    digs = []
    for f in files:
        base = os.path.basename(f)
        lab = base.replace("zeroshot_", "").replace(".jsonl", "")
        lab = "_".join(lab.split("_")[:2])          # 去掉作业号
        d = digest(load(f), lab)
        if d:
            d["file"] = base
            digs.append(d)

    print(f"{'='*96}")
    print(f"零样本 agentic vs 无工具对照（{len(digs)} 个作业）")
    print(f"{'='*96}")
    hdr = (f"{'条件':<16}{'n':>5}{'发过工具调用':>14}{'轮数':>7}"
           f"{'花费':>8}{'给序列':>8}{'长度对':>8}{'全互补':>8}{'命中':>7}")
    print(hdr)
    print("-" * 96)
    for d in digs:
        h, hv = d["hits"]["best"] if d["hits"]["best"][1] else d["hits"]["final"]
        print(f"{d['label']:<16}{d['n']:>5}{d['tool_call_rate']:>13.0%}"
              f"{d['turns_mean']:>7.1f}{d['charged_mean']:>8.2f}"
              f"{d['gave_seq']:>8}{d['len_ok']:>8}{d['pairs_legal']:>8}"
              f"{str(h)+'/'+str(hv):>7}")
    print()
    for d in digs:
        print(f"--- {d['label']}（{d['file']}）---")
        print(f"    工具调用分布 : {d['tool_names'] or '（一次都没有）'}")
        print(f"    episode 内 SOLVED : {d['solved_in_episode']}/{d['n']}")
        print(f"    合法率（长度对 + 配对全互补 / 给出序列的）: "
              + (f"{d['legal_rate']:.1%}" if d["legal_rate"] is not None else "n/a"))
        print(f"    非法调用次数 : {d['malformed_total']}   花费上限 {d['charged_max']:.2f}")
        print(f"    停止原因 : {d['stops']}")
        if d["prefix_ok"]:
            print(f"    token 前缀链成立 : {d['prefix_ok'][0]}/{d['prefix_ok'][1]}")
        print(f"    事后核验命中（turn-0 / 最终 / 最好）: "
              + " ， ".join(f"{k} {v[0]}/{v[1]}" for k, v in d["hits"].items()))

    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump(digs, fh, indent=2, ensure_ascii=False)
    print(f"\n写了 {op}")

    # ---- 归因上的那句话，必须由数据说，不由我说
    tools = [d for d in digs if "tools" in d["label"]]
    nt = [d for d in digs if "notools" in d["label"]]
    print(f"\n{'='*96}")
    if tools and all(d["tool_call_rate"] < 0.05 for d in tools):
        print("❌ 零样本几乎不发工具调用 → 要求 ① 的「直接 RL」起点有问题：")
        print("   Dr.GRPO 的组内 reward 会全同，DAPO 的 Dynamic Sampling 会把整个 batch 丢掉。")
        print("   该先改 prompt / 工具描述（或退一步做极少量格式冷启动），而不是去调 RL 超参。")
    elif tools:
        best = max(tools, key=lambda d: d["tool_call_rate"])
        print(f"✅ 零样本会用工具（最高 {best['label']} {best['tool_call_rate']:.0%}）"
              f" → 要求 ① 的「不做 SFT 直接 RL」有可用起点。")
    if tools and nt:
        print("   归因对照（有工具 vs 无工具）已在上表；没有这条对照，"
              "agentic 的数字说明不了是工具在起作用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
