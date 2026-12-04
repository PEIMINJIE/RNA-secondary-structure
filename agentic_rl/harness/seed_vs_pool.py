"""seed 这条平凡构造在**各个靶标集合**上的命中率，以及它和模型解出的题的交集。

🚨 为什么这件事比「模型解了几道」更重要：
   2026-12-04 实测 seed 在 dev 池上零模型命中 14/24（58%）。如果训练池里
   大半的题都能被一条「配对位 G-C 交替、未配对位 A」的序列直接解掉，那么
     (a) RL 在上面学不到东西 —— 大部分组都是「全对」，DAPO 的 Dynamic Sampling
         照样会把它们丢掉，只是方向反了；
     (b) 在这个池子上报出来的任何分数都会**高估**真实能力；
     (c) 训练分布和评测分布（Eterna100 这类人类设计的难题）差得太远。
   所以要把 seed 的命中率在五个 benchmark 和训练池的两个来源上各量一遍。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402
from topk_eval import BENCH_FILES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_targets(rel, key_struct=("target_structure", "target", "structure"), limit=None):
    out = []
    with open(os.path.join(ROOT, rel)) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t = None
            for k in key_struct:
                if r.get(k):
                    t = r[k].strip()
                    break
            if t:
                out.append({"target": t, "id": r.get("id"), "source": r.get("source"),
                            "n_pairs": r.get("n_pairs", t.count("("))})
            if limit and len(out) >= limit:
                break
    return out


def rate(rows, verify, label, maxlen=400):
    rows = [r for r in rows if len(r["target"]) <= maxlen]
    if not rows:
        return None
    hit = 0
    by = {}
    n_pgt1 = 0
    pgt1_ex = []
    for r in rows:
        sd = T.seed_sequence(r["target"])
        try:
            v = verify.verify_one(r["target"], sd, want_umfe=False)
        except verify.PGreaterThanOne as ex:
            # 🚨 **不绕过这道闸。** verify.py 按 baseline_fix_spec §A-1 #4 规定
            #    p>1 一律报错、不静默写入，所以这里把它单独计一类，而不是
            #    当成「没命中」混进去（那会悄悄改变分母的含义）。
            #    起因也值得记：seed 的配对位是 G-C/C-G 交替，于是长茎变成 poly-GC，
            #    而 poly-GC 正是 verify.py 注释里警告的「共最优结构数天文量级」那类
            #    病例 —— 所以这是 seed 构造本身的第二个问题，不是 benchmark 的问题。
            n_pgt1 += 1
            if len(pgt1_ex) < 3:
                pgt1_ex.append({"id": r.get("id"), "len": len(r["target"]),
                                "p": float(str(ex).split("=")[1].split()[0])})
            src = r.get("source") or "-"
            d = by.setdefault(src, [0, 0])
            d[1] += 1
            continue
        h = bool(v["mfe_hit"])
        hit += h
        src = r.get("source") or "-"
        d = by.setdefault(src, [0, 0])
        d[0] += h
        d[1] += 1
    tag = f"  （另有 {n_pgt1} 道 p>1 被 verify 的闸拦下，未计入命中）" if n_pgt1 else ""
    print(f"  {label:<34} {hit:>5}/{len(rows):<5} = {hit/len(rows):>6.1%}{tag}")
    if pgt1_ex:
        print(f"      p>1 样例: {pgt1_ex}")
    if len(by) > 1:
        for src, (h, n) in sorted(by.items()):
            print(f"      按来源 {src:<26} {h:>5}/{n:<5} = {h/n:>6.1%}")
    return {"label": label, "hit": hit, "n": len(rows), "by_source": by,
            "n_p_gt_1": n_pgt1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-limit", type=int, default=800)
    ap.add_argument("--out", default="results/agentic/seed_vs_pool.json")
    a = ap.parse_args()

    import rnaenv
    import verify
    rnaenv.pin_env()

    res = []
    print("=== seed（零模型、零折叠）在各靶标集合上的 MFE 命中率 ===")
    print("（长度 >400 的题跳过，和项目其它地方一致）\n")
    for name, rel in BENCH_FILES.items():
        res.append(rate(load_targets(rel), verify, f"benchmark: {name}"))
    print()
    for split in ("train", "dev"):
        rel = f"data/rl_pool/{split}.jsonl"
        if os.path.exists(os.path.join(ROOT, rel)):
            res.append(rate(load_targets(rel, limit=a.pool_limit), verify,
                            f"RL 池 {split}（前 {a.pool_limit} 条）"))

    # ---- 与模型解出的题求交集，并直接判定「是不是在抄 seed」
    sc = os.path.join(ROOT, "results/agentic/seed_control.json")
    runs = [("2B + seed", "results/agentic/v2_v2_2bseed_54160183.jsonl"),
            ("9B + seed", "results/agentic/v2_v2_9bseed_54160184.jsonl")]
    if os.path.exists(sc):
        ctl = json.load(open(sc))
        seedhit = {r["id"] for r in ctl["rows"] if r["mfe_hit"]}
        allid = {r["id"] for r in ctl["rows"]}
        print(f"\n=== seed 自己解出的靶标：{len(seedhit)}/{len(allid)} ===")
        print(f"    {sorted(seedhit)}")
        for lab, rel in runs:
            fp = os.path.join(ROOT, rel)
            if not os.path.exists(fp):
                print(f"\n--- {lab}：缺结果文件 {rel} ---")
                continue
            rows = [json.loads(l) for l in open(fp)]
            solved_tid = {r.get("target_id") for r in rows
                          if r.get("solved_at_turn") is not None}
            solved_tid.discard(None)
            # 🚨 决定性的一问：模型 turn-0 的候选是不是把给它的 seed 原样抄回来？
            echo = sum(1 for r in rows
                       if r.get("first_seq") and r.get("seed_seq")
                       and r["first_seq"] == r["seed_seq"])
            have_first = sum(1 for r in rows if r.get("first_seq"))
            # 事后核验里命中的那些，有多少其候选就是 seed
            hit_echo = sum(1 for r in rows
                           if r.get("offline_first_mfe_hit")
                           and r.get("first_seq") == r.get("seed_seq"))
            hit_any = sum(1 for r in rows if r.get("offline_first_mfe_hit"))
            print(f"\n--- {lab} ---")
            print(f"  turn-0 候选 == 给它的 seed（逐字节）: {echo}/{have_first} 条给出候选的")
            print(f"  turn-0 命中的里面，候选就是 seed 的 : {hit_echo}/{hit_any}"
                  f"  ← 这部分**不是** agentic 的贡献")
            print(f"  episode 内解出的靶标 : {len(solved_tid)}/{len(allid)} {sorted(solved_tid)}")
            print(f"  模型解出而 seed 解不出: {sorted(solved_tid - seedhit)}"
                  f"  ← **净贡献**")
            print(f"  seed 解得出而模型没解出: {len(seedhit - solved_tid)} 道"
                  f" {sorted(seedhit - solved_tid)}")
            res.append({"label": f"intersection {lab}",
                        "echo_seed": echo, "n_first": have_first,
                        "hit_echo": hit_echo, "hit_any": hit_any,
                        "model_solved": sorted(solved_tid),
                        "model_only": sorted(solved_tid - seedhit),
                        "seed_only": sorted(seedhit - solved_tid)})
    else:
        print("  （缺 seed_control.json，跳过交集分析）")

    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump([r for r in res if r], fh, indent=2, ensure_ascii=False)
    print(f"\n写了 {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
