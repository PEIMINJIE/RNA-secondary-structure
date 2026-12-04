"""零样本 agentic rollout 的实测入口（要求 ①+② 的起点）。

它回答的问题只有一个，而且是整条路线的闸门：
**一个没做过 SFT 的 post-trained 骨干，拿到 5 个工具声明之后，会不会用？**

要求 ① 规定不做 SFT，所以 RL 的 step-0 策略就是骨干本身。如果它零样本
连一次合法的 `<tool_call>` 都发不出来，那 Dr.GRPO 的组内 reward 会全同，
DAPO 的 Dynamic Sampling 会把整个 batch 丢掉，训练根本起不来 ——
这种情况下该先改 prompt/工具描述，而不是去调 RL 超参。所以这一步先于 ④。

同时顺手产出 handoff §6.4 要的那张核心图的 step-0 版本：turn-0 vs turn-k。

🚨 两个口径必须分开记，不能混：
  - `mfe_equiv_charged`：episode 内**模型自己花掉**的折叠预算，是公布的主轴。
  - 事后核验（`verify.py`）用掉的折叠**不计入**，因为那是评测方的开销，
    不是策略的开销。所有事后核验的数都另存在 `offline_*` 字段里。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402
import agent_loop  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_targets(path: str, limit=None, min_len=0, max_len=10 ** 9):
    rows = []
    with open(os.path.join(ROOT, path)) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t = (r.get("target_structure") or r.get("target") or "").strip()
            if not t or not (min_len <= len(t) <= max_len):
                continue
            rows.append({"target": t, "id": r.get("id"), "name": r.get("name"),
                         "source": r.get("source"), "length": len(t)})
            if limit and len(rows) >= limit:
                break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/QW3.5-2B")
    ap.add_argument("--entry", default="QW35_2B")
    ap.add_argument("--targets", default="data/rl_pool/dev.jsonl")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=120)
    ap.add_argument("--n-per-target", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--budget", type=float, default=50.0,
                    help="每 episode 的 mfe-等效折叠预算上限")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--scaffold", default="none", choices=["none", "pairs", "seed"],
                    help="seed = 开场就给「长度正好 + 配对全互补」的起始序列和配对表"
                         "（两者 cost 都是 0）。实测零样本写不出长度正好的序列，"
                         "没有它 RL 的 step-0 没有信号。必须和 none 做对照。")
    ap.add_argument("--no-tools", action="store_true",
                    help="无工具对照：单轮、零折叠，只看骨干本身能做到多少（要求 ① 的下界）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-first", type=int, default=2,
                    help="把前 N 条的完整对话原文也存下来（看模型到底写了什么）")
    a = ap.parse_args()

    import torch
    import rnaenv
    import load_qw35
    rnaenv.pin_env()

    tgts = load_targets(a.targets, a.limit, a.min_len, a.max_len)
    print(f"[run] {len(tgts)} 个靶标，长度 {min(t['length'] for t in tgts)}–"
          f"{max(t['length'] for t in tgts)}，每个采 {a.n_per_target} 条")

    mp = os.path.join(ROOT, a.model)
    tok = load_qw35.load_tokenizer(mp, entry=a.entry)
    model = load_qw35.load_model(mp, entry=a.entry, dtype=torch.bfloat16,
                                 device_map=None)
    model = model.to("cuda").eval()
    # 这里只打类名长度和参数量，不打 type(model).__name__ —— 本地加载器会在内存里
    # 还原上游的类名，直接打印会把它写进日志。
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[run] 模型就位（类名已掩码，{len(type(model).__name__)} 字符）"
          f"  参数 {n_p/1e9:.2f}B  device={model.device}")

    t0 = time.perf_counter()
    eps = agent_loop.rollout(
        model, tok, [t["target"] for t in tgts], n_per_target=a.n_per_target,
        max_turns=1 if a.no_tools else a.max_turns,
        budget=a.budget, max_new_tokens=a.max_new_tokens,
        temperature=a.temperature, do_sample=not a.greedy,
        cache=not a.no_cache, batch_size=a.batch_size,
        tools=None if a.no_tools else "default", scaffold=a.scaffold,
        metas=[{"target_id": t["id"], "source": t.get("source"),
                "name": t.get("name")} for t in tgts])
    wall = time.perf_counter() - t0

    # ---------------- 事后核验（不计入预算，另记）
    import verify
    recs = []
    for e in eps:
        r = e.record(tok)
        for tag, seq in (("first", e.first_seq),
                         ("final", getattr(e, "final_seq", None)),
                         ("best", (e.sess.best[1] if e.sess.best else None))):
            if seq and len(seq) == len(e.target):
                try:
                    v = verify.verify_one(e.target, seq, want_umfe=False)
                    r[f"offline_{tag}_mfe_hit"] = bool(v["mfe_hit"])
                    r[f"offline_{tag}_bpd"] = v["bp_distance"]
                    r[f"offline_{tag}_p"] = v["p_target"]
                except Exception as ex:
                    r[f"offline_{tag}_error"] = f"{type(ex).__name__}: {ex}"
            else:
                r[f"offline_{tag}_mfe_hit"] = None
        recs.append(r)

    out = a.out or f"results/agentic/zeroshot_{os.environ.get('SLURM_JOB_ID','manual')}.jsonl"
    op = os.path.join(ROOT, out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if a.dump_first:
        dp = op.replace(".jsonl", "_convo.txt")
        with open(dp, "w") as fh:
            for e in eps[:a.dump_first]:
                fh.write(f"{'='*78}\n靶标 {e.target}\n{'='*78}\n")
                for m in e.messages:
                    fh.write(f"\n----- {m['role']} -----\n{m['content']}\n")
                fh.write("\n")
        print(f"[run] 对话原文 → {dp}")

    # ---------------- 汇总
    n = len(recs)
    any_call = sum(1 for r in recs if any(t.get("n_calls", 0) for t in r["turns"]))
    names = {}
    for r in recs:
        for t in r["turns"]:
            for nm in t.get("names", []):
                names[nm] = names.get(nm, 0) + 1
    solved_tool = sum(1 for r in recs if r["solved_at_turn"] is not None)
    stops = {}
    for r in recs:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    pref = [r.get("prefix", {}).get("prefix_ok") for r in recs if r.get("prefix")]

    print(f"\n{'='*70}\n零样本 agentic rollout 汇总（{n} 条，墙钟 {wall:.0f}s）\n{'='*70}")
    print(f"  至少发出过一次可解析的工具调用 : {any_call}/{n} = {any_call/max(1,n):.1%}")
    print(f"  工具调用分布                   : {names or '（一次都没有）'}")
    print(f"  episode 内判出 SOLVED（bpd=0） : {solved_tool}/{n}")
    print(f"  停止原因                       : {stops}")
    if pref:
        print(f"  token 前缀性质成立             : {sum(1 for x in pref if x)}/{len(pref)}")
    chg = [r["mfe_equiv_charged"] for r in recs]
    print(f"  mfe-等效花费                   : 均值 {sum(chg)/max(1,n):.2f}，"
          f"最大 {max(chg):.2f}（上限 {a.budget}）")
    print(f"  非法序列次数                   : {sum(r['n_malformed'] for r in recs)}")

    # §6.3 要的那条诊断曲线的 step-0 取值：非法率按配对数分层。
    # RL 之后非法率压到接近 0，才是「模型自己学会碱基互补」的直接证据，
    # 所以起点必须量出来，否则后面没有可比的基线。
    print(f"\n  —— §6.3 的合法率（长度正确 + 配对互补），按配对数分层 ——")
    buckets = [(0, 15), (15, 30), (30, 10 ** 9)]
    for lo, hi in buckets:
        sub = [r for r in recs if lo <= r["n_pairs"] < hi]
        if not sub:
            continue
        n_ans, n_len, n_leg = 0, 0, 0
        for r in sub:
            s = r.get("final_seq") or r.get("first_seq")
            if not s:
                continue
            n_ans += 1
            lg = T.legality(r["target"], s)
            n_len += bool(lg["len_ok"] and lg["alpha_ok"])
            n_leg += bool(lg["pairs_ok"] and lg["len_ok"])
        lab = f"{lo}–{hi if hi < 10**9 else '∞'} 对"
        print(f"    {lab:12s} n={len(sub):3d}  给出序列 {n_ans:3d}  "
              f"长度对 {n_len:3d}  配对全互补 {n_leg:3d}"
              + (f"  → 合法率 {n_leg/n_ans:.1%}" if n_ans else ""))

    print(f"\n  —— handoff §6.4 的 turn-0 vs turn-k（事后核验，不计预算）——")
    for tag, label in (("first", "turn-0 的第一条候选"),
                       ("final", "最终答案"), ("best", "episode 内 p 最高的候选")):
        hit = [r.get(f"offline_{tag}_mfe_hit") for r in recs]
        have = [h for h in hit if h is not None]
        print(f"    {label:22s} 给出 {len(have)}/{n} 条，MFE 命中 "
              f"{sum(1 for h in have if h)}/{len(have) if have else 0}")

    print(f"\n[run] 写了 {op}")
    print("DONE_AGENTIC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
