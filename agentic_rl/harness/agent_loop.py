"""多轮 agentic rollout（要求 ②）—— 用**骨干自带的 Jinja 模板**跑工具循环。

为什么是模板的 `tools=` / `role:"tool"`，而不是自己拼 `<fold>` 用户轮：

  1. 要求 ② 写的就是「Agentic Tool 整合 + 该骨干的 Jinja 模板」。模板里
     `<tools>` 块和 `<tool_call><function=…>` 这套格式是模型 post-train 时见过的，
     自己另发明一套等于把零样本能力扔掉 —— 而要求 ① 是**不做 SFT**，
     零样本能力就是我们唯一的起点。

  2. 🚨 还顺手绕开了 render_sft.py 开头记的那个坑。模板只给
     **最后一个 user 查询之后**的 assistant 轮插 `<think>\\n\\n</think>`；
     把折叠反馈写成普通 user 轮时，第 k 轮在第 k+1 轮的上下文里会被剥掉 think，
     于是「整段渲染」和「逐轮渲染」不构成前缀关系（实测 150 条里 97 条失败，
     多轮 SFT 的 loss mask 会静默盖错）。
     而模板里 `ns.multi_step_tool` 这段逻辑**跳过 `<tool_response>` 开头的 user 轮**
     去找最后一个真查询：折叠反馈走 `role:"tool"` 时，`last_query_index` 一直停在
     最初那条 `<struct>` 查询上，所有 assistant 轮都在它之后 → 每轮都带 think，
     前缀关系成立。
     **但这是推理出来的，不是假设**：每个 episode 都实算一次前缀校验并记
     `prefix_ok`，不成立就退回「每轮一条独立样本」，绝不默认它成立。

  3. thinking 一律关（模板里 `enable_thinking` 不传就是
     `<think>\\n\\n</think>\\n\\n`），与 handoff §2 的格式和 token 账一致。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render(tok, messages, tools) -> str:
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                   tokenize=False)


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def _rstrip_ws_ids(tok, ids: list[int]) -> list[int]:
    """从尾部剥掉纯空白 token。

    模板会对 assistant 的 content 做 `|trim`，所以生成末尾的换行在下一轮的
    上下文里本来就不存在。先在 token 层面剥掉，拼出来的序列才和模板一致。
    """
    out = list(ids)
    while out:
        piece = tok.decode([out[-1]], skip_special_tokens=False)
        if piece != "" and piece.strip() == "":
            out.pop()
        else:
            break
    return out


class Episode:
    """一个靶标的一条轨迹。"""

    def __init__(self, target: str, tools, budget=None, cache=True, idx=0, meta=None,
                 scaffold="none"):
        self.idx = idx
        self.target = T.despace(target)
        self.meta = meta or {}
        self.scaffold = scaffold
        self.sess = T.ToolSession(self.target, budget=budget, cache=cache)
        self.tools = tools
        pt = T.pairs_of(self.target)
        body = (f"<struct> {T.spaced(self.target)} </struct>\n"
                f"length {len(self.target)}, {len(pt)} base pairs.\n")
        if scaffold == "pairs":
            # 🚨 中间条件：给**免费**的配对表和明确的长度要求，但**不给序列**。
            #    为什么需要它：scaffold=seed 下「复述那条序列」是吸收态
            #    （2026-12-04 实测：原版 GRPO 10 步内收敛到 R 精确 0、24/24 逐字节抄、
            #    不再调工具）。而 scaffold=none 又太弱（模型产出 0 条配对合法的序列）。
            #    这一档严格多于 none、严格少于 seed：prompt 里**没有可抄的序列**，
            #    但「哪些位置必须互补」是直接给的（T1 的价格本来就是 0）。
            body += (
                "pairs  " + " ".join(f"({a},{b})" for a, b in pt) + "\n"
                + "unpaired  " + " ".join(
                    str(i) for i, c in enumerate(self.target, 1) if c == ".") + "\n"
                f"Write a sequence of exactly {len(self.target)} letters. For every pair "
                f"(i,j) above, position i and position j must be complementary "
                f"(G-C, C-G, A-U, U-A, G-U or U-G). Write it space-separated so it lines "
                f"up with the structure above."
            )
            self.seed = None
        elif scaffold == "seed":
            # 两样东西都是 cost 0：配对列表（T1 的价格就是 0）和按互补规则造的起始序列。
            # 所以给出来不改变「折叠预算」这条主轴的任何口径。
            seed = T.seed_sequence(self.target)
            body += (
                "pairs  " + " ".join(f"({a},{b})" for a, b in pt) + "\n"
                f"Here is a starting candidate with the correct length and all pairs "
                f"complementary (cost 0 to produce):\n"
                f"<seq> {T.spaced(seed)} </seq>\n"
                f"It will probably not fold into the target yet. Measure it, read the "
                f"diagnostics, and change individual positions. Always keep exactly "
                f"{len(self.target)} letters, and write the sequence space-separated so "
                f"it lines up with the structure above."
            )
            self.seed = seed
        else:
            self.seed = None
        self.messages = [
            {"role": "system", "content": T.SYSTEM_TEXT if tools else T.SYSTEM_TEXT_NOTOOLS},
            {"role": "user", "content": body},
        ]
        self.turns: list[dict] = []
        self.trace: list[dict] = []        # 每轮 (prompt_ids, gen_ids)
        self.ids: list[int] | None = None  # 按 token 拼出来的完整轨迹
        self.mask: list[int] = []          # 1 = 模型生成的 token（算 loss）
        self.tmpl_ok: list[bool] = []      # 每轮与模板全量渲染的逐 token 比对
        self.n_noop = 0                    # 既没调工具也没给合法序列的轮数
        self.max_noop = 3
        self.done = False
        self.stop = None
        self.first_seq = None              # turn-0 候选（§6.4 的 turn-0 vs turn-k 消融）
        self.solved_at = None              # 第一次 bpd=0 的轮号

    # --------------------------------------------------------------- 一轮推进
    def input_ids(self, tok) -> list[int]:
        """turn-0 用模板渲染；之后直接返回拼好的 ids（见 docstring 第 4 点）。"""
        if self.ids is None:
            self.ids = _ids(tok, render(tok, self.messages, self.tools))
            self.mask = [0] * len(self.ids)
        return self.ids

    def _tool_suffix(self, results: list[dict]) -> str:
        """按模板约定构造「assistant 收尾 + tool_response 块 + 下一轮 generation
        prompt」。连续的 tool 消息被模板合并进**一个** user 轮，这里照抄那套拼法；
        content 也要 trim，因为模板会 trim。"""
        out = "<|im_end|>\n<|im_start|>user"
        for r in results:
            out += "\n<tool_response>\n" + r["result"].strip() + "\n</tool_response>"
        out += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return out

    def _advance(self, tok, gen_ids, results, truncated: bool) -> None:
        """把生成的 token 原样接上，再接按模板约定构造的 suffix，并与模板全量渲染比对。"""
        if gen_ids is None or self.ids is None:
            return
        g = _rstrip_ws_ids(tok, list(gen_ids))
        self.ids = self.ids + g
        self.mask = self.mask + [1] * len(g)
        if results is not None:
            suf = _ids(tok, self._tool_suffix(results))
            self.ids = self.ids + suf
            self.mask = self.mask + [0] * len(suf)
            # 校验：构造的 suffix 必须和模板全量渲染逐 token 一致。
            # 不一致就记下来 —— 绝不悄悄跑下去。
            want = _ids(tok, render(tok, self.messages, self.tools))
            self.tmpl_ok.append(want == self.ids)

    def step(self, tok, gen_text: str, prompt_ids=None, gen_ids=None,
             truncated: bool = False) -> None:
        if prompt_ids is not None:
            self.trace.append({"prompt_ids": prompt_ids, "gen_ids": gen_ids or [],
                               "truncated": bool(truncated)})
        calls = T.parse_tool_calls(gen_text)
        rec = {"turn": len(self.turns), "n_calls": len(calls),
               "truncated": bool(truncated),
               "charged_before": round(self.sess.charged, 4)}

        # turn-0 候选：模型第一次提到的那条序列，不管它是拿去 fold 还是直接当答案
        if self.first_seq is None:
            cand = None
            for c in calls:
                for k in ("sequence", "sequences"):
                    v = c["arguments"].get(k)
                    if v:
                        cand = T.despace(str(v).splitlines()[0])
                        break
                if cand:
                    break
            if cand is None:
                cand = T.parse_final_seq(gen_text, len(self.target))
            # 长度必须相等。不卡的话自由文本里凑出来的 ACGU 串会被当成候选。
            if cand and len(cand) == len(self.target) and set(cand) <= T.ALPHABET:
                self.first_seq = cand

        if not calls:
            seq = T.parse_final_seq(gen_text, len(self.target))
            self.messages.append({"role": "assistant", "content": gen_text})
            if seq and len(seq) == len(self.target):
                self.final_seq = seq
                self.done = True
                self.stop = "final_answer"
                rec.update(kind="final", final_seq=seq)
                self.turns.append(rec)
                self._advance(tok, gen_ids, None, truncated)
                return
            # 🚨 既没工具调用、也没给出合法序列 —— 第一版在这里**直接结束 episode**，
            #    结果 2026-12-04 的零样本实测里 48/48 全以 no_tool_no_seq 收场：
            #    模型把 token 预算花在推理上、还没走到给序列就被判了出局。
            #    这不是模型不会，是环境太early地放弃了。改成：把问题告诉它、继续下一轮。
            #    （§6.3 的原则就是「每个工具结果都告诉它还差什么」，这里同理。）
            self.n_noop += 1
            why = ("truncated mid-sentence" if truncated
                   else ("gave a sequence of the wrong length" if seq else "no sequence found"))
            nudge = [{"name": "system", "result":
                      f"No tool call was found in your last message, and no usable final "
                      f"answer either ({why}). You have {len(self.target)} positions to fill. "
                      f"Either call a tool now, or reply with exactly {len(self.target)} "
                      f"letters over A/C/G/U wrapped as <seq> ... </seq>. "
                      f"Keep any explanation to one sentence."}]
            self.messages.append({"role": "tool", "name": "system",
                                  "content": nudge[0]["result"]})
            rec.update(kind="noop", final_seq=seq, nudged=True)
            self.turns.append(rec)
            self._advance(tok, gen_ids, nudge, truncated)
            if self.n_noop >= self.max_noop:
                self.done = True
                self.stop = "noop_limit"
            return

        # assistant 轮：content 里已含 <tool_call> 原文，所以**不要**再传 tool_calls，
        # 否则模板会把同一次调用渲染两遍。
        self.messages.append({"role": "assistant", "content": gen_text})
        results = []
        for c in calls:
            out = self.sess.call(c["name"], c["arguments"])
            results.append({"name": c["name"], "result": out})
            if "MFE_HIT" in out and self.solved_at is None:
                self.solved_at = len(self.turns)
        for r in results:
            self.messages.append({"role": "tool", "name": r["name"], "content": r["result"]})
        rec.update(kind="tools", names=[c["name"] for c in calls],
                   charged_after=round(self.sess.charged, 4),
                   solved=self.solved_at == len(self.turns))
        self.turns.append(rec)
        self._advance(tok, gen_ids, results, truncated)
        if self.solved_at is not None:
            self.done = True
            self.stop = "solved"
        elif self.sess.over_budget():
            self.done = True
            self.stop = "budget"

    # ------------------------------------------------------------- 前缀校验
    def prefix_check(self, tok) -> dict:
        """逐轮 prompt 是否构成一条线性 token 序列（见模块 docstring 第 2 点）。"""
        ok = True
        detail = []
        full: list[int] = []
        for k, t in enumerate(self.trace):
            p = t["prompt_ids"]
            if k == 0:
                full = list(p) + list(t["gen_ids"])
                detail.append({"turn": 0, "ok": True, "prompt_len": len(p)})
                continue
            good = len(p) >= len(full) and p[:len(full)] == full
            ok = ok and good
            detail.append({"turn": k, "ok": bool(good), "prompt_len": len(p),
                           "prev_full_len": len(full)})
            full = list(p) + list(t["gen_ids"])
        return {"prefix_ok": bool(ok), "turns": detail, "n_turns": len(self.trace)}

    def training_seq(self) -> dict:
        """按构造拼出来的一条线性 token 序列 + loss mask。

        `template_ok` 全为 True 才说明它和模板全量渲染逐 token 一致。
        """
        return {"ids": list(self.ids or []), "mask": list(self.mask),
                "template_ok": all(self.tmpl_ok) if self.tmpl_ok else True,
                "n_tmpl_checks": len(self.tmpl_ok)}

    def record(self, tok=None) -> dict:
        out = {"idx": self.idx, "target": self.target, "length": len(self.target),
               "n_pairs": len(T.pairs_of(self.target)),
               "n_turns": len(self.turns), "stop": self.stop,
               "solved_at_turn": self.solved_at,
               "n_noop": self.n_noop, "scaffold": self.scaffold,
               "seed_seq": self.seed,
               "template_ok": (all(self.tmpl_ok) if self.tmpl_ok else None),
               "n_tmpl_checks": len(self.tmpl_ok),
               "n_tokens": len(self.ids or []),
               "n_loss_tokens": sum(self.mask),
               "first_seq": self.first_seq,
               "final_seq": getattr(self, "final_seq", None),
               "best_p": (self.sess.best[0] if self.sess.best else None),
               "best_seq": (self.sess.best[1] if self.sess.best else None),
               "turns": self.turns}
        out.update(self.sess.stats())
        out.update(self.meta)
        if tok is not None and self.trace:
            out["prefix"] = self.prefix_check(tok)
        return out


# ------------------------------------------------------------------ 批量 rollout
def rollout(model, tok, targets, n_per_target=1, max_turns=6, budget=None,
            max_new_tokens=512, temperature=1.0, do_sample=True, cache=True,
            batch_size=16, log=print, metas=None, tools="default",
            scaffold="none"):
    """同一组（同靶标多条轨迹）一起生成。每条轨迹有自己的 ToolSession。

    `tools=None` 走无工具对照（单轮、零折叠），系统提示也随之换掉。
    """
    import torch

    if tools == "default":
        tools = T.tool_schemas()
    eps = []
    for ti, tg in enumerate(targets):
        for j in range(n_per_target):
            eps.append(Episode(tg, tools, budget=budget, cache=cache,
                               scaffold=scaffold,
                               idx=ti * n_per_target + j,
                               meta={"target_idx": ti, "sample": j,
                                     **((metas or [{}] * len(targets))[ti])}))

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.perf_counter()
    for turn in range(max_turns):
        active = [e for e in eps if not e.done]
        if not active:
            break
        for s in range(0, len(active), batch_size):
            chunk = active[s:s + batch_size]
            # 🚨 喂的是**拼好的 token id**，不是重新渲染的文本（docstring 第 4 点）。
            seqs = [e.input_ids(tok) for e in chunk]
            L = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, x in enumerate(seqs):          # 左填充
                inp[j, L - len(x):] = torch.tensor(x)
                att[j, L - len(x):] = 1
            inp, att = inp.to(model.device), att.to(model.device)
            with torch.no_grad():
                out = model.generate(input_ids=inp, attention_mask=att,
                                     max_new_tokens=max_new_tokens,
                                     do_sample=do_sample,
                                     temperature=temperature if do_sample else None,
                                     top_p=0.95 if do_sample else None,
                                     pad_token_id=pad_id)
            for bi, e in enumerate(chunk):
                gen = out[bi, L:]
                gl = [int(t) for t in gen.tolist()]
                # 只剥尾部的 pad（生成提前结束时 generate 会补 pad）
                while gl and gl[-1] == pad_id:
                    gl.pop()
                trunc = len(gl) >= max_new_tokens
                txt = tok.decode(gl, skip_special_tokens=True)
                e.step(tok, txt, prompt_ids=list(seqs[bi]), gen_ids=gl, truncated=trunc)
        log(f"[rollout] turn {turn}: {len(active)} 条在跑，"
            f"{sum(1 for e in eps if e.done)}/{len(eps)} 已结束，"
            f"{time.perf_counter() - t0:.1f}s")
    for e in eps:
        if not e.done:
            e.stop = "max_turns"
    return eps


# ------------------------------------------------------------------- 自测（CPU）
_SCRIPT = [
    # turn 0 就带候选，这样 first_seq（turn-0 消融用）也能被验到
    "Rank two candidates first.\n<tool_call>\n<function=energy_of>\n<parameter=sequences>\n"
    "{C1}\n{C2}\n</parameter>\n<parameter=structure>\n{T}\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=ensemble>\n<parameter=sequence>\n{C1}\n</parameter>\n</function>\n</tool_call>",
    # fold 会判出 MFE_HIT → episode 在这一轮结束，后面的脚本不会执行
    "<tool_call>\n<function=fold>\n<parameter=sequence>\n{C1}\n</parameter>\n</function>\n</tool_call>",
]


def _random_struct(rng, L: int) -> str:
    """随机但**合法**的点括号串：只用来喂自测，不参与任何实验。"""
    s = ["."] * L
    i = 0
    while i < L - 12:
        if rng.random() < 0.45:
            # 🚨 上界可能小于下界：min(8, (L-i)//2-2) 在尾部会跌到 <2，
            #    randint(2, 1) 直接抛 ValueError（2026-12-04 自测就是这么炸的）。
            hi = min(8, (L - i) // 2 - 3)
            if hi < 2:
                break
            stem = rng.randint(2, hi)
            loop = rng.randint(3, 8)
            if i + 2 * stem + loop > L:
                break
            for k in range(stem):
                s[i + k] = "("
                s[i + 2 * stem + loop - 1 - k] = ")"
            i += 2 * stem + loop
        else:
            i += 1
    return "".join(s)


def selftest(target="(((((.....))..((.........)))))") -> int:
    """不碰 GPU、不碰模型：用写死的脚本驱动工具层，验计费/缓存/解析/非法计数。"""
    import rnaenv
    rnaenv.pin_env()
    c1 = "GGCGCUAAAUGCAACGGAAAAAAAACGGCC"
    c2 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    e = Episode(target, T.tool_schemas())
    for s in _SCRIPT:
        if e.done:
            break
        e.step(None, s.replace("{T}", target).replace("{C1}", c1).replace("{C2}", c2))
    r = e.record()
    print(json.dumps({k: v for k, v in r.items() if k != "turns"}, ensure_ascii=False, indent=2))
    for t in r["turns"]:
        print("  ", t)

    bad = []
    # 价目表（§1）：energy_of 2 条 x0.007 + ensemble 0.854 + fold 1.0
    want = 2 * T.COST["energy_of"] + T.COST["ensemble"] + T.COST["fold"]
    if abs(r["mfe_equiv_charged"] - want) > 1e-6:
        bad.append(f"计费错：{r['mfe_equiv_charged']} != {want}")
    for k in ("energy_of", "ensemble", "fold"):
        if r["calls_charged"].get(k) != 1:
            bad.append(f"调用计数错：{k} 应为 1，实为 {r['calls_charged'].get(k)}")
    if r["solved_at_turn"] != 2:
        bad.append(f"SOLVED 应在 turn 2 判出，实为 {r['solved_at_turn']}")
    if r["stop"] != "solved":
        bad.append(f"停止原因应为 solved，实为 {r['stop']}")
    if r["first_seq"] != c1:
        bad.append(f"turn-0 候选应为那条已知解，实为 {r['first_seq']!r}")
    if not r["best_p"] or r["best_p"] < 0.1:
        bad.append(f"best_p 没记上或太小：{r['best_p']}")
    # pair_table 是免费的，单独验
    before = e.sess.charged
    pt_out = e.sess.call("pair_table", {"structure": target})
    if abs(e.sess.charged - before) > 1e-12 or "n_pairs=7" not in pt_out:
        bad.append(f"pair_table 不该计费 / 配对数不对：{pt_out[:60]!r}")
    # 🚨 自由文本里不能被凑出候选序列（2026-12-04 实际踩到的那个坑）
    junk = T.parse_final_seq("I will look at the target first.", len(target))
    if junk is not None:
        bad.append(f"自由文本被当成序列了：{junk!r}")
    tagged = T.parse_final_seq(f"<seq> {T.spaced(c1)} </seq>", len(target))
    if tagged != c1:
        bad.append(f"带标签的答案没解析对：{tagged!r}")

    # 脚手架：seed_sequence 必须**按构造**长度正好且配对全互补，
    # 否则开场就给模型一条非法序列，比不给更坏。随机靶标批量验。
    import random as _rd
    rng = _rd.Random(7)
    n_bad_seed = 0
    for _ in range(300):
        L = rng.randint(20, 200)
        st = T.despace(_random_struct(rng, L))
        sd = T.seed_sequence(st)
        lg = T.legality(st, sd)
        if not (lg["len_ok"] and lg["alpha_ok"] and lg["pairs_ok"]):
            n_bad_seed += 1
    if n_bad_seed:
        bad.append(f"seed_sequence 在 {n_bad_seed}/300 个随机靶标上不合法")
    else:
        print("  ✅ seed_sequence 在 300 个随机靶标上全部「长度正好 + 配对全互补」")

    # 🚨 回归测试：模型给的结构直接喂进 ViennaRNA 的 C 层会 segfault
    #    （2026-12-04 作业 54157581 实测 rc=139，跑了 8 分钟后 core dump）。
    #    当时只给 pair_table 加了校验，另外三个把 structure 传进 C 层的工具
    #    一个都没管。所以这里对**每个**接受 structure 的工具逐一开火。
    bad_structs = [
        ".(.(.(.(.(.(",                      # 全是未匹配的 '('
        "))))((((",                          # ')' 先出现
        "((((" + "." * 200 + "))))",          # 长度与靶标不符
        "(((...)))",                         # 平衡但长度不符
        "ACGU",                              # 根本不是点括号
        "((.." + chr(0) + "..))",             # 含 NUL
    ]
    # 注意：**空串不在上面这张表里**。`args.get("structure") or self.target`
    # 把空串当成「没传这个参数」→ 用靶标，这是有意的语义。
    # 第一版把 "" 当非法输入，于是 4 个工具各报一次假阳性。下面单独正向验它。
    n_fuzz = 0
    for nm in ("pair_table", "energy_of", "energy_breakdown", "ensemble"):
        for bs in bad_structs:
            args = {"structure": bs}
            if nm in ("energy_breakdown", "ensemble"):
                args["sequence"] = c1
            if nm == "energy_of":
                args["sequences"] = c1
            out = e.sess.call(nm, args)
            n_fuzz += 1
            if not isinstance(out, str) or "error" not in out.lower():
                bad.append(f"{nm} 没挡住非法结构 {bs[:16]!r}：{str(out)[:70]!r}")
    if any("没挡住非法结构" in b for b in bad):
        print(f"  ❌ {len(bad_structs)} 种非法输入里有没挡住的（见下）")
    else:
        print(f"  ✅ 四个接受 structure 的工具 × {len(bad_structs)} 种非法输入 = "
              f"{n_fuzz} 次全部被挡下（不进 C 层）")
    # 正向：不传 structure（或传空）= 用靶标
    for nm, extra in (("pair_table", {}), ("energy_of", {"sequences": c1})):
        for st_arg in ({}, {"structure": ""}):
            out = e.sess.call(nm, {**extra, **st_arg})
            if "error" in out.lower():
                bad.append(f"{nm} 在不传 structure 时应该用靶标，却报错：{out[:60]!r}")
    # energy_of 的候选条数上限
    many = e.sess.call("energy_of", {"sequences": "\n".join([c1] * 500),
                                     "structure": target})
    if "error" in many.lower():
        bad.append("energy_of 对 500 条候选报错了，应该是截断而不是报错")
    # 缓存：同一条序列再 fold 一次，requested+1 而 charged 不变
    before = e.sess.charged
    e.sess.call("fold", {"sequence": c1})
    if abs(e.sess.charged - before) > 1e-12:
        bad.append("缓存没生效：重复 fold 被重复计费")
    if e.sess.calls_requested.get("fold") != 2:
        bad.append("requested 没记到重复调用")
    # 非法序列不计费
    before = e.sess.charged
    out = e.sess.call("fold", {"sequence": "ACGU"})
    if "error" not in out or abs(e.sess.charged - before) > 1e-12:
        bad.append("长度不对的序列被折叠了或没报错")
    if e.sess.n_malformed < 1:
        bad.append("非法计数没加")
    # 解析器：多参数 + 多行值
    pc = T.parse_tool_calls("<tool_call>\n<function=energy_of>\n<parameter=sequences>\nAAA\nCCC\n"
                            "</parameter>\n<parameter=structure>\n...\n</parameter>\n</function>\n</tool_call>")
    if len(pc) != 1 or pc[0]["arguments"].get("sequences") != "AAA\nCCC":
        bad.append(f"解析器错：{pc}")

    print()
    if bad:
        for b in bad:
            print("❌", b)
        return 3
    print("✅ 工具层自测全过（计费 / 缓存 / 非法过滤 / 解析器 / SOLVED 判定）")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    ap.error("只有 --selftest 这一个独立入口；rollout 由 run_agentic.py / rl_drgrpo.py 调用")
