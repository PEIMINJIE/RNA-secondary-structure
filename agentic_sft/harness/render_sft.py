"""把 gen_sft.py 的记录渲染成 chat 轨迹 + loss mask（handoff §2.1 / §2.2 / §2.3）。

两个要点：

1. **空格分隔在这里才加**（§2.2）。jsonl 里存紧凑序列，渲染时每个位置之间插空格。
   已实测：目标 tokenizer 下空格分隔每位置正好 1 token，`|` 分隔反而 79/40（作业 53476578），
   所以 §2.2 写的那条「退路用 `|`」**不可用**，空格是唯一可行方案。

2. **loss mask 用「增量前缀相减」算**，不猜模板长什么样：
       pre = apply_chat_template(msgs[:i], add_generation_prompt=True)
       inc = apply_chat_template(msgs[:i+1])
       这一段 [len(pre), len(inc)) 就是第 i 轮 assistant 的 loss 区间。
   这样做的副作用正好是我们要的：模板在 assistant 轮前面插的 `<think>\n\n</think>`
   属于 `pre`，于是**不参与 loss**，而推理时它由 generation prompt 提供，格式一致。
   前缀性质每条都会校验（`prefix_ok`），不成立就报出来而不是悄悄算错。
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spaced(s: str) -> str:
    return " ".join(s)


def pairs_of(struct: str) -> list[tuple[int, int]]:
    st, out = [], []
    for i, c in enumerate(struct, 1):
        if c == "(":
            st.append(i)
        elif c == ")" and st:
            out.append((st.pop(), i))
    return sorted(out)


def fold_block(f: dict, with_pairs: bool = True) -> str:
    """§2.3 的诊断面板。got 必须完整写出（§2.3 的实测结论）。"""
    head = (f"<fold> bpd={f['bpd']} p={f['p']:.2e} ned={f['ned']:.3f}"
            + (f" gap={f['gap']:.2f}" if f.get("gap") is not None else ""))
    if f["bpd"] == 0:
        return head + " </fold>"
    lines = [head]
    if f.get("mfe"):
        lines.append(f"       got   {spaced(f['mfe'])}")
        if with_pairs:
            pg = pairs_of(f["mfe"])
            lines.append("       pairs_got  " + " ".join(f"({a},{b})" for a, b in pg))
    if f.get("bad_pairs"):
        lines.append("       bad_pairs  " + ",".join(str(i) for i in f["bad_pairs"]))
    return "\n".join(lines) + " </fold>"


def to_messages(rec: dict, system_text: str, keep_final_fold: bool = False) -> list[dict]:
    msgs = [{"role": "system", "content": system_text},
            {"role": "user", "content": f"<struct> {spaced(rec['target'])} </struct>"}]
    for t in rec["turns"]:
        msgs.append({"role": "assistant", "content": f"<seq> {spaced(t['seq'])} </seq>"})
        msgs.append({"role": "user", "content": fold_block(t["fold"])})
    msgs.append({"role": "assistant", "content": f"<seq> {spaced(rec['answer'])} </seq>"})
    if keep_final_fold:
        # §2.5 里最后还有一个 bpd=0 的 fold 块。训练时默认**不要**：它在最后一个
        # assistant 之后，全是被 mask 的 token，只占上下文不产生梯度。
        ae = dict(rec["answer_eval"])
        ae.setdefault("gap", 0.0)
        msgs.append({"role": "user", "content": fold_block(ae)})
    return msgs


IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def encode_manual(tok, msgs: list[dict], max_len: int | None = None,
                  loss_on_im_end: bool = True):
    """按 ChatML **逐段**拼 token，自己算 loss mask。这是默认路径。

    为什么不用 `apply_chat_template` 算掩码（实测，作业 53485962）：
      这个模板只给**最后一个** assistant 轮插 `<think>\\n\\n</think>`，前面的轮会被剥掉。
      于是「整段渲染」与「逐轮渲染」不是前缀关系 —— 150 条里 97 条前缀校验失败，
      掩码只盖住了一部分轮，loss 占比掉到 0.119（应为 ~0.32）。
      多轮 SFT 里这是个会静默算错梯度的坑。

    为什么**不要** think 块：
      §2 的格式里没有它，§2.4 的 token 账也没算它。更要紧的是自洽性 ——
      推理时第 k 轮是作为「最后一轮」生成的（带 think），但它进入第 k+1 轮的上下文时
      又会被模板剥掉；一条线性 token 序列没法同时满足两者。
      我们这个任务的输出格式是 `<seq> ... </seq>`，不需要思维链，
      所以训练和推理一律关掉 thinking，两边逐字节一致。

    `<|im_end|>` 计入 loss：否则模型学不到在哪停。
    """
    # 角色头与结束符是固定串，缓存起来：每条记录的 tokenizer 调用从约 27 次降到约 9 次
    # （只剩 body）。逐段拼的结果与未缓存时逐 token 相同。
    cache = getattr(tok, "_rna_fix_cache", None)
    if cache is None:
        cache = {}
        try:
            tok._rna_fix_cache = cache
        except Exception:
            pass
    def fixed(s: str):
        if s not in cache:
            cache[s] = tok(s, add_special_tokens=False)["input_ids"]
        return cache[s]

    ids: list[int] = []
    labels: list[int] = []
    for m in msgs:
        head = fixed(f"{IM_START}{m['role']}\n")
        body = tok(m["content"], add_special_tokens=False)["input_ids"]
        tail = fixed(f"{IM_END}\n")
        ids += head + body + tail
        if m["role"] == "assistant":
            labels += [-100] * len(head) + body + (tail if loss_on_im_end
                                                   else [-100] * len(tail))
        else:
            labels += [-100] * (len(head) + len(body) + len(tail))
    n_loss = sum(1 for x in labels if x != -100)
    info = {"n_tokens": len(ids), "n_loss": n_loss,
            "loss_frac": round(n_loss / max(1, len(ids)), 4), "prefix_ok": True}
    if max_len and len(ids) > max_len:
        ids, labels = ids[:max_len], labels[:max_len]
        info["truncated"] = True
        info["n_loss_after_trunc"] = sum(1 for x in labels if x != -100)
    return ids, labels, info


def encode(tok, msgs: list[dict], max_len: int | None = None):
    """旧路径：用 apply_chat_template 的增量前缀相减。**只作对照，别用来训练**
    （见 encode_manual 的说明：这个模板不满足前缀性质）。"""
    full_txt = tok.apply_chat_template(msgs, tokenize=False)
    full = tok(full_txt, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full)
    n_loss = 0
    prefix_ok = True
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre_txt = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        inc_txt = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
        pre = tok(pre_txt, add_special_tokens=False)["input_ids"]
        inc = tok(inc_txt, add_special_tokens=False)["input_ids"]
        if full[:len(pre)] != pre or full[:len(inc)] != inc:
            prefix_ok = False
            continue
        for j in range(len(pre), min(len(inc), len(full))):
            labels[j] = full[j]
            n_loss += 1
    info = {"n_tokens": len(full), "n_loss": n_loss, "prefix_ok": prefix_ok,
            "loss_frac": round(n_loss / max(1, len(full)), 4)}
    if max_len and len(full) > max_len:
        full, labels = full[:max_len], labels[:max_len]
        info["truncated"] = True
        info["n_loss_after_trunc"] = sum(1 for x in labels if x != -100)
    return full, labels, info


def load_prompts(path="data/prompts/prompts_100k.jsonl", limit=None):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line)["text"])
            if limit and len(out) >= limit:
                break
    return out


if __name__ == "__main__":
    import argparse
    from load_qw35 import load_tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="data/sft_pilot/p0.jsonl")
    ap.add_argument("--model", default="models/QW3.5-2B")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--show", type=int, default=1)
    a = ap.parse_args()

    tok = load_tokenizer(a.model)
    prompts = load_prompts(limit=2000) if os.path.exists(
        os.path.join(ROOT, "data/prompts/prompts_100k.jsonl")) else ["You design RNA sequences."]
    recs = []
    with open(os.path.join(ROOT, a.records) if not os.path.isabs(a.records) else a.records) as fh:
        for line in fh:
            recs.append(json.loads(line))
            if len(recs) >= a.n:
                break

    import statistics as st
    toks, lossf, trunc, mism, old_bad = [], [], 0, 0, 0
    for i, r in enumerate(recs):
        msgs = to_messages(r, prompts[r.get("prompt_variant_id", 0) % len(prompts)])
        ids, labels, info = encode_manual(tok, msgs, a.max_len)
        toks.append(info["n_tokens"])
        lossf.append(info["loss_frac"])
        trunc += bool(info.get("truncated"))
        # 自检 1：逐段拼 token 必须等于整串 tokenize（边界不能有合并）
        joined = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in msgs)
        whole = tok(joined, add_special_tokens=False)["input_ids"]
        if whole[:len(ids)] != ids:        # 截断的条目只比前 len(ids) 个
            mism += 1
        # 自检 2：旧路径（模板相减）失败多少条，作为对照留痕
        _, _, oi = encode(tok, msgs, a.max_len)
        old_bad += (not oi["prefix_ok"])
        if i < a.show:
            print("=" * 74)
            print(tok.decode(ids)[:1200])
            print("=" * 74)
            print("带 loss 的 token（解码后，应当只有 assistant 的 <seq> 段 + 结束符）:")
            print(repr(tok.decode([x for x in labels if x != -100])[:400]))
    print(f"\nn={len(recs)}  token 数: 中位 {int(st.median(toks))} / 最大 {max(toks)}")
    print(f"loss 占比: 中位 {st.median(lossf):.3f} / 最小 {min(lossf):.3f} / 最大 {max(lossf):.3f}"
          f"   （handoff §2.4 估 36%；本 tokenizer 下 L=60/4 轮实测 32%）")
    print(f"逐段拼 vs 整串 tokenize 不一致: {mism} 条（必须是 0）")
    print(f"超 {a.max_len} 被截断: {trunc} 条")
    print(f"对照：用 apply_chat_template 相减会失败 {old_bad}/{len(recs)} 条 —— 所以不用它")
