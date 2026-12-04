"""骨干自带 Jinja 模板在**多轮工具循环**下的三件实测（要求 ②）。

要验的三条，前两条都是「会静默算错」的类型：

  1. **前缀性质**。render_sft.py 记过：模板只给最后一个 user 查询之后的
     assistant 轮插 `<think>\\n\\n</think>`，把折叠反馈写成普通 user 轮时
     150 条里 97 条前缀校验失败，多轮 loss mask 会静默盖错。
     这里并排测两种写法 —— 反馈走 `role:"tool"` vs 走 `role:"user"` ——
     看模板里 `ns.multi_step_tool` 跳过 `<tool_response>` 的那段逻辑
     是否真的把 `last_query_index` 钉在最初的查询上。
     结论只认实测，不认推理。

  2. **tool_call 原文会不会被渲染两遍**。assistant 的 content 里已经有
     `<tool_call><function=…>` 原文；如果同时填 `tool_calls` 字段，
     模板会再拼一遍。渲染两遍的 prompt 看上去正常，但模型会学到
     「每次调用要写两遍」。

  3. **thinking 默认是关的**（`enable_thinking` 不传 → `<think>\\n\\n</think>\\n\\n`），
     与 handoff §2 的格式和 §2.4 的 token 账一致。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TARGET = "(((((.....))..((.........)))))"
SEQ = "GGCGCUAAAUGCAACGGAAAAAAAACGGCC"


def convo(feedback_role: str, n_turns: int = 3, with_tool_calls_field: bool = False):
    """造一条 n_turns 轮的工具循环。feedback_role ∈ {"tool","user"}。"""
    msgs = [{"role": "system", "content": T.SYSTEM_TEXT},
            {"role": "user", "content": f"<struct> {T.spaced(TARGET)} </struct>"}]
    for k in range(n_turns):
        call = (f"<tool_call>\n<function=fold>\n<parameter=sequence>\n{SEQ}\n"
                f"</parameter>\n</function>\n</tool_call>")
        a = {"role": "assistant", "content": f"try candidate {k}.\n" + call}
        if with_tool_calls_field:
            a["tool_calls"] = [{"type": "function",
                                "function": {"name": "fold", "arguments": {"sequence": SEQ}}}]
        msgs.append(a)
        body = f"<fold> bpd={6 - 2 * k} p=1.0e-0{k + 3} ned=0.4{k} </fold>"
        if feedback_role == "tool":
            msgs.append({"role": "tool", "name": "fold", "content": body})
        else:
            msgs.append({"role": "user", "content": body})
    return msgs


def prefix_report(tok, msgs, tools):
    """逐轮增量渲染是否构成**一条**token 前缀链。

    🚨 这里要测两件事，而且必须分开报 —— 只测第一件会得出假的「成立」：

      (a) 单链：`render(msgs[:i], gen=True)` 是不是
          `render(msgs[:i+1])` 的前缀。
          这一条**两种写法都成立**，因为在那一步上，第 i 轮 assistant
          确实在「最后一个真查询」之后，两边都带 think 块。

      (b) 链条一致性：第 i 步的 `inc` 是不是第 i+1 步的 `pre` 的前缀。
          这才是多轮的实际需求 —— 对话长出去之后，早先那个 assistant 轮
          会不会**回头被改写**。折叠反馈走普通 user 轮时，模板的
          `ns.last_query_index` 会被后来的 user 轮顶到后面，于是早先的
          assistant 轮掉出「最后查询之后」的范围、think 块被剥掉，
          历史被改写。走 `role:"tool"` 时 `<tool_response>` 开头的 user 轮
          会被跳过，`last_query_index` 钉在最初那条查询上，历史才稳定。

    render_sft.py 记的那 97/150 条失败就是 (b)，不是 (a)。
    """
    def R(ms, gen):
        return tok.apply_chat_template(ms, tools=tools, add_generation_prompt=gen,
                                       tokenize=False)

    def ids(s):
        return tok(s, add_special_tokens=False)["input_ids"]

    rows, link_ok, chain_ok = [], True, True
    prev_inc = None
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = ids(R(msgs[:i], True))          # 到这一轮为止 + generation prompt
        inc = ids(R(msgs[:i + 1], False))     # 含这一轮 assistant
        ok1 = len(inc) >= len(pre) and inc[:len(pre)] == pre
        ok2 = True if prev_inc is None else (
            len(pre) >= len(prev_inc) and pre[:len(prev_inc)] == prev_inc)
        link_ok = link_ok and ok1
        chain_ok = chain_ok and ok2
        rows.append({"assistant_at": i, "link_ok": bool(ok1), "chain_ok": bool(ok2),
                     "pre": len(pre), "inc": len(inc),
                     "prev_inc": (len(prev_inc) if prev_inc else None),
                     "assistant_span": len(inc) - len(pre)})
        prev_inc = inc
    return {"link_ok": link_ok, "chain_ok": chain_ok,
            "ok": link_ok and chain_ok, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/QW3.5-2B")
    ap.add_argument("--entry", default="QW35_2B")
    ap.add_argument("--out", default="results/template_check.json")
    a = ap.parse_args()

    import load_qw35
    tok = load_qw35.load_tokenizer(os.path.join(ROOT, a.model), entry=a.entry)
    tools = T.tool_schemas()
    res = {"model": a.model, "n_tools": len(tools)}

    print("=== 1. 前缀性质：折叠反馈走 role:\"tool\" vs 走 role:\"user\" ===")
    print("    link = 单步前缀（两种写法都会过，别只看这个）")
    print("    chain = 对话长出去之后历史没被改写（多轮真正需要的那条）")
    for role in ("tool", "user"):
        rep = prefix_report(tok, convo(role, n_turns=4), tools)
        res[f"prefix_{role}"] = rep
        print(f"  反馈走 role=\"{role}\" : link_ok={rep['link_ok']}  "
              f"chain_ok={rep['chain_ok']}")
        for r in rep["rows"]:
            print(f"      assistant@{r['assistant_at']}  link={r['link_ok']} "
                  f"chain={r['chain_ok']}  pre={r['pre']} inc={r['inc']} "
                  f"prev_inc={r['prev_inc']} span={r['assistant_span']}")

    print("\n=== 2. tool_call 会不会渲染两遍 ===")
    one = tok.apply_chat_template(convo("tool", 1, with_tool_calls_field=False),
                                 tools=tools, add_generation_prompt=False, tokenize=False)
    two = tok.apply_chat_template(convo("tool", 1, with_tool_calls_field=True),
                                 tools=tools, add_generation_prompt=False, tokenize=False)
    res["tool_call_occurrences"] = {"content_only": one.count("<function=fold>"),
                                    "content_plus_field": two.count("<function=fold>")}
    print(f"  只写在 content 里      : <function=fold> 出现 {one.count('<function=fold>')} 次")
    print(f"  content + tool_calls 字段: <function=fold> 出现 {two.count('<function=fold>')} 次")

    print("\n=== 3. thinking 默认开关 ===")
    g = tok.apply_chat_template(convo("tool", 1)[:2], tools=tools,
                                add_generation_prompt=True, tokenize=False)
    tail = g[-40:]
    res["gen_prompt_tail"] = tail
    res["thinking_off_by_default"] = "<think>\n\n</think>" in g
    print(f"  generation prompt 尾部: {tail!r}")
    print(f"  默认 thinking 关闭: {res['thinking_off_by_default']}")

    print("\n=== 4. tools 块是否真的进了 prompt ===")
    res["tools_block_present"] = "<tools>" in g
    res["tool_names_in_prompt"] = [t["function"]["name"] for t in tools
                                   if t["function"]["name"] in g]
    res["prompt_tokens_with_tools"] = len(tok(g, add_special_tokens=False)["input_ids"])
    no_tools = tok.apply_chat_template(convo("tool", 1)[:2], add_generation_prompt=True,
                                       tokenize=False)
    res["prompt_tokens_no_tools"] = len(tok(no_tools, add_special_tokens=False)["input_ids"])
    print(f"  <tools> 块在: {res['tools_block_present']}；"
          f"5 个工具名都在: {len(res['tool_names_in_prompt'])}/5")
    print(f"  带工具声明 {res['prompt_tokens_with_tools']} token，"
          f"不带 {res['prompt_tokens_no_tools']} token "
          f"→ 工具声明本身占 {res['prompt_tokens_with_tools'] - res['prompt_tokens_no_tools']} token")

    print("\n=== 5. 靶标的空格分隔是否每位置 1 token（§2.2）===")
    sp = tok(T.spaced(TARGET), add_special_tokens=False)["input_ids"]
    res["spaced_target_tokens"] = len(sp)
    res["spaced_one_per_char"] = len(sp) == len(TARGET)
    print(f"  {len(TARGET)} 个符号 → {len(sp)} token，每位置 1 token: {res['spaced_one_per_char']}")

    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"\n写了 {op}")

    bad = []
    if not res["prefix_tool"]["ok"]:
        bad.append("反馈走 role=\"tool\" 时前缀性质**不**成立 → 多轮 RL 的 token 轨迹"
                   "不能当一条线性序列用，必须退回「每轮一条独立样本」")
    if res["prefix_tool"]["link_ok"] and not res["prefix_tool"]["chain_ok"]:
        bad.append("单步前缀成立但链条被改写 —— 这正是只测单步会漏掉的那种失败")
    if res["tool_call_occurrences"]["content_plus_field"] > 1:
        bad.append("同时填 tool_calls 字段会把调用渲染两遍 → agent_loop 里只能写 content")
    if not res["thinking_off_by_default"]:
        bad.append("thinking 默认没关")
    if not res["spaced_one_per_char"]:
        bad.append("空格分隔不是每位置 1 token")
    print()
    for b in bad:
        print("⚠️", b)
    if not res["prefix_user"]["chain_ok"] and res["prefix_tool"]["chain_ok"]:
        print("✅ 关键结论：**把折叠反馈写成 role=\"tool\" 能救回前缀链**"
              "（同样的内容写成普通 user 轮，对话长出去之后历史会被改写）——"
              "这正是要求 ② 要的那套接法，顺带把 render_sft.py 记的那个多轮掩码坑绕开了。")
    elif res["prefix_user"]["chain_ok"] and res["prefix_tool"]["chain_ok"]:
        print("ℹ️ 两种写法的前缀链都成立 —— 那么选 role=\"tool\" 的理由只剩"
              "「要求 ② 指定的接法 + 模型 post-train 时见过这套格式」，"
              "不要把它说成是修了掩码坑。")
    return 3 if any("前缀性质**不**成立" in b or "链条被改写" in b for b in bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
