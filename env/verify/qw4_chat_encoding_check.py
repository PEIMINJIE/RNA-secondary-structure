"""多轮工具对话的 token 一致性检查：训练实际用的拼接（tokenizer-compat + verl continuous token builder）
vs 模型自带的原生编码（encoding_qwen4.py，trust_remote_code）。

模拟 agent loop：初始 prompt → 助手生成（推理 + 一句话 + 工具调用）→ 工具返回 → 再生成 → ... → 最终答案。
「助手生成的 token」取原生编码渲染出的助手段（即模型在原生协议下应当生成的 token），
然后比较每一次送去生成时的 prompt token（runtime ids）是否与原生编码整段对话 + 生成提示逐 token 相同。

用法：python env/verify/qw4_chat_encoding_check.py
"""
import json
import sys

import pandas as pd
import yaml
from transformers import AutoTokenizer

MODEL = "/root/models/Qwen4-35B-A3B"
DATA = "/root/RNA-secondary-structure/agentic_rl/data/verl_rfam_rl/train.parquet"
TOOLS = "/root/RNA-secondary-structure/agentic_rl/verl_rna/tool_config.yaml"
CT_KW = {"reasoning_effort": "low"}

from verl.tools.schemas import OpenAIFunctionToolSchema  # noqa: E402
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder  # noqa: E402

compat = AutoTokenizer.from_pretrained(f"{MODEL}/tokenizer-compat")
native = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

cfg = yaml.safe_load(open(TOOLS))
tools = [OpenAIFunctionToolSchema.model_validate(t["tool_schema"]).model_dump(exclude_unset=True, exclude_none=True)
         for t in cfg["tools"]]

row = pd.read_parquet(DATA).iloc[0]
msgs0 = [dict(m) for m in row["prompt"]]

builder = create_continuous_token_builder(compat, hf_model_type="qwen4_moe", chat_template_kwargs=CT_KW, processor=None)
print("builder:", type(builder).__name__)


def nat(messages, gen, **kw):
    out = native.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, tokenize=True,
                                     return_dict=True, **CT_KW, **kw)
    ids = out["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def show_diff(a, b, label):
    if a == b:
        print(f"  [{label}] 一致（{len(a)} token）")
        return True
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    print(f"  [{label}] 不一致：长度 {len(a)} vs {len(b)}，第一个差异在 {i}")
    print("    训练实际:", repr(compat.decode(a[max(0, i - 15):i + 25])))
    print("    原生编码:", repr(native.decode(b[max(0, i - 15):i + 25])))
    return False


asst_turns = [
    {"role": "assistant", "reasoning_content": "Pairs must be complementary; fill loops with A.",
     "content": "Candidate first.",
     "tool_calls": [{"type": "function", "id": "call_0",
                     "function": {"name": "fold", "arguments": {"sequence": "GGGAAACCC"}}}]},
    {"role": "assistant", "reasoning_content": "The fold matches; measure p.",
     "content": "",
     "tool_calls": [{"type": "function", "id": "call_1",
                     "function": {"name": "ensemble", "arguments": {"sequence": "GGGAAACCC"}}}]},
    {"role": "assistant", "reasoning_content": "Good enough.", "content": "<seq> GGGAAACCC </seq>"},
]
tool_msgs = [
    {"role": "tool", "content": "mfe=(((...))) dG=-1.2 matches target", "tool_call_id": "call_0"},
    {"role": "tool", "content": "p=0.91", "tool_call_id": "call_1"},
]

ok_all = True
for preserve in (None, True):
    kw = {} if preserve is None else {"preserve_thinking": True}
    print(f"\n=== 原生编码参照：{'默认' if preserve is None else 'preserve_thinking=True'} ===")
    msgs = list(msgs0)
    runtime = builder.build_initial_tokens(msgs, tools=tools)
    ok_all &= show_diff(runtime, nat(msgs, True, **kw), "初始 prompt")
    for t, asst in enumerate(asst_turns):
        prefix_nat = nat(msgs, True, **kw)
        full_nat = nat(msgs + [asst], False, **kw)
        if full_nat[:len(prefix_nat)] != prefix_nat:
            print(f"  [第{t + 1}轮] 原生编码自身不满足前缀性质（加入助手消息后前面的 token 变了）")
            show_diff(full_nat[:len(prefix_nat)], prefix_nat, f"第{t + 1}轮 原生前缀")
        gen = full_nat[len(prefix_nat):]
        # 生成在 <|im_end|> 处停（不含其后的换行）
        im_end = native.convert_tokens_to_ids("<|im_end|>")
        if im_end in gen:
            gen = gen[:gen.index(im_end) + 1]
        print(f"  [第{t + 1}轮] 模拟生成: {native.decode(gen)!r}"[:220])
        runtime = builder.merge_assistant_tokens(runtime, gen).token_ids
        msgs = msgs + [asst]
        if t < len(tool_msgs):
            new = msgs + [tool_msgs[t]]
            runtime = builder.merge_context_tokens(msgs, new, runtime, tools=tools).token_ids
            msgs = new
            ok_all &= show_diff(runtime, nat(msgs, True, **kw), f"第{t + 2}次送去生成的 prompt")
print("\n结论:", "全部逐 token 一致" if ok_all else "存在不一致（见上）")


# ---- 第二部分：把系统提示里的示例差异单独拿掉，检查其余部分（多轮拼接本身）
print("\n=== 第二部分：系统提示里不含控制 token 文本时，多轮拼接是否逐 token 一致 ===")
msgs0 = [dict(m) for m in msgs0]
msgs0[0]["content"] = msgs0[0]["content"].replace("<tool_call>", "").replace("</tool_call>", "")
ok2 = True
for preserve in (None, True):
    kw = {} if preserve is None else {"preserve_thinking": True}
    msgs = list(msgs0)
    runtime = builder.build_initial_tokens(msgs, tools=tools)
    ok2 &= show_diff(runtime, nat(msgs, True, **kw), f"{preserve} 初始 prompt")
    for t, asst in enumerate(asst_turns):
        prefix_nat = nat(msgs, True, **kw)
        full_nat = nat(msgs + [asst], False, **kw)
        gen = full_nat[len(prefix_nat):]
        im_end = native.convert_tokens_to_ids("<|im_end|>")
        gen = gen[:gen.index(im_end) + 1]
        runtime = builder.merge_assistant_tokens(runtime, gen).token_ids
        msgs = msgs + [asst]
        if t < len(tool_msgs):
            new = msgs + [tool_msgs[t]]
            runtime = builder.merge_context_tokens(msgs, new, runtime, tools=tools).token_ids
            msgs = new
            ok2 &= show_diff(runtime, nat(msgs, True, **kw), f"{preserve} 第{t + 2}次送去生成的 prompt")
print("第二部分结论:", "多轮拼接逐 token 一致" if ok2 else "多轮拼接存在不一致")

# ---- 第三部分：系统提示原文里控制 token 文本的具体编码差异
s = [dict(m) for m in row["prompt"]][0]["content"]
i = s.find("<tool_call>")
seg = s[i - 30:i + 60]
print("\n=== 第三部分：系统提示里的这段文字 ===\n", repr(seg))
print("compat 编码:", [compat.decode([t]) for t in compat.encode(seg, add_special_tokens=False)][:20])
