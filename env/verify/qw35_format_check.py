"""Qwen3.5 的对话 / 工具 / 输出格式检查（训练实际走的路径 vs 模型官方 chat 模板）。

1. 初始 prompt 渲染成什么样（系统提示、工具声明、生成提示、思考模式）。
2. 多轮拼接：verl continuous token builder 每次送去生成的 token，与官方模板渲染整段对话逐 token 比较。
3. 工具调用解析：verl 的 qwen3_coder 解析器能否从 Qwen3.5 风格的输出里拿到正确的工具名和参数
   （带 <think>、一轮多个调用、无参数的 seed）。
4. 奖励取最终序列：reward.py 对 Qwen3.5 风格的轨迹文本能否取到正确的最终候选。

用法：python env/verify/qw35_format_check.py
"""
import asyncio
import sys

import pandas as pd
import yaml
from transformers import AutoTokenizer

MODEL = "/root/models/Qwen3.5-35B-A3B"
PKG = "/root/RNA-secondary-structure/agentic_rl"
DATA = f"{PKG}/data/verl_rfam_rl/train.parquet"
TOOLS = f"{PKG}/verl_rna/tool_config.yaml"
CT_KW = {"enable_thinking": True}

from verl.experimental.agent_loop.tool_parser import ToolParser  # noqa: E402
from verl.tools.schemas import OpenAIFunctionToolSchema  # noqa: E402
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
cfg = yaml.safe_load(open(TOOLS))
schemas = [OpenAIFunctionToolSchema.model_validate(t["tool_schema"]) for t in cfg["tools"]]
tools = [s.model_dump(exclude_unset=True, exclude_none=True) for s in schemas]
row = pd.read_parquet(DATA).iloc[0]
target = row["reward_model"]["ground_truth"]
msgs0 = [dict(m) for m in row["prompt"]]

builder = create_continuous_token_builder(tok, hf_model_type="qwen3_5_moe", chat_template_kwargs=CT_KW, processor=None)
ok_all = True


def ref(messages, gen):
    out = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, tokenize=True,
                                  return_dict=True, **CT_KW)["input_ids"]
    out = out.tolist() if hasattr(out, "tolist") else out
    return list(out[0] if out and isinstance(out[0], list) else out)


def same(a, b, label):
    global ok_all
    if a == b:
        print(f"  [{label}] 逐 token 一致（{len(a)} token）")
        return True
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    print(f"  [{label}] ❌ 不一致：长度 {len(a)} vs {len(b)}，第一个差异在 {i}")
    print("    训练实际:", repr(tok.decode(a[max(0, i - 15):i + 25])))
    print("    官方模板:", repr(tok.decode(b[max(0, i - 15):i + 25])))
    ok_all = False
    return False


# ---------------------------------------------------------------- 1. 初始 prompt
print("=== 1. 初始 prompt（builder:", type(builder).__name__, "）===")
init = builder.build_initial_tokens(msgs0, tools=tools)
same(init, ref(msgs0, True), "初始 prompt")
text = tok.decode(init)
i_tools, i_user = text.find("<tools>"), text.find("<|im_start|>user")
print("  --- 开头 ---\n" + text[:260])
print("  --- 工具声明（节选）---\n" + text[i_tools:i_tools + 420])
print("  --- 结尾（用户消息 + 生成提示）---\n" + text[i_user:][:120] + " … " + repr(text[-60:]))

# ---------------------------------------------------------------- 2. 多轮拼接
print("\n=== 2. 多轮拼接（3 轮：seed → mutate + fold 并行 → 交答案）===")
seq = "GGGAAACCC"
asst_turns = [
    {"role": "assistant", "reasoning_content": "Start from the seed.", "content": "",
     "tool_calls": [{"type": "function", "id": "c0", "function": {"name": "seed", "arguments": {}}}]},
    {"role": "assistant", "reasoning_content": "Mutate one base, then fold.", "content": "Trying a variant.",
     "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "mutate",
                                                                  "arguments": {"sequence": seq, "changes": "4:G"}}},
                    {"type": "function", "id": "c2", "function": {"name": "fold", "arguments": {"sequence": seq}}}]},
    {"role": "assistant", "reasoning_content": "Done.", "content": f"<seq> {seq} </seq>"},
]
tool_msgs = [
    [{"role": "tool", "content": f"seed sequence (9 nt, all target pairs complementary):\n{seq}", "tool_call_id": "c0"}],
    [{"role": "tool", "content": "changed: 4 A->G\nnew sequence (9 nt):\nGGGGAACCC", "tool_call_id": "c1"},
     {"role": "tool", "content": "<fold> bpd=0 MFE_HIT </fold>", "tool_call_id": "c2"}],
]
im_end = tok.convert_tokens_to_ids("<|im_end|>")
msgs, runtime, gens = list(msgs0), list(init), []
for t, asst in enumerate(asst_turns):
    prefix = ref(msgs, True)
    full = ref(msgs + [asst], False)
    if full[:len(prefix)] != prefix:
        print(f"  [第{t + 1}轮] 注意：官方模板加入助手消息后，前面的 token 变了（模板本身不满足前缀性质）")
        same(full[:len(prefix)], prefix, f"第{t + 1}轮 前缀")
    gen = full[len(prefix):]
    gen = gen[:gen.index(im_end) + 1]
    gens.append(gen)
    print(f"  [第{t + 1}轮] 模型应生成: {tok.decode(gen)!r}"[:300])
    runtime = builder.merge_assistant_tokens(runtime, gen).token_ids
    msgs = msgs + [asst]
    if t < len(tool_msgs):
        new = msgs + tool_msgs[t]
        runtime = builder.merge_context_tokens(msgs, new, runtime, tools=tools).token_ids
        msgs = new
        same(runtime, ref(msgs, True), f"第{t + 2}次送去生成的 prompt")

# ---------------------------------------------------------------- 3. 工具调用解析
print("\n=== 3. verl qwen3_coder 解析器 ===")
parser = ToolParser.get_tool_parser("qwen3_coder", tok)
for t, gen in enumerate(gens[:2]):
    content, calls = asyncio.run(parser.extract_tool_calls(gen, schemas))
    got = [(c.name, c.arguments) for c in calls]
    want = [(tc["function"]["name"], tc["function"]["arguments"]) for tc in asst_turns[t]["tool_calls"]]
    import json
    got_n = [(n, json.loads(a) if isinstance(a, str) else a) for n, a in got]
    ok = got_n == want
    ok_all &= ok
    print(f"  [第{t + 1}轮] {'✓' if ok else '❌'} 解析出 {got_n}；应为 {want}")

# ---------------------------------------------------------------- 4. 奖励取最终序列
print("\n=== 4. reward.py 取最终候选 ===")
sys.path[:0] = [f"{PKG}/harness", f"{PKG}/verl_rna", PKG]
import reward as R  # noqa: E402
import rna_tools as T  # noqa: E402

resp = runtime[len(init):]          # 最后一轮已在上面 merge 进 runtime；verl 的 solution_str = decode(response_ids)，保留轮次标记
sol = tok.decode(resp, skip_special_tokens=False)
turns = R._assistant_turns(sol)
print(f"  切出 {len(turns)} 个 assistant 轮；最后一轮: {turns[-1][:80]!r}")
final = None
for tx in turns:
    c = R._candidate(tx, len(seq))
    final = c or final
print(f"  {'✓' if final == seq else '❌'} 取到的最终候选 {final!r}（应为 {seq!r}）")
ok_all &= final == seq
# 思考内容里出现像序列的串不应被当成候选
fake = "<think>\nmaybe AAAAAAAAA?\n</think>\n\n" + f"<seq> {seq} </seq>"
c = R._candidate(fake, len(seq))
print(f"  {'✓' if c == seq else '❌'} 思考里写了 AAAAAAAAA、答案是 {seq} 时取到 {c!r}")
ok_all &= c == seq

print("\n结论:", "全部通过" if ok_all else "存在问题（见上）")
