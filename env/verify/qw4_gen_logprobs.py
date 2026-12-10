"""推理侧：用 vLLM 引擎按训练时的配置采样，并记下每个采样 token 的 log-prob（推理侧口径）。

和 qw4_train_infer_gap.py 配套：那边用训练侧（HF + verl 补丁）对同一批 token 重算 log-prob，
比较「推理侧 vs 训练侧」以及「训练侧不同打包方式之间」的偏差。

用法（单卡）:
  CUDA_VISIBLE_DEVICES=1 python -I env/verify/qw4_gen_logprobs.py --model <模型目录> --out <out.jsonl> [--n 32]

引擎参数照训练时 verl 起引擎的那一套（vllm_async_server.py 的 args + train_rfam_qw4_2card_lora.sh 的覆盖项）：
bf16、logprobs_mode=processed_logprobs（T=1 时就是原始 log-prob）、查表放显存、cuda graph 开。
prompt 取训练数据 val.parquet，按训练时的模板（带工具定义、reasoning effort low）渲染。
单轮采样：没有工具返回，但 token 分布（思考 + 工具调用 + 序列）与多轮轨迹的 assistant 段同类。
"""
import argparse
import json
import os
import random

import pandas as pd
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--max-tokens", type=int, default=12000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu-mem", type=float, default=0.85)
args = ap.parse_args()

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, "agentic_rl")
TOK = os.path.join(args.model, "tokenizer-compat")

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

tok = AutoTokenizer.from_pretrained(TOK)
tools = [t["tool_schema"] for t in yaml.safe_load(open(os.path.join(PKG, "verl_rna/tool_config.yaml")))["tools"]]
df = pd.read_parquet(os.path.join(PKG, "data/verl_rfam_rl/val.parquet"))
rows = random.Random(args.seed).sample(range(len(df)), args.n)

prompts, meta = [], []
for i in rows:
    msgs = [dict(m) for m in df.iloc[i]["prompt"]]
    ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True,
                                  return_dict=True, reasoning_effort="low")["input_ids"]
    assert ids and all(isinstance(t, int) for t in ids)
    prompts.append({"prompt_token_ids": list(ids)})
    meta.append({"row": int(i), "target_len": len(df.iloc[i]["reward_model"]["ground_truth"])})

llm = LLM(model=args.model, tokenizer=TOK, dtype="bfloat16", trust_remote_code=True,
          max_model_len=2048 + 20000 + 1024, gpu_memory_utilization=args.gpu_mem,
          logprobs_mode="processed_logprobs", enable_prefix_caching=True, seed=args.seed,
          engram_config={"cpu_offload": False})
sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, logprobs=0, seed=args.seed)
outs = llm.generate(prompts, sp)

with open(args.out, "w") as f:
    for p, m, o in zip(prompts, meta, outs):
        c = o.outputs[0]
        lps = [d[t].logprob for t, d in zip(c.token_ids, c.logprobs)]
        f.write(json.dumps({**m, "prompt_ids": p["prompt_token_ids"], "response_ids": list(c.token_ids),
                            "vllm_logprobs": lps, "finish_reason": c.finish_reason}) + "\n")
lens = sorted(len(o.outputs[0].token_ids) for o in outs)
print(f"wrote {len(outs)} samples -> {args.out}; response len min/med/max = {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}")
