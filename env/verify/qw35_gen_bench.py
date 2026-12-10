"""生成阶段测速：用 128/32 那一步的真实多轮轨迹，在单卡 vLLM 上重放 agent loop 的负载。

每条轨迹按原样逐轮发请求：上下文 = prompt + 之前所有轮（助手生成 + 工具返回），
本轮生成的 token 数 = 原轨迹这一轮的长度（ignore_eos + min_tokens 强制生成同样多），
不调用工具（工具耗时在原日志里只占 ~1%）。所以每个配置的负载完全相同，只比引擎本身。

跑固定时长（--seconds），从 /metrics 读：生成 token/s、prompt token（实际 prefill）、
前缀缓存命中率、MTP 接受率、运行中 / 排队请求数。

用法（先起 server，见 env/verify/qw35_gen_bench.sh）：
  python env/verify/qw35_gen_bench.py --port 8100 --n 768 --seconds 360
"""
import argparse
import asyncio
import json
import random
import re
import time

import aiohttp
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--n", type=int, default=768, help="并发轨迹数（训练时每卡约 1536/2=768）")
ap.add_argument("--seconds", type=int, default=360)
ap.add_argument("--priority", action="store_true", help="按轨迹编号给优先级（server 需 --scheduling-policy priority）：先开始的轨迹的后续轮优先调度")
ap.add_argument("--rollouts", default="/root/RNA-secondary-structure/agentic_rl/runs/qw35_bs128_mini32_1step_1210/rollouts/1.jsonl")
ap.add_argument("--model", default="/root/models/Qwen3.5-35B-A3B")
args = ap.parse_args()
URL = f"http://127.0.0.1:{args.port}"

tok = AutoTokenizer.from_pretrained(args.model)
rows = [json.loads(l) for l in open(args.rollouts)]
random.seed(0)
random.shuffle(rows)
rows = (rows * 2)[:args.n]
IM_S, IM_E = "<|im_start|>", "<|im_end|>"


def build(r):
    """返回 (初始 prompt ids, [(kind, ids)])；kind = gen（助手轮，要生成的长度）或 ctx（工具返回，拼进上下文）。"""
    p = r["input"]
    p = re.sub(r"\nuser\n", f"{IM_E}\n{IM_S}user\n", p)          # dump 去掉了特殊 token，补回来（近似即可）
    p = re.sub(r"\nassistant\n<think>\n?$", f"{IM_E}\n{IM_S}assistant\n<think>\n", p)
    steps = []
    segs = re.split(r"\n(?=(?:assistant|user)\n)", r["output"])
    for k, s in enumerate(segs):
        if s.startswith("user\n"):
            steps.append(("ctx", tok(f"{IM_E}\n{IM_S}" + s + f"{IM_E}\n{IM_S}assistant\n", add_special_tokens=False)["input_ids"]))
        else:
            body = s[len("assistant\n"):] if s.startswith("assistant\n") else s
            steps.append(("gen", tok(body, add_special_tokens=False)["input_ids"]))
    return tok(p, add_special_tokens=False)["input_ids"], steps


work = [build(r) for r in rows]
print(f"{len(work)} 条轨迹；生成 token 合计 {sum(len(i) for _, st in work for k, i in st if k == 'gen') / 1e6:.2f}M")


async def metrics(s):
    async with s.get(f"{URL}/metrics") as r:
        txt = await r.text()
    m = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        mm = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if mm:
            m[mm.group(1)] = m.get(mm.group(1), 0.0) + float(mm.group(3))
    return m


done_turns = 0


async def run_traj(s, prompt, steps, deadline, idx):
    global done_turns
    ctx = list(prompt)
    for kind, ids in steps:
        if time.time() > deadline:
            return
        if kind == "ctx":
            ctx += ids
            continue
        n = max(1, len(ids))
        body = {"model": "m", "prompt": ctx, "max_tokens": n, "min_tokens": n, "ignore_eos": True,
                "temperature": 1.0, "top_p": 1.0, "skip_special_tokens": False, "return_token_ids": True}
        if args.priority:
            body["priority"] = idx
        async with s.post(f"{URL}/v1/completions", json=body) as r:
            out = await r.json()
            if "choices" not in out:
                print("error:", str(out)[:300])
                return
        gen_ids = out["choices"][0].get("token_ids") or ids
        ctx += gen_ids                  # 和真实 agent loop 一样：下一轮的上下文 = 本轮实际生成的 token（前缀缓存才能命中）
        done_turns += 1


async def main():
    to = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=to, connector=aiohttp.TCPConnector(limit=0)) as s:
        m0 = await metrics(s)
        t0 = time.time()
        deadline = t0 + args.seconds
        tasks = [asyncio.create_task(run_traj(s, p, st, deadline, i)) for i, (p, st) in enumerate(work)]
        samples = []
        while time.time() < deadline:
            await asyncio.sleep(30)
            m = await metrics(s)
            samples.append((time.time() - t0, m))
            g = m.get("vllm:generation_tokens_total", 0) - m0.get("vllm:generation_tokens_total", 0)
            print(f"  t={time.time() - t0:5.0f}s 生成 {g / (time.time() - t0):7.0f} tok/s  运行中 {m.get('vllm:num_requests_running', 0):4.0f} "
                  f"排队 {m.get('vllm:num_requests_waiting', 0):4.0f}  KV 占用 {m.get('vllm:kv_cache_usage_perc', 0) * 100:4.1f}%", flush=True)
        m1 = await metrics(s)
        dt = time.time() - t0
        for t in tasks:
            t.cancel()
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    gen, pr = d.get("vllm:generation_tokens_total", 0), d.get("vllm:prompt_tokens_total", 0)
    q, h = d.get("vllm:prefix_cache_queries_total", 0), d.get("vllm:prefix_cache_hits_total", 0)
    acc, draft = d.get("vllm:spec_decode_num_accepted_tokens_total", 0), d.get("vllm:spec_decode_num_draft_tokens_total", 0)
    ndraft = d.get("vllm:spec_decode_num_drafts_total", 0)
    res = {"seconds": round(dt), "gen_tok_s": round(gen / dt), "prompt_tok_s": round(pr / dt),
           "prefix_hit": round(h / q, 4) if q else None, "prefill_tok_after_cache_s": round((q - h) / dt) if q else None,
           "mtp_accept_rate": round(acc / draft, 3) if draft else None,
           "mtp_mean_accepted_per_step": round(acc / ndraft, 2) if ndraft else None, "turns_done": done_turns,
           "preemptions": d.get("vllm:num_preemptions_total", 0),
           "running_mean": round(sum(m.get("vllm:num_requests_running", 0) for _, m in samples) / max(1, len(samples))),
           "kv_usage_mean": round(sum(m.get("vllm:kv_cache_usage_perc", 0) for _, m in samples) / max(1, len(samples)), 3)}
    print("RESULT", json.dumps(res, ensure_ascii=False))


asyncio.run(main())
