#!/usr/bin/env python3
"""用教师模型（Qwen4-35B-A3B，vLLM OpenAI 接口，thinking 开）按 RL 同一套工具/限制跑多轮轨迹。

目的有两个：
  1. 收集多轮 agentic 对话做 SFT（messages 带 reasoning_content + tool_calls，可直接喂 SFT）；
  2. 回答「在当前 RL 的 response length 下，这个模型能不能让 DAPO 动态采样少丢组」——
     每个 prompt 采 n 条（= RL 的 rollout.n），统计组内 reward 是否全相同（std==0 → 被丢）。

## 与 verl ToolAgentLoop（train_rfam_2b.sh）逐条对齐的地方

| verl 设置 | 这里 |
|---|---|
| prompt = parquet 的 [system, user]，工具走模板 `tools=` | 同一份 parquet、同一个 tool_schemas() |
| 工具实现 verl_rna/tools.py → rna_tools.ToolSession | 同一个 ToolSession（在进程池里执行，ViennaRNA 不放 GIL） |
| max_assistant_turns=4 | --max-turns 4：第 4 个 assistant 轮之后不再执行工具，直接结束 |
| max_parallel_calls=4 | 只执行前 4 个调用（多出来的从消息里删掉，并计数） |
| max_tool_response_length=1152，truncate_side=middle | 同样按字符数从中间截 |
| 每轮 max_tokens = min(R, P+R-当前总长)，总 response ≥ R 就终止 | 同公式（用教师 tokenizer 的 token 数） |
| reward = verl_rna/reward.py:compute_score(solution_str) | **同一个函数**；solution_str 是把轨迹用 **Qwen3.5-2B 的模板**
|                                                         | 重新渲染、截到 R 个 2B token 后的文本 —— 这正是 RL 里 2B 看到的长度口径 |

所以每条记录同时给两个 reward：
  - `reward_full`：不截断（教师生成的完整轨迹）；
  - `reward_rl`  ：按 2B tokenizer 截到 response_length 后（**判断能否避免被动态采样丢掉要看这个**）。

## 用法
  # 先起 vLLM（见 serve_vllm.sh），然后：
  python -I agentic_rl/sft_gen/gen_agentic.py \
      --data agentic_rl/data/verl_rfam_sft/train.parquet --limit 256 --n 8 \
      --out agentic_rl/sft_gen/runs/pilot.jsonl
  可断点续跑：已经写过的 (index, sample) 会跳过。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
HARNESS = os.path.join(PKG, "harness")
sys.path.insert(0, HARNESS)
sys.path.insert(0, os.path.join(PKG, "verl_rna"))

import pandas as pd                       # noqa: E402

TOOL_NAMES = ("pair_table", "energy_of", "energy_breakdown", "fold", "ensemble")


# ------------------------------------------------------------ 工具：进程池里执行
def _worker_init():
    import rnaenv
    rnaenv.pin_env()          # ViennaRNA 2.8.0 + Turner2004 + 37°C —— 与 reward/评测同口径


def _run_tool(target: str, name: str, args: dict) -> str:
    """与 verl_rna/tools.py 的 _RNATool.execute 同语义：每次一个 ToolSession(budget=None)。"""
    import rna_tools as T
    sess = T.ToolSession(target=target, budget=None, cache=True)
    try:
        return str(sess.call(name, dict(args or {})))
    except Exception as e:                     # 与 tools.py 一致：回错误文本，不中断
        return f"error: {type(e).__name__}: {e}"


def _score(solution_str: str, target: str) -> dict:
    import reward as R
    return R.compute_score(data_source="rna_design/rfam", solution_str=solution_str,
                           ground_truth=target)


def truncate_middle(text: str, n: int) -> str:
    """verl tool_agent_loop.py:499-506 的 middle 截断，逐字照抄。"""
    if text and len(text) > n:
        k = n // 2
        return text[:k] + "...(truncated)..." + text[-k:]
    return text


# ------------------------------------------------------------ 2B 侧渲染与截断
class StudentView:
    """用 Qwen3.5-2B 的 chat 模板重渲染轨迹 —— 即 RL 里 verl 实际拼出来的 token 序列。"""

    def __init__(self, tok_dir: str, tools: list[dict]):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tok_dir)
        self.tools = tools

    @staticmethod
    def _to_student_msgs(msgs: list[dict]) -> list[dict]:
        out = []
        for m in msgs:
            m2 = {"role": m["role"], "content": m.get("content") or ""}
            if m["role"] == "assistant":
                if m.get("reasoning_content"):
                    m2["reasoning_content"] = m["reasoning_content"]
                if m.get("tool_calls"):
                    m2["tool_calls"] = [{"type": "function", "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.loads(tc["function"]["arguments"])
                        if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}}
                        for tc in m["tool_calls"]]
            out.append(m2)
        return out

    def render(self, msgs: list[dict], n_prompt_msgs: int, response_length: int) -> dict:
        sm = self._to_student_msgs(msgs)
        prompt = self.tok.apply_chat_template(sm[:n_prompt_msgs], tools=self.tools, tokenize=False,
                                              add_generation_prompt=True)
        full = self.tok.apply_chat_template(sm, tools=self.tools, tokenize=False)
        if not full.startswith(prompt):
            # 模板对 generation prompt 的处理与完整渲染不是严格前缀时，退回到按最长公共前缀切
            k = 0
            while k < min(len(full), len(prompt)) and full[k] == prompt[k]:
                k += 1
            prompt_cut = k
        else:
            prompt_cut = len(prompt)
        resp = full[prompt_cut:]
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = self.tok(resp, add_special_tokens=False)["input_ids"]
        resp_trunc = resp if len(r_ids) <= response_length else \
            self.tok.decode(r_ids[:response_length], skip_special_tokens=False)
        return {"prompt_tokens": len(p_ids), "response_tokens": len(r_ids),
                "solution_full": resp, "solution_rl": resp_trunc,
                "truncated": len(r_ids) > response_length}


# ------------------------------------------------------------ 一条轨迹
async def count_tokens(http, base_url: str, model: str, msgs, tools, ctk) -> int:
    """vLLM /tokenize（chat 形式）计数，含 generation prompt。

    🚨 实测（vLLM 0.35.0rc1.dev483 + Qwen4 原生 encoder）/tokenize **会丢掉 assistant 的
       reasoning_content**：同一段上下文它数出 1703，chat 请求的 usage.prompt_tokens 是 5445。
       所以**只用它算差值**（新追加的工具消息没有 reasoning，差值是准的），
       绝对长度以 chat 请求返回的 usage 为准。
    """
    r = await http.post(base_url.rsplit("/v1", 1)[0] + "/tokenize",
                        json={"model": model, "messages": msgs, "tools": tools,
                              "add_generation_prompt": True, "chat_template_kwargs": ctk})
    r.raise_for_status()
    return int(r.json()["count"])


async def run_episode(client, http, base_url: str, model: str, row: dict, sample_id: int,
                      a, pool, loop) -> dict:
    target = row["reward_model"]["ground_truth"]
    msgs = [dict(m) for m in row["prompt"]]
    n_prompt_msgs = len(msgs)
    turns_meta = []
    p0 = None
    term = None
    n_dropped_calls = 0
    t0 = time.time()
    ctk = {"reasoning_effort": a.reasoning_effort, "preserve_thinking": True}
    tool_delta = 0            # 上一轮追加的工具消息的 token 数（差值法，见 count_tokens）
    for turn in range(a.max_turns):
        # 当前上下文总长（教师 token，含刚追加的工具返回）—— verl 在追加工具返回后就判一次长度
        if p0 is None:
            cur_total = await count_tokens(http, base_url, model, msgs, a.tools, ctk)  # 无 reasoning，准
        else:
            cur_total = turns_meta[-1]["prompt_tokens_after"] + tool_delta
            if cur_total - p0 >= a.response_length:
                term = "response_length"
                break
        # verl vllm_async_server.py:607 的公式
        max_tokens = max(1, min(a.response_length, a.prompt_length + a.response_length - cur_total))
        extra = {"top_k": a.top_k, "min_p": 0.0, "chat_template_kwargs": ctk}
        resp = await client.chat.completions.create(
            model=model, messages=msgs, tools=a.tools, tool_choice="auto",
            temperature=a.temperature, top_p=a.top_p, max_tokens=max_tokens,
            seed=zlib.crc32(f"{a.seed}|{row['extra_info']['index']}|{sample_id}|{turn}".encode()),
            extra_body=extra)
        if p0 is None:
            p0 = resp.usage.prompt_tokens                       # 以 chat 请求的 usage 为准
        elif resp.usage.prompt_tokens - p0 >= a.response_length:
            # 差值估计偏小、实际上下文已超：verl 不会发这次生成 → 丢掉这轮、按长度终止
            term = "response_length"
            break
        ch = resp.choices[0]
        msg = ch.message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        content = msg.content or ""
        calls = list(msg.tool_calls or [])
        a_msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
        if len(calls) > a.max_parallel:
            n_dropped_calls += len(calls) - a.max_parallel
            calls = calls[:a.max_parallel]
        if calls:
            a_msg["tool_calls"] = [{"id": c.id, "type": "function",
                                    "function": {"name": c.function.name,
                                                 "arguments": c.function.arguments}} for c in calls]
        msgs.append(a_msg)
        tm = {"turn": turn, "finish_reason": ch.finish_reason, "max_tokens": max_tokens,
              "prompt_tokens": resp.usage.prompt_tokens,
              "completion_tokens": resp.usage.completion_tokens,
              "prompt_tokens_after": resp.usage.prompt_tokens + resp.usage.completion_tokens,
              "n_calls": len(calls), "reasoning_chars": len(reasoning)}
        turns_meta.append(tm)
        # verl 终止判据顺序：长度 → 轮数 → 无工具调用
        if tm["prompt_tokens_after"] - p0 >= a.response_length:
            term = "response_length"
            break
        if turn + 1 >= a.max_turns:
            term = "max_turns"
            break
        if not calls:
            term = "length_cut" if ch.finish_reason == "length" else "answered"
            break
        # 执行工具（进程池，并发）
        futs = []
        for c in calls:
            try:
                args = json.loads(c.function.arguments) if c.function.arguments else {}
                if not isinstance(args, dict):
                    raise ValueError("arguments is not an object")
            except Exception as e:
                futs.append(asyncio.sleep(0, result=f"Invalid JSON in arguments for "
                                                    f"'{c.function.name}': {e}"))
                continue
            if c.function.name not in TOOL_NAMES:
                futs.append(asyncio.sleep(0, result=f"Unknown function '{c.function.name}'. "
                                                    f"Available tools: {list(TOOL_NAMES)}"))
                continue
            futs.append(loop.run_in_executor(pool, _run_tool, target, c.function.name, args))
        outs = await asyncio.gather(*futs)
        n_before = await count_tokens(http, base_url, model, msgs, a.tools, ctk)
        for c, text in zip(calls, outs):
            msgs.append({"role": "tool", "tool_call_id": c.id,
                         "content": truncate_middle(text, a.max_tool_resp_chars)})
        tool_delta = await count_tokens(http, base_url, model, msgs, a.tools, ctk) - n_before
        tm["tool_resp_chars"] = sum(len(m["content"]) for m in msgs[-len(calls):])
        tm["tool_resp_tokens"] = tool_delta
    else:
        term = term or "max_turns"

    # ---- 用 2B 模板重渲染 → 与 RL 同口径的 reward
    sv = a.student.render(msgs, n_prompt_msgs, a.response_length)
    r_full, r_rl = await asyncio.gather(
        loop.run_in_executor(pool, _score, sv["solution_full"], target),
        loop.run_in_executor(pool, _score, sv["solution_rl"], target))
    return {
        "index": row["extra_info"]["index"], "sample": sample_id,
        "target": target, "length": len(target),
        "rfam_acc": row["extra_info"].get("rfam_acc"),
        "messages": msgs, "tools": a.tools,
        "termination": term, "n_assistant_turns": sum(m["role"] == "assistant" for m in msgs),
        "n_dropped_calls": n_dropped_calls,
        "teacher_prompt_tokens": p0,
        "teacher_response_tokens": (turns_meta[-1]["prompt_tokens_after"] - p0) if turns_meta else 0,
        "student_prompt_tokens": sv["prompt_tokens"],
        "student_response_tokens": sv["response_tokens"],
        "student_truncated": sv["truncated"],
        "reward_full": r_full, "reward_rl": r_rl,
        "turns": turns_meta, "wall_s": round(time.time() - t0, 2),
        "gen_cfg": {"model": model, "reasoning_effort": a.reasoning_effort,
                    "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                    "response_length": a.response_length, "max_turns": a.max_turns,
                    "max_parallel": a.max_parallel, "max_tool_resp_chars": a.max_tool_resp_chars},
    }


async def amain(a) -> int:
    from openai import AsyncOpenAI
    import rna_tools as T

    a.tools = T.tool_schemas()
    a.student = StudentView(a.student_tokenizer, a.tools)

    df = pd.read_parquet(a.data)
    if a.shuffle:
        df = df.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    if a.max_struct_len:
        df = df[df["reward_model"].map(lambda r: len(r["ground_truth"])) <= a.max_struct_len]
    if a.limit:
        df = df.head(a.limit)
    rows = df.to_dict("records")

    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line)
                done.add((r["index"], r["sample"]))
            except Exception:
                pass
    jobs = [(r, s) for r in rows for s in range(a.n) if (r["extra_info"]["index"], s) not in done]
    print(f"[gen] {len(rows)} prompts × n{a.n} = {len(rows)*a.n} 条，已完成 {len(done)}，待跑 {len(jobs)}",
          flush=True)
    if not jobs:
        return 0

    import httpx
    urls = a.servers.split(",")
    clients = [AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=3600, max_retries=3) for u in urls]
    http = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=a.concurrency * 2))
    models = []
    for c in clients:
        ms = await c.models.list()
        models.append(ms.data[0].id)
    loop = asyncio.get_running_loop()
    pool = ProcessPoolExecutor(max_workers=a.tool_workers, initializer=_worker_init,
                               mp_context=__import__("multiprocessing").get_context("spawn"))
    sem = asyncio.Semaphore(a.concurrency)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fh = open(a.out, "a")
    stats = {"done": 0, "err": 0, "solved": 0, "t0": time.time()}

    async def one(k, row, s):
        ci = k % len(clients)
        async with sem:
            for attempt in range(3):
                try:
                    rec = await run_episode(clients[ci], http, urls[ci], models[ci], row, s,
                                            a, pool, loop)
                    break
                except Exception as e:
                    if attempt == 2:
                        stats["err"] += 1
                        print(f"[err] idx={row['extra_info']['index']} s={s}: {e!r}\n"
                              + traceback.format_exc()[-800:], flush=True)
                        return
                    await asyncio.sleep(5 * (attempt + 1))
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        stats["done"] += 1
        stats["solved"] += int(rec["reward_rl"]["solved"] > 0)
        if stats["done"] % a.log_every == 0:
            el = time.time() - stats["t0"]
            print(f"[gen] {stats['done']}/{len(jobs)} | {el/60:.1f} min | "
                  f"{stats['done']/el*60:.1f} 条/min | solved(rl) {stats['solved']/stats['done']:.1%} "
                  f"| err {stats['err']}", flush=True)

    # jobs 按 prompt 排好，同一 prompt 的 n 条相邻发出，利于 prefix cache
    await asyncio.gather(*(one(k, r, s) for k, (r, s) in enumerate(jobs)))
    fh.close()
    pool.shutdown()
    print(f"[gen] 完成 {stats['done']} 条，失败 {stats['err']}，用时 {(time.time()-stats['t0'])/60:.1f} min",
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(PKG, "data/verl_rfam_sft/train.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--servers", default="http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1")
    ap.add_argument("--student-tokenizer", default="/root/models/Qwen3.5-2B-tok")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个 prompt（shuffle 之后），0=全部")
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--max-struct-len", type=int, default=400)
    ap.add_argument("--n", type=int, default=8, help="每个 prompt 采几条（= RL 的 rollout.n）")
    # ---- 与 train_rfam_2b.sh 同名同值
    ap.add_argument("--response-length", type=int, default=8192)
    ap.add_argument("--prompt-length", type=int, default=2048)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-parallel", type=int, default=4)
    ap.add_argument("--max-tool-resp-chars", type=int, default=1152)
    # ---- 教师采样（Qwen4 官方 thinking 模式推荐值）
    ap.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    # ---- 并发
    ap.add_argument("--concurrency", type=int, default=512)
    ap.add_argument("--tool-workers", type=int, default=48)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args()
    return asyncio.run(amain(a))


if __name__ == "__main__":
    sys.exit(main())
