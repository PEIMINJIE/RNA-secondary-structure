#!/usr/bin/env python3
"""权重同步之后的引擎自检（RL 作业里每次 update_weights 之后调用）。只用标准库。

向正在跑的推理引擎发 3 条极短的贪心请求，判断它还是不是一个能正常说话的模型。
起因（2026-12-08，作业 54717798）：一次有问题的权重同步之后引擎输出变成乱码，每条轨迹写满
20000 token、一个可训练的组都凑不出来，而训练框架这一层没有任何报错 —— 进度行只是一直
`finished: 0`。所以同步路径每次改动之后都应该直接问引擎。

用法：python agentic_rl/tools/engine_probe.py <引擎进程 pid> [...]
      pid = `ray::vLLMHttpServer` 进程（pgrep -f vLLMHttpServer）；脚本自己用 ss 找它的 HTTP 端口。
      提示词按 ChatML 轮次标记写（3.5 / 4 系都是），换别的模板要改 CHAT。
退出码：0 正常；3 输出不正常（应立刻停作业）；4 没找到引擎端口 / 请求失败（不下结论）。
"""
import json
import subprocess
import sys
import time
import urllib.request

CHAT = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
TESTS = [
    # (名字, 提示, max_tokens, 输出里必须出现的子串)
    ("续写", "The capital of France is", 12, "Paris"),
    ("对话1", CHAT.format(q="What is 17+25? Reply with just the number."), 400, "42"),
    ("对话2", CHAT.format(q="Spell the word 'cat' backwards. Reply with just the word."), 400, "tac"),
]


def call(base, path, body=None, timeout=300):
    req = urllib.request.Request(base + path, data=(json.dumps(body).encode() if body is not None else None),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def find_base(pids):
    out = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True).stdout
    addrs = []
    for line in out.splitlines():
        if any(f"pid={p}," in line for p in pids):
            a = line.split()[3]
            if not a.startswith("*"):
                addrs.append(a)
    for a in sorted(set(addrs)):
        try:
            m = call(f"http://{a}", "/v1/models", timeout=10)
            return f"http://{a}", m["data"][0]["id"]
        except Exception:  # noqa: BLE001
            continue
    return None, None


def main():
    pids = [p for p in sys.argv[1:] if p.isdigit()]
    base, model = find_base(pids)
    if base is None:
        print(f"没找到引擎的 HTTP 端口（pid {pids}）")
        return 4
    bad = fail = 0
    for name, prompt, mt, must in TESTS:
        t = time.time()
        try:
            r = call(base, "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": mt, "temperature": 0,
                                               "skip_special_tokens": False})
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"{name}: 请求失败 {type(e).__name__} {str(e)[:120]}")
            continue
        c = r["choices"][0]
        ok = must.lower() in c["text"].lower()
        # 对话题还要求自己停下来（发出结束符），而不是写满上限
        if name.startswith("对话") and c.get("finish_reason") != "stop":
            ok = False
        bad += (not ok)
        print(f"{name}: {'正常' if ok else '不正常'}  finish={c.get('finish_reason')} "
              f"out_tokens={r.get('usage', {}).get('completion_tokens')} {time.time() - t:.1f}s  {c['text'][:100]!r}")
    if bad:
        print(f"结论：{bad}/{len(TESTS)} 条不正常 → 引擎里的权重有问题")
        return 3
    if fail:
        print("结论：有请求失败，不下结论")
        return 4
    print("结论：引擎输出正常")
    return 0


if __name__ == "__main__":
    sys.exit(main())
