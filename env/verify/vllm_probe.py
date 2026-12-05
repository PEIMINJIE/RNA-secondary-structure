"""vLLM 推理探针（verl 的 rollout 引擎）：普通对话 + 带工具声明的对话。

用法（必须先 source verl 环境的 activate）: python vllm_probe.py <模型目录>
通过条件：4 道两位数加法至少答对 3 道，且带工具时能产出 <tool_call>。
首次启动约 6 分钟（flashinfer / GDN 内核即时编译），之后有缓存。
"""
import sys
import time

TOOLS = [{
    "type": "function",
    "function": {
        "name": "fold",
        "description": "Fold an RNA sequence with ViennaRNA and return its MFE structure and energy.",
        "parameters": {
            "type": "object",
            "properties": {"sequence": {"type": "string", "description": "RNA sequence over ACGU"}},
            "required": ["sequence"],
        },
    },
}]


def main():
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vllm {vllm.__version__} | torch {torch.__version__}")
    t0 = time.time()
    llm = LLM(model=sys.argv[1], dtype="bfloat16", gpu_memory_utilization=0.30, max_model_len=8192,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    print(f"引擎初始化 {time.time() - t0:.1f}s")

    pairs = [(23, 58), (47, 36), (81, 19), (65, 27)]
    outs = llm.chat([[{"role": "user", "content": f"What is {x} + {y}? Answer with the number only."}]
                     for x, y in pairs], SamplingParams(max_tokens=48, temperature=0))
    got = [o.outputs[0].text.strip() for o in outs]
    right = sum(g.startswith(str(x + y)) for g, (x, y) in zip(got, pairs))
    print(f"加法 {right}/4：{got}")

    msgs = [{"role": "user", "content": "Fold the RNA sequence GGGGAAAACCCC and tell me its structure."}]
    txt = llm.chat([msgs], SamplingParams(max_tokens=200, temperature=0), tools=TOOLS)[0].outputs[0].text
    has_call = "<tool_call>" in txt
    print(f"带工具的回复：{txt[:160]!r}")
    ok = right >= 3 and has_call
    print("✅ 通过" if ok else "❌ 不通过")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
