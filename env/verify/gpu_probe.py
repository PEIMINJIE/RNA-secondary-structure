"""GPU 探针：加载模型 → 检查 DeltaNet 快路径 → 训练前向+反向 → 生成。

用法: python -I gpu_probe.py <模型目录> [--attn sdpa|flash_attention_2]
通过条件：快路径没有退化警告，loss 有限，梯度非零，生成出 token。
"""
import argparse
import importlib
import io
import logging
import math
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--attn", default=None)
a = ap.parse_args()

import torch
import transformers

buf = io.StringIO()
h = logging.StreamHandler(buf)
h.setLevel(logging.WARNING)
transformers.logging.get_logger("transformers").addHandler(h)

print(f"torch {torch.__version__} | transformers {transformers.__version__} | GPU {torch.cuda.get_device_name(0)}")
for mod in ("fla", "causal_conv1d", "tilelang", "flash_attn"):
    try:
        m = importlib.import_module(mod)
        print(f"  {mod:14s} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"  {mod:14s} 未安装（{type(e).__name__}）")

t0 = time.time()
conf = transformers.AutoConfig.from_pretrained(a.model)
cls = getattr(transformers, conf.architectures[0])
kw = {"dtype": torch.bfloat16}
if a.attn:
    kw["attn_implementation"] = a.attn
tok = transformers.AutoTokenizer.from_pretrained(a.model)
model = cls.from_pretrained(a.model, **kw).to("cuda")
n_all = sum(p.numel() for p in model.parameters())
print(f"加载 {time.time() - t0:.1f}s | {conf.architectures[0]} | 参数 {n_all / 1e9:.2f}B "
      f"| attn={getattr(model.config, '_attn_implementation', None)}")
kinds = {}
for _, m in model.named_modules():
    t = type(m).__name__
    if "deltanet" in t.lower() or "linearattention" in t.lower():
        kinds[t] = kinds.get(t, 0) + 1
print("线性注意力模块:", kinds)

# 训练路径
model.train()
x = torch.randint(100, 20000, (2, 1024), device="cuda")
torch.cuda.synchronize()
t0 = time.time()
out = model(input_ids=x, labels=x)
out.loss.backward()
torch.cuda.synchronize()
gn = sum(float(p.grad.float().norm()) for p in model.parameters() if p.grad is not None)
loss = out.loss.item()
print(f"训练前向+反向 2×1024：loss={loss:.3f} 梯度范数和={gn:.1f} 用时 {time.time() - t0:.2f}s "
      f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB（首次含 JIT/调优）")
model.zero_grad(set_to_none=True)

# 生成路径
model.eval()
msgs = [{"role": "user", "content": "What is 23 + 58? Answer with the number only."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
ids = {k: v.to("cuda") for k, v in ids.items()}
with torch.no_grad():
    g = model.generate(**ids, max_new_tokens=16, do_sample=False)
txt = tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print(f"生成：23 + 58 = {txt!r}")

warns = [l for l in buf.getvalue().splitlines() if l.strip()]
slow = [l for l in warns if any(k in l.lower() for k in ("fast path", "falling back", "torch implementation"))]
ok = not slow and math.isfinite(loss) and gn > 0 and len(txt) > 0
print("快路径退化警告:", slow or "无")
print("✅ 通过" if ok else "❌ 不通过")
sys.exit(0 if ok else 1)
