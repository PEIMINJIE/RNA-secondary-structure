"""用 profiler 抓一次真实的前向+反向，看 DeltaNet 实际跑的是哪些 GPU 内核。

transformers 5.x 是在运行时挑内核的（fla / causal-conv1d 不在就悄悄退回纯 PyTorch 实现），
只看「有没有装」判断不了，这里直接看跑了什么。
用法: python -I kernel_trace.py <模型目录>
通过条件：出现 fla 的 chunk 内核 + causal_conv1d 内核；Hopper 上还应出现 tilelang 内核（kernel_kernel）。
"""
import collections
import sys

import torch
import transformers
from torch.profiler import ProfilerActivity, profile

path = sys.argv[1]
conf = transformers.AutoConfig.from_pretrained(path)
model = getattr(transformers, conf.architectures[0]).from_pretrained(path, dtype=torch.bfloat16).cuda().train()
x = torch.randint(100, 20000, (1, 512), device="cuda")
model(input_ids=x, labels=x).loss.backward()          # 预热（含 JIT）
model.zero_grad(set_to_none=True)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    model(input_ids=x, labels=x).loss.backward()
    torch.cuda.synchronize()

names = collections.Counter(e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
fla_k = {n: c for n, c in names.items() if "chunk" in n or "gated_delta" in n or "wy_repr" in n}
conv_k = {n: c for n, c in names.items() if "causal_conv1d" in n}
tl_k = {n: c for n, c in names.items() if n == "kernel_kernel"}
print(f"共 {len(names)} 种 CUDA 内核")
for title, d in (("fla", fla_k), ("causal_conv1d", conv_k), ("tilelang", tl_k)):
    print(f"  {title}: {len(d)} 种，调用 {sum(d.values())} 次")
    for n, c in sorted(d.items(), key=lambda t: -t[1])[:6]:
        print(f"      {c:4d}×  {n[:100]}")
hopper = torch.cuda.get_device_capability(0)[0] == 9
ok = bool(fla_k) and bool(conv_k) and (bool(tl_k) or not hopper)
print("✅ 通过：DeltaNet 走的是 fla + causal-conv1d" + ("（Hopper：反向用 tilelang）" if hopper else "")
      if ok else "❌ 不通过：DeltaNet 没走快路径（或 Hopper 上缺 tilelang）")
sys.exit(0 if ok else 1)
