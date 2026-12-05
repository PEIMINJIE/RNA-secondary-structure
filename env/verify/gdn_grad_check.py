"""Gated DeltaNet 梯度正确性：fla 分块内核（bf16，实际训练走的路径）vs 逐步递推参考实现（fp32）。

背景：在 Hopper 上，Triton ≥3.4.0 且 <3.7.1 时 fla 的 chunk_bwd_dqkwg 会算错（fla #640）。
这里不看「有没有报错」，直接比数值。维度取 Qwen3.5-2B 线性注意力层的量级。
误差 = 相对 RMSE（rmse(实际 − 参考) / rmse(参考)）。
用法: python -I gdn_grad_check.py
通过条件：输出和 5 个梯度的误差都 < 0.02（bf16 的正常量级），且没有 NaN。
"""
import sys

import torch
import torch.nn.functional as F
import triton
import fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

torch.manual_seed(0)
dev = "cuda"
B, T, H, K, V = 2, 512, 16, 128, 128
scale = K ** -0.5
print(f"fla {fla.__version__} | triton {triton.__version__} | torch {torch.__version__} | {torch.cuda.get_device_name(0)}")

q = torch.randn(B, T, H, K, device=dev)
k = F.normalize(torch.randn(B, T, H, K, device=dev), p=2, dim=-1)
v = torch.randn(B, T, H, V, device=dev)
g = F.logsigmoid(torch.randn(B, T, H, device=dev))          # log 衰减，fp32（模型里 g 就是 fp32）
beta = torch.rand(B, T, H, device=dev).sigmoid()
do = torch.randn(B, T, H, V, device=dev)

ref = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
o_ref, _ = naive_recurrent_gated_delta_rule(q=ref[0], k=ref[1], v=ref[2], beta=ref[4], g=ref[3], scale=scale)
(o_ref * do).sum().backward()

tri = [q.bfloat16(), k.bfloat16(), v.bfloat16(), g.clone(), beta.bfloat16()]
tri = [t.clone().requires_grad_(True) for t in tri]
o_tri, _ = chunk_gated_delta_rule(q=tri[0], k=tri[1], v=tri[2], g=tri[3], beta=tri[4], scale=scale)
(o_tri.float() * do).sum().backward()


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / (b.pow(2).mean().sqrt() + 1e-12)).item()


rows = [("o", o_tri, o_ref)] + [(n, t.grad, r.grad) for n, t, r in zip(("dq", "dk", "dv", "dg", "dbeta"), tri, ref)]
worst, nan = 0.0, False
for n, a, b in rows:
    e = rel(a, b)
    worst = max(worst, e)
    has_nan = bool(torch.isnan(a).any())
    nan |= has_nan
    flag = "✅" if e < 0.02 else ("⚠️" if e < 0.05 else "❌")
    print(f"  {flag} {n:6s} 相对误差 {e:.2e}   有 NaN: {has_nan}")
ok = worst < 0.02 and not nan
print(f"最大相对误差 {worst:.2e} → {'✅ 通过（bf16 正常误差量级）' if ok else '❌ 不通过'}")
sys.exit(0 if ok else 1)
