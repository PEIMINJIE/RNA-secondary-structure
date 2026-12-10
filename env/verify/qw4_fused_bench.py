"""逐元素融合（verl/models/transformers/qwen4_moe_fused.py）的等价性 + 速度 + 显存测试。

真实维度的完整 decoder layer（GDN 层、全注意力+QSA 层，各带 MoE 与 hyper-connection），SP=P。
同一组权重 / 输入，分别用 transformers 原实现和融合版跑前向+反向，比较：
  输出、输入梯度、参数梯度的相对误差；前向/反向耗时（取第 3 次）；显存峰值。

用法：torchrun --nproc_per_node=2 env/verify/qw4_fused_bench.py --tokens 42580
"""
import argparse
import copy

import torch
import torch.distributed as dist
import transformers
from transformers import AutoConfig

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/root/models/Qwen4-35B-A3B")
ap.add_argument("--tokens", type=int, default=42580, help="每张卡本地 token 数（训练里 85k/2）")
ap.add_argument("--nseq", type=int, default=5)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--prof", action="store_true", help="每种实现各 profile 一次前向+反向，打印 GPU 耗时前 15 的 kernel")
args = ap.parse_args()

dist.init_process_group("nccl")
rank, P = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
dev = torch.device("cuda")
torch.manual_seed(0)

cfg = AutoConfig.from_pretrained(args.model)
t = cfg.text_config
t._attn_implementation = "sdpa"
cls = getattr(transformers, cfg.architectures[0])
M = __import__(cls.__module__, fromlist=["x"])

from verl.models.transformers.monkey_patch import _lp_patch_packed_causal_conv1d  # noqa: E402
import verl.models.transformers.qwen4_moe_sp as spmod  # noqa: E402
import verl.models.transformers.qwen4_moe_fused as fz  # noqa: E402
from verl.utils.ulysses import set_ulysses_sequence_parallel_group  # noqa: E402
import transformers.masking_utils as mu  # noqa: E402


class _Fake:
    pass


fake = _Fake()
fake.__module__ = cls.__module__
fake.config = cfg
_lp_patch_packed_causal_conv1d(fake, M)
spmod.apply_qwen4_moe_ulysses(fake, M)
set_ulysses_sequence_parallel_group(dist.group.WORLD if P > 1 else None)

Ll = args.tokens
L = Ll * P
seg = [L // args.nseq] * args.nseq
seg[-1] += L - sum(seg)
cu = torch.tensor([0] + seg).cumsum(0).to(torch.int32).to(dev)
pos = torch.cat([torch.arange(n) for n in seg]).to(dev)[None]
kw = dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max(seg), max_length_k=max(seg),
          seq_idx=torch.repeat_interleave(torch.arange(len(seg), device=dev, dtype=torch.int32), cu.diff())[None])
rot = M.Qwen4MoeTextRotaryEmbedding(config=t).to(dev)
H, hc = t.hidden_size, t.hc_count
am = mu.create_compression_mask(config=t, inputs_embeds=torch.zeros(1, L, 1, device=dev), attention_mask=None,
                                cache=None, cu_seq_lens_q=cu)
cos, sin = rot(torch.zeros(1, L, H, device=dev, dtype=torch.bfloat16), pos[None].expand(3, -1, -1))
GB = 1024 ** 3
dt = torch.bfloat16


def pick_layer(kind):
    ple_ids = set(getattr(t, "ple_layer_ids", []) or [])
    for i, lt in enumerate(t.layer_types):
        if lt == kind and (i + 1) not in ple_ids:
            return i
    raise SystemExit(f"no {kind} layer")


def run(layer, x0, reps):
    times, out_keep, grads = [], None, None
    for it in range(reps):
        layer.zero_grad(set_to_none=True)
        x = x0.detach().clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        out = layer(x, (cos, sin), attention_mask=am, conv_mask=None, **kw)
        e1.record()
        (out.float().square().mean()).backward()
        e2.record()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        times.append((e0.elapsed_time(e1) / 1e3, e1.elapsed_time(e2) / 1e3))
        if it == reps - 1:
            out_keep = out.detach()
            grads = {"x": x.grad.detach()} | {n: p.grad.detach().clone() for n, p in layer.named_parameters()
                                              if p.grad is not None}
        del out
    return times[-1], peak, out_keep, grads


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


for kind in ("linear_attention", "indexed_attention"):
    idx = pick_layer(kind)
    base_layer = M.Qwen4MoeTextDecoderLayer(t, idx).to(dev, dt)
    with torch.no_grad():                      # RMSNorm 权重初始化是 0（用 1+w），给点扰动让测试有意义
        for n, p in base_layer.named_parameters():
            if "norm" in n and p.dim() == 1:
                p.normal_(0, 0.1)
    base_layer.train()
    x0 = torch.randn(1, Ll, H * hc, device=dev, dtype=dt)

    fz.unapply_qwen4_moe_fused(M)
    (tf0, tb0), pk0, o0, g0 = run(base_layer, x0, args.reps)
    fz.apply_qwen4_moe_fused(M)
    (tf1, tb1), pk1, o1, g1 = run(base_layer, x0, args.reps)
    fz.unapply_qwen4_moe_fused(M)

    if args.prof:
        from torch.profiler import ProfilerActivity, profile
        for tag, on in (("原实现", False), ("融合版", True)):
            (fz.apply_qwen4_moe_fused if on else fz.unapply_qwen4_moe_fused)(M)
            x = x0.detach().clone().requires_grad_(True)
            with profile(activities=[ProfilerActivity.CUDA]) as pf:
                base_layer(x, (cos, sin), attention_mask=am, conv_mask=None, **kw).float().square().mean().backward()
                torch.cuda.synchronize()
            if rank == 0:
                ev = sorted(pf.key_averages(), key=lambda e: -e.self_device_time_total)
                tot = sum(e.self_device_time_total for e in ev)
                print(f"  [{tag}] GPU 合计 {tot / 1e6:.3f}s，前 15：")
                for e in ev[:15]:
                    print(f"     {e.self_device_time_total / 1e3:8.1f} ms {100 * e.self_device_time_total / tot:5.1f}%  {e.key[:90]}")
        fz.unapply_qwen4_moe_fused(M)
    worst = max(((n, rel(g1[n], g0[n])) for n in g0), key=lambda z: z[1])
    if rank == 0:
        print(f"\n== {kind} 层 #{idx}，本地 {Ll} token / 全长 {L}")
        print(f"  原实现  前向 {tf0:6.3f}s  反向 {tb0:6.3f}s  合计 {tf0 + tb0:6.3f}s  显存峰值 +{pk0 / GB:6.2f} GB")
        print(f"  融合版  前向 {tf1:6.3f}s  反向 {tb1:6.3f}s  合计 {tf1 + tb1:6.3f}s  显存峰值 +{pk1 / GB:6.2f} GB")
        print(f"  加速 {(tf0 + tb0) / (tf1 + tb1):.2f}x ；显存 {(pk1 - pk0) / GB:+.2f} GB")
        print(f"  相对误差：输出 {rel(o1, o0):.2e}  输入梯度 {rel(g1['x'], g0['x']):.2e}  "
              f"最差的参数梯度 {worst[0]} {worst[1]:.2e}", flush=True)
    del base_layer, o0, o1, g0, g1
    torch.cuda.empty_cache()

dist.destroy_process_group()
