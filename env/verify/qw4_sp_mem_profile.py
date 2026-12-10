"""训练显存剖析：真实维度的单层（GDN / PLE / 全注意力+QSA / MoE），SP=P，本地 --tokens 个 token，
逐层量前向、反向的峰值增量（相对进入该层前），并打印 sdpa 实际可用的后端。

用法：torchrun --nproc_per_node=2 env/verify/qw4_sp_mem_profile.py --tokens 49152
"""
import argparse
import os

import torch
import torch.distributed as dist
import transformers
from transformers import AutoConfig

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/root/models/Qwen4-35B-A3B")
ap.add_argument("--tokens", type=int, default=49152, help="每张卡本地 token 数")
ap.add_argument("--nseq", type=int, default=8, help="打包的序列条数（均分）")
args = ap.parse_args()

dist.init_process_group("nccl")
rank, P = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
dev = torch.device("cuda")

cfg = AutoConfig.from_pretrained(args.model)
t = cfg.text_config
t.ngram_vocab_size_base = 20000          # n-gram 表缩小（它是参数，不是激活；FSDP 拉齐的 38 GB 另算）
t._attn_implementation = "sdpa"
cls = getattr(transformers, cfg.architectures[0])
M = __import__(cls.__module__, fromlist=["x"])

from verl.models.transformers.monkey_patch import _lp_patch_packed_causal_conv1d  # noqa: E402
import verl.models.transformers.qwen4_moe_sp as spmod  # noqa: E402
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
ids = torch.randint(0, t.vocab_size, (1, L), device=dev)
dist.broadcast(ids, 0)

rot = M.Qwen4MoeTextRotaryEmbedding(config=t).to(dev)
H = t.hidden_size
hc = t.hc_count
x0 = torch.zeros(1, L, 1, device=dev)
am = mu.create_compression_mask(config=t, inputs_embeds=x0, attention_mask=None, cache=None, cu_seq_lens_q=cu)
cos, sin = rot(torch.zeros(1, L, H, device=dev, dtype=torch.bfloat16), pos[None].expand(3, -1, -1))

GB = 1024 ** 3


def measure(name, fn_fwd, reps=2):
    """前向 + 反向各计一次显存峰值；耗时取第 2 次（第 1 次含编译 / autotune）。"""
    times = []
    for it in range(reps):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        out = fn_fwd()
        out = out[0] if isinstance(out, tuple) else out
        e1.record()
        torch.cuda.synchronize()
        fwd_peak = torch.cuda.max_memory_allocated() - base
        saved = torch.cuda.memory_allocated() - base
        torch.cuda.reset_peak_memory_stats()
        out.float().square().mean().backward()
        e2.record()
        torch.cuda.synchronize()
        bwd_peak = torch.cuda.max_memory_allocated() - base
        times.append((e0.elapsed_time(e1) / 1e3, e1.elapsed_time(e2) / 1e3))
        del out
    torch.cuda.empty_cache()
    tf, tb = times[-1]
    if rank == 0:
        print(f"{name:<28} 前向 {tf:6.2f}s  反向 {tb:6.2f}s | 显存：前向峰值 +{fwd_peak / GB:6.2f} GB  "
              f"留存 +{saved / GB:6.2f} GB  反向峰值 +{bwd_peak / GB:6.2f} GB", flush=True)


def h_in(width):
    return torch.randn(1, Ll, width, device=dev, dtype=torch.bfloat16, requires_grad=True)


dt = torch.bfloat16
if rank == 0:
    print(f"P={P} 本地 {Ll} token / 全长 {L}；{args.nseq} 条序列", flush=True)
    print(f"sdpa 后端开关：flash={torch.backends.cuda.flash_sdp_enabled()} mem_eff={torch.backends.cuda.mem_efficient_sdp_enabled()} "
          f"cudnn={torch.backends.cuda.cudnn_sdp_enabled()} math={torch.backends.cuda.math_sdp_enabled()}", flush=True)

# 1. GDN
gdn = M.Qwen4MoeTextGatedDeltaNet(t, 0).to(dev, dt)
measure("GDN（线性注意力）", lambda: gdn(h_in(H), **kw))
del gdn

# 2. PLE（只看激活；表已缩小）
ple = M.Qwen4MoeTextPLELayer(t, 1, 0).to(dev, dt)
measure("PLE（n-gram + 空洞卷积）", lambda: ple(h_in(H * hc), ids, None, **kw))
del ple

# 3. 全注意力 + QSA：块稀疏 flex vs transformers 稠密 mask（sdpa）
attn = M.Qwen4MoeTextAttention(t, 3).to(dev, dt)
attn.train()
for impl in (["flex", "sdpa"] if not os.environ.get("SKIP_DENSE") else ["flex"]):
    os.environ["VERL_QSA_IMPL"] = impl
    try:
        measure(f"全注意力+QSA [{impl}]", lambda: attn(h_in(H), (cos, sin), attention_mask=am, **kw)[0])
    except torch.OutOfMemoryError as e:
        if rank == 0:
            print(f"全注意力+QSA [{impl}]: OOM —— {str(e)[:120]}", flush=True)
        torch.cuda.empty_cache()
os.environ["VERL_QSA_IMPL"] = "flex"
del attn

# 4. MoE
moe = M.Qwen4MoeTextSparseMoeBlock(t).to(dev, dt)
measure("MoE（256 选 8 + 共享专家）", lambda: moe(h_in(H)))
del moe

# 5. hyper-connection 一层的残差流本身
if rank == 0:
    print(f"残差流（hc={hc}×hidden，bf16）每层输入 {Ll * H * hc * 2 / GB:.2f} GB；40 层 GC 存点合计 {40 * Ll * H * hc * 2 / GB:.1f} GB", flush=True)
dist.destroy_process_group()
