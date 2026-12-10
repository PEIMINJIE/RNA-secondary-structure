"""Ulysses SP 补丁（verl/models/transformers/qwen4_moe_sp.py）的等价性测试。

同结构的小模型（随机初始化，层数 / 专家数 / n-gram 表缩小；attention、GDN 的 head 数与真模型一致，
含 PLE 空洞卷积、QSA indexer），按 verl 的打包方式（多条序列拼一条、SP 补齐的那段算最后一条）构造输入，
比较 SP=P 与单卡：
  * 逐 token logits（SP 各卡本地段拼回全长）；
  * 参数梯度（SP 各卡梯度求和 vs 单卡）；
  * QSA 选中的 token 下标（topk 完全一致才算过）。
fp32 下应只剩 kernel 累加顺序的误差；bf16 另跑一遍给量级参考。

用法：torchrun --nproc_per_node=2 env/verify/qw4_sp_equiv.py [--dtype fp32|bf16] [--lens 700,1500,...]
"""

import argparse
import os

import torch
import torch.distributed as dist
import transformers
from transformers import AutoConfig

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/root/models/Qwen4-35B-A3B")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--lens", default="700,1500,300,2101,9,1393")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--budget", type=int, default=128)
ap.add_argument("--experts-per-tok", type=int, default=2)
ap.add_argument("--ref-impl", default="sdpa")
ap.add_argument("--test-impl", default="flex")
ap.add_argument("--test-sp", type=int, default=1)
args = ap.parse_args()

dist.init_process_group("nccl")
rank, P = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
dev = torch.device("cuda")
dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

cfg = AutoConfig.from_pretrained(args.model)
t = cfg.text_config
nl = args.layers
t.layer_types = t.layer_types[:nl]
t.num_hidden_layers = nl
t.hidden_size = 512
t.hc_lowrank = 64
t.ple_embed_dim = 256
t.num_experts = 8
t.num_experts_per_tok = args.experts_per_tok
t.moe_intermediate_size = 128
t.shared_expert_intermediate_size = 128
t.ngram_vocab_size_base = 20000
t.indexer_budget = args.budget
if hasattr(t, "mtp_num_hidden_layers"):
    t.mtp_num_hidden_layers = 0
if hasattr(cfg.vision_config, "depth"):
    cfg.vision_config.depth = 1
cls = getattr(transformers, cfg.architectures[0])
mod = __import__(cls.__module__, fromlist=["x"])

torch.manual_seed(0)
model = cls._from_config(cfg, dtype=dtype, attn_implementation="sdpa").to(dev)
# 随机初始化之外，把 GDN / PLE 卷积等也打乱一点，避免某些参数恰好为常数掩盖切分错误
with torch.no_grad():
    for n, p in model.named_parameters():
        if "conv1d" in n or "A_log" in n or "dt_bias" in n:
            p.add_(0.1 * torch.randn_like(p))
    for p in model.parameters():
        dist.broadcast(p.data, 0)
model.train()
n_param = sum(p.numel() for p in model.parameters())

from verl.models.transformers.monkey_patch import _lp_patch_packed_causal_conv1d  # noqa: E402
from verl.models.transformers.qwen4_moe_sp import apply_qwen4_moe_ulysses  # noqa: E402
from verl.utils.ulysses import set_ulysses_sequence_parallel_group  # noqa: E402

_lp_patch_packed_causal_conv1d(model, mod)
apply_qwen4_moe_ulysses(model, mod)

# ---------------------------------------------------------------- 打包输入（与 transformer_impl.py 的构造一致）
lens = [int(x) for x in args.lens.split(",")]
g = torch.Generator().manual_seed(1)
total = sum(lens)
pad = (-total) % P
ids = torch.randint(0, t.vocab_size, (total + pad,), generator=g)
pos = torch.cat([torch.arange(n) for n in lens] + ([torch.arange(pad)] if pad else []))
seg = lens + ([pad] if pad else [])
cu = torch.tensor([0] + seg).cumsum(0).to(torch.int32).to(dev)
L = total + pad
kw = dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max(seg), max_length_k=max(seg),
          seq_idx=torch.repeat_interleave(torch.arange(len(seg), device=dev, dtype=torch.int32), cu.diff())[None])
ids, pos = ids[None].to(dev), pos[None].to(dev)
W = torch.randn(L, t.vocab_size, generator=g).to(dev)        # 损失权重（固定），loss = Σ logits·W

# 记录 QSA 选中的下标
captured = {}
_orig_bm = mod.build_attention_mask_from_topk if hasattr(mod, "build_attention_mask_from_topk") else None
import verl.models.transformers.qwen4_moe_sp as spmod  # noqa: E402
import transformers.masking_utils as mu  # noqa: E402

_orig_build = mu.build_attention_mask_from_topk


LAYER_OUT = []


def _hook(mod_, inp, out):
    LAYER_OUT.append((out[0] if isinstance(out, tuple) else out).detach().float().clone())


for _l in model.model.language_model.layers:
    _l.register_forward_hook(_hook)
SCORES = []


_orig_flex = spmod.qsa_flex_attention


def run(sp: bool, impl: str):
    os.environ["VERL_QSA_IMPL"] = impl
    set_ulysses_sequence_parallel_group(dist.group.WORLD if sp else None)
    model.zero_grad(set_to_none=True)
    tops = []
    LAYER_OUT.clear()

    def _cap(config, topk_indices, query_states, kv_length):
        tops.append(topk_indices.detach().clone())
        return _orig_build(config, topk_indices=topk_indices, query_states=query_states, kv_length=kv_length)

    def _cap_flex(q_, k_, v_, topk, *a, **k):
        tops.append(topk.detach().clone())
        return _orig_flex(q_, k_, v_, topk, *a, **k)

    mu.build_attention_mask_from_topk = _cap
    mod.build_attention_mask_from_topk = _cap
    spmod.qsa_flex_attention = _cap_flex
    try:
        h = model.model(input_ids=ids, position_ids=pos, attention_mask=None, use_cache=False, **kw).last_hidden_state
    finally:
        mu.build_attention_mask_from_topk = _orig_build
        mod.build_attention_mask_from_topk = _orig_build
        spmod.qsa_flex_attention = _orig_flex
    logits = model.lm_head(h)[0].float()                       # (L or L/P, V)
    if sp:
        Ll = L // P
        loss = (logits * W[rank * Ll:(rank + 1) * Ll]).sum()
    else:
        loss = (logits * W).sum()
    loss.backward()
    grads = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}
    if sp:
        for v in grads.values():
            dist.all_reduce(v)
        parts = [torch.empty_like(logits) for _ in range(P)]
        dist.all_gather(parts, logits.detach().contiguous())
        logits = torch.cat(parts, 0)
        tparts = []
        for tk in tops:
            ps = [torch.empty_like(tk) for _ in range(P)]
            dist.all_gather(ps, tk.contiguous())
            tparts.append(torch.cat(ps, dim=-2))
        tops = tparts
    layers = []
    for x in LAYER_OUT:
        if sp:
            ps = [torch.empty_like(x) for _ in range(P)]
            dist.all_gather(ps, x.contiguous())
            x = torch.cat(ps, 1)
        layers.append(x)
    set_ulysses_sequence_parallel_group(None)
    return logits.detach(), grads, tops, layers


ref_logits, ref_grads, ref_tops, ref_layers = run(sp=False, impl=args.ref_impl)
sp_logits, sp_grads, sp_tops, sp_layers = run(sp=bool(args.test_sp), impl=args.test_impl)

if rank == 0:
    print(f"参照: SP=1 {args.ref_impl}  对比: SP={P if args.test_sp else 1} {args.test_impl}")
    print(f"P={P} dtype={args.dtype} params={n_param/1e6:.1f}M layers={t.layer_types} lens={lens} pad={pad} L={L}")
    for i, (a, b) in enumerate(zip(ref_layers, sp_layers)):
        dd = (a - b).abs()
        print(f"  layer{i} ({t.layer_types[i]}): max|Δ|={dd.max().item():.3g} mean|Δ|={dd.mean().item():.3g} max|h|={a.abs().max().item():.3g}"
              f"  argmax tok={int(dd.amax(-1)[0].argmax())}")
    d = (sp_logits - ref_logits).abs()
    print(f"logits: max|Δ|={d.max().item():.3g}  mean|Δ|={d.mean().item():.3g}  max|ref|={ref_logits.abs().max().item():.3g}")
    lp_ref = torch.log_softmax(ref_logits, -1)
    lp_sp = torch.log_softmax(sp_logits, -1)
    tgt = torch.roll(ids[0], -1)
    dl = (lp_sp.gather(1, tgt[:, None]) - lp_ref.gather(1, tgt[:, None])).abs()[:, 0]
    print(f"log p(next): max|Δ|={dl.max().item():.3g}  mean={dl.mean().item():.3g}")
    # 按段报告（看跨卡边界的序列是否正确）
    for i, (a, b) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        print(f"  seg{i} [{a},{b}) max|Δlogp|={dl[a:b].max().item():.3g}")
    nt = len(ref_tops)
    ref_tops = [a.sort(-1).values for a in ref_tops]
    sp_tops = [b.sort(-1).values for b in sp_tops]
    same = [torch.equal(a, b) for a, b in zip(ref_tops, sp_tops)]
    print(f"QSA topk 下标一致：{sum(same)}/{nt} 层")
    for i, (a, b) in enumerate(zip(ref_tops, sp_tops)):
        if not torch.equal(a, b):
            diff = (a != b).any(-1)
            nsym = torch.stack([torch.tensor(len(set(x.tolist()) ^ set(y.tolist())) // 2)
                                for x, y in zip(a[0][diff[0]], b[0][diff[0]])])
            print(f"  attn#{i}: {diff.sum().item()} / {diff.numel()} 个 query 的选择集合不同；"
                  f"每个这样的 query 平均换了 {nsym.float().mean().item():.2f} 个 / 最多 {nsym.max().item()} 个 token（budget {t.indexer_budget}）")
    worst = []
    for n in ref_grads:
        r, s = ref_grads[n], sp_grads[n]
        den = r.abs().max().item()
        rel = (s - r).abs().max().item() / max(den, 1e-30)
        worst.append((rel, n, den))
    worst.sort(reverse=True)
    print("梯度 max 相对|Δ|（按最差排序，前 12）：")
    for rel, n, den in worst[:12]:
        print(f"  {rel:.3g}  {n}  (max|g|={den:.3g})")
    zero = [n for rel, n, den in worst if den == 0]
    print(f"单卡梯度全零的参数：{len(zero)} 个 {zero[:6]}")
dist.destroy_process_group()
