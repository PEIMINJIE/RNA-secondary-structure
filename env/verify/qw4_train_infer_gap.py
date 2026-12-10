"""训练侧（HF + verl 本地补丁）重算 log-prob，量三种偏差（2026-12-09）。

输入是 qw4_gen_logprobs.py 写的 jsonl（推理引擎采样的 token + 推理侧 log-prob）。

  0. 卷积补丁单元测试：causal_conv1d 带 seq_idx 的打包前向 / 反向 vs 逐条，数值要一致。
  1. 训练侧打包 vs 逐条（alone）：use_dynamic_bsz=True 时同一条序列和别人拼在一起算，
     与 MICRO_BS=1 时单独算的差。拼批补丁正确时应落在「形状噪声」量级（见 3）。
  2. 训练侧两种不同拼法之间（packA vs packB）：这就是 dynamic bsz 下 old log-prob（整批分组）
     与第一次 update（mini batch 内分组）之间、参数还没动时的 ratio 噪声。
  3. 训练侧 vs 推理侧：每个 token 的 log ratio、落进 PPO clip 区间外的比例、K3 KL 估计。

前向口径照 verl：bf16 权重 + torch.autocast(bf16)、remove_padding 打包（attention_mask=None，
position_ids 每段从 0 起）、apply_monkey_patch(use_remove_padding=True)，打包时传
cu_seq_lens_q/k、max_length_q/k、seq_idx（与 transformer_impl.py 里 [local patch 2026-12-09] 那段同一构造）。

用法（单卡；PYTHONPATH 指向打过补丁的 verl 源码）:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<verl 源码> python env/verify/qw4_train_infer_gap.py \
      --model <模型目录> --samples <gen 的输出> [--budget 49152] [--out <json>]
"""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--samples", required=True)
ap.add_argument("--budget", type=int, default=49152, help="每个 micro batch 的 token 上限（ppo_max_token_len_per_gpu）")
ap.add_argument("--out", default=None)
ap.add_argument("--router-fp32", action="store_true", help="实验：MoE 路由 gate 用 fp32 算")
args = ap.parse_args()
dev = "cuda:0"
CLIP_LO, CLIP_HI = 0.2, 0.28   # 训练脚本里的 clip_ratio_low / high

# ---------------------------------------------------------------- 0. 卷积补丁单元测试
import transformers  # noqa: E402
from transformers import AutoConfig  # noqa: E402

cfg = AutoConfig.from_pretrained(args.model)
cls = getattr(transformers, cfg.architectures[0])
mod = __import__(cls.__module__, fromlist=["x"])


def conv_unit_test():
    from verl.models.transformers.monkey_patch import _lp_patch_packed_causal_conv1d

    class _M:  # 只为过 model_type 检查
        config = cfg
    _lp_patch_packed_causal_conv1d(_M, mod)
    fn = mod.causal_conv1d_fn
    assert getattr(fn, "_lp_packed", False), "卷积补丁没装上"
    for dil in (1, 3):   # 1 = 线性注意力层的卷积（走 causal_conv1d），3 = PLE 层的空洞卷积（走补丁里的分段实现）
        torch.manual_seed(0)
        C, lens = 256, [37, 300, 91]
        xs = [torch.randn(1, C, L, device=dev, dtype=torch.bfloat16, requires_grad=True) for L in lens]
        w = torch.randn(C, 4, device=dev, dtype=torch.bfloat16, requires_grad=True)
        b = None if dil == 3 else torch.randn(C, device=dev, dtype=torch.bfloat16, requires_grad=True)
        params = xs + [w] + ([b] if b is not None else [])
        ref = [fn(x, w, b, activation="silu", dilation=dil) for x in xs]          # 逐条：transformers 原路径
        g = [torch.randn_like(r) for r in ref]
        gref = torch.autograd.grad(sum((r * gg).sum() for r, gg in zip(ref, g)), params)
        xp = torch.cat(xs, dim=2)
        seq_idx = torch.cat([torch.full((L,), i, dtype=torch.int32) for i, L in enumerate(lens)]).to(dev)[None]
        out = fn(xp, w, b, activation="silu", dilation=dil, seq_idx=seq_idx,
                 cu_seq_lens_q=None, max_length_q=1)                                 # 模型会顺带传进来的键
        gp = torch.autograd.grad((out * torch.cat(g, dim=2)).sum(), params)
        d_out = (out - torch.cat(ref, dim=2)).abs().max().item()
        d_g = max((a - c).abs().max().item() / (c.abs().max().item() + 1e-6) for a, c in zip(gp, gref))
        leak = (fn(xp, w, b, activation="silu", dilation=dil)[..., lens[0]:lens[0] + 3 * dil] - ref[1][..., :3 * dil]).abs().max().item()
        print(f"[0] conv 补丁 dilation={dil}: 前向 max|Δ|={d_out:.3g}  反向 max 相对|Δ|={d_g:.3g}  （对照：不带 seq_idx 时段首 max|Δ|={leak:.3g}）")
        assert d_out < 2e-2 and d_g < 2e-2, "卷积补丁数值不一致"


conv_unit_test()

# ---------------------------------------------------------------- 模型
from verl.models.transformers.monkey_patch import apply_monkey_patch  # noqa: E402

t0 = time.time()
model = cls.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev).eval()
apply_monkey_patch(model=model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
print(f"loaded {cls.__name__} in {time.time() - t0:.0f}s", flush=True)

if args.router_fp32:
    Router = next(type(m) for m in model.modules() if type(m).__name__.endswith("TopKRouter"))

    def _router_fp32(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        with torch.autocast("cuda", enabled=False):
            router_logits = F.linear(hidden_states.float(), self.weight.float())
        router_probs = torch.softmax(router_logits, dim=-1)
        top_v, top_i = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_v = top_v / top_v.sum(dim=-1, keepdim=True)
        return router_logits, top_v.to(hidden_states.dtype), top_i

    Router.forward = _router_fp32
    print(f"router fp32: {Router.__name__}.forward 已替换")

samples = [json.loads(line) for line in open(args.samples)]
seqs = [torch.tensor(s["prompt_ids"] + s["response_ids"]) for s in samples]
resp_slices = [slice(len(s["prompt_ids"]) - 1, len(s["prompt_ids"]) - 1 + len(s["response_ids"])) for s in samples]
L = [len(x) for x in seqs]
print(f"{len(seqs)} 条，总长 min/med/max = {min(L)}/{sorted(L)[len(L)//2]}/{max(L)} token；budget {args.budget}")
assert max(L) <= args.budget


@torch.no_grad()
def forward_packed(group):
    """group: 序列下标列表 → {下标: 逐位置 log p(下一个 token)}（长度 L_i - 1）。"""
    ids = torch.cat([seqs[i] for i in group])[None].to(dev)
    pos = torch.cat([torch.arange(L[i]) for i in group])[None].to(dev)
    kw = {}
    if len(group) > 1:
        cu = torch.tensor([0] + [L[i] for i in group], dtype=torch.int32).cumsum(0).to(torch.int32).to(dev)
        lens = cu.diff()
        kw = dict(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=int(lens.max()), max_length_k=int(lens.max()),
                  seq_idx=torch.repeat_interleave(torch.arange(len(group), device=dev, dtype=torch.int32), lens)[None])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(input_ids=ids, position_ids=pos, attention_mask=None, use_cache=False, **kw).last_hidden_state[0]
    tgt = torch.roll(ids[0], -1)
    lp = torch.empty(h.shape[0], device=dev, dtype=torch.float32)
    for s in range(0, h.shape[0], 4096):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.lm_head(h[s:s + 4096])
        lp[s:s + 4096] = F.log_softmax(logits.float(), -1).gather(-1, tgt[s:s + 4096, None])[:, 0]
    out, off = {}, 0
    for i in group:
        out[i] = lp[off:off + L[i] - 1].cpu()
        off += L[i]
    return out


def make_groups(order):
    """贪心按 budget 装箱（verl 用的是负载均衡分区，组成不同但同样是「和别人拼在一起」）。"""
    groups, cur, tot = [], [], 0
    for i in order:
        if tot + L[i] > args.budget and cur:
            groups.append(cur); cur, tot = [], 0
        cur.append(i); tot += L[i]
    groups.append(cur)
    return groups


def run(groups):
    res = {}
    for g in groups:
        res.update(forward_packed(g))
    return [res[i][resp_slices[i]] for i in range(len(seqs))]


t0 = time.time()
alone = run([[i] for i in range(len(seqs))])
gA = make_groups(list(range(len(seqs))))
order = list(range(len(seqs))); random.Random(1).shuffle(order)
gB = make_groups(order)
packA, packB = run(gA), run(gB)
print(f"forward 完成 {time.time() - t0:.0f}s；packA {len(gA)} 组 {[len(g) for g in gA]}，packB {len(gB)} 组 {[len(g) for g in gB]}")
vllm = [torch.tensor(s["vllm_logprobs"]) for s in samples]


def stats(name, a_list, b_list):
    """r = a - b（log ratio，逐 token），只看 response token。"""
    r = torch.cat([a - b for a, b in zip(a_list, b_list)]).double()
    ar = r.abs()
    ratio = r.exp()
    clip_out = ((ratio < 1 - CLIP_LO) | (ratio > 1 + CLIP_HI)).double().mean().item()
    k3 = (ratio - 1 - r).mean().item()
    seq_mean = torch.tensor([(a - b).double().mean().item() for a, b in zip(a_list, b_list)])
    seq_k3 = torch.tensor([((a - b).double().exp() - 1 - (a - b).double()).mean().item() for a, b in zip(a_list, b_list)])
    d = dict(n_tok=int(r.numel()), mean_abs=ar.mean().item(), p50_abs=ar.median().item(),
             p99_abs=ar.quantile(0.99).item() if r.numel() < 16_000_000 else float("nan"), max_abs=ar.max().item(),
             mean_r=r.mean().item(), frac_outside_clip=clip_out, frac_abs_gt_1=(ar > 1).double().mean().item(),
             k3_kl=k3, seq_mean_r_absmax=seq_mean.abs().max().item(),
             seq_k3=[round(v, 5) for v in seq_k3.tolist()],
             seq_k3_quantiles={q: round(seq_k3.quantile(q).item(), 5) for q in (0.5, 0.75, 0.9, 0.95, 1.0)})
    print(f"  {name:34s} mean|r|={d['mean_abs']:.4f} p50={d['p50_abs']:.4f} p99={d['p99_abs']:.3f} max={d['max_abs']:.2f} "
          f"| mean r={d['mean_r']:+.4f} | clip 外 {100*clip_out:.2f}% | |r|>1 {100*d['frac_abs_gt_1']:.3f}% | K3 KL={k3:.5f}\n"
          f"      按序列平均 K3 的分位数 {d['seq_k3_quantiles']}")
    return d


print("—— 只统计 response token（r = 前者 log p − 后者 log p）")
res = {
    "1_packA_vs_alone": stats("[1] 训练侧 packA vs alone", packA, alone),
    "2_packB_vs_packA": stats("[2] 训练侧 packB vs packA（ratio 噪声）", packB, packA),
    "3_alone_vs_vllm": stats("[3] 训练侧 alone vs 推理侧", alone, vllm),
    "3_packA_vs_vllm": stats("[3] 训练侧 packA vs 推理侧", packA, vllm),
}
if args.out:
    json.dump({"args": vars(args), "groupsA": gA, "groupsB": gB, "lens": L, "stats": res}, open(args.out, "w"), indent=1)
    print("->", args.out)
