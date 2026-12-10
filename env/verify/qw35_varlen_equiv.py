"""Qwen3.5 + "torch_varlen" 注意力后端的正确性测试（小模型、随机权重、fp32）。

参考：transformers 原生实现（sdpa），每条序列单独前向（不打包）。
被测：verl 官方的 Qwen3.5 补丁（apply_monkey_patch）+ torch_varlen，多条序列打包成一条流，
      SP=P（torchrun 起 P 个进程）时按 verl 的 VLM 分支：模型拿全长 input_ids，进模型后再切。
比较：每条序列的 logits、参数梯度（loss = 各序列 logits 平方均值之和）。

用法：
  torchrun --nproc_per_node=1 env/verify/qw35_varlen_equiv.py
  torchrun --nproc_per_node=2 env/verify/qw35_varlen_equiv.py
"""
import argparse
import copy

import torch
import torch.distributed as dist
from transformers import AutoConfig

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/root/models/Qwen3.5-35B-A3B")
ap.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "torch_varlen"])
ap.add_argument("--leak", action="store_true", help="阴性对照：把整条流当成一条序列（故意串味），测试必须报 FAIL")
ap.add_argument("--lens", default="37,200,5,123,90", help="打包的各条序列长度")
args = ap.parse_args()

dist.init_process_group("nccl")
rank, P = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
dev = torch.device("cuda")
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

cfg = AutoConfig.from_pretrained(args.model)
t = cfg.text_config
# 缩小：4 层（3 GDN + 1 全注意力，保持原比例的顺序），小 hidden、少专家
t.num_hidden_layers = 4
t.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
t.hidden_size = 256
t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 64
t.linear_num_key_heads, t.linear_num_value_heads = 4, 8
t.linear_key_head_dim = t.linear_value_head_dim = 32
t.num_experts, t.num_experts_per_tok = 8, 2
t.moe_intermediate_size = t.shared_expert_intermediate_size = 128
t.vocab_size = 1024
if hasattr(t, "mtp_num_hidden_layers"):
    t.mtp_num_hidden_layers = 0
v = cfg.vision_config
v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 1, 64, 128, 2, 256

from transformers import Qwen3_5MoeForConditionalGeneration  # noqa: E402

cfg._attn_implementation = "sdpa"
model = Qwen3_5MoeForConditionalGeneration(cfg).to(dev, torch.float32)
model.train()
for m in model.modules():                       # 关掉 dropout 之类的随机性
    if hasattr(m, "p") and isinstance(getattr(m, "p"), float):
        m.p = 0.0

lens = [int(x) for x in args.lens.split(",")]
seqs = [torch.randint(0, t.vocab_size, (n,), device=dev) for n in lens]
for s in seqs:
    dist.broadcast(s, 0)

# ---------------- 参考：原生实现（sdpa），逐条前向。金标准 fp32；噪声底 bf16（看 bf16 本身带来多少误差）
def run_ref(dtype):
    m = copy.deepcopy(model).to(dtype)
    outs, loss = [], 0.0
    for s in seqs:
        o = m(input_ids=s[None]).logits[0].float()
        outs.append(o.detach())
        loss = loss + o.square().mean()
    loss.backward()
    g = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
    del m
    return outs, g


gold_logits, gold_grads = run_ref(torch.float32)
nf_logits, nf_grads = run_ref(torch.bfloat16)
model = model.to(torch.bfloat16)

# ---------------- 被测：verl 补丁 + torch_varlen，打包
from verl.models.transformers.monkey_patch import apply_monkey_patch  # noqa: E402
from verl.models.transformers.torch_varlen_attn import register  # noqa: E402
from verl.utils.ulysses import set_ulysses_sequence_parallel_group  # noqa: E402

register()
model.config._attn_implementation = args.attn
model.config.text_config._attn_implementation = args.attn
for m in model.modules():
    if hasattr(m, "config") and hasattr(m.config, "_attn_implementation") and m.config is not cfg.vision_config:
        try:
            m.config._attn_implementation = args.attn
        except Exception:
            pass
set_ulysses_sequence_parallel_group(dist.group.WORLD if P > 1 else None)
apply_monkey_patch(model, ulysses_sp_size=P, use_remove_padding=True, use_fused_kernels=False)

ids = torch.cat(seqs)
pos = torch.cat([torch.arange(n, device=dev) for n in lens])
total = ids.numel()
pad = (-total) % P
if pad:                                          # verl 的 SP 补齐：补的那段算成最后一条序列
    ids = torch.cat([ids, ids.new_zeros(pad)])
    pos = torch.cat([pos, torch.arange(pad, device=dev)])
if args.leak:
    pos = torch.arange(ids.numel(), device=dev)
cu = torch.tensor([0] + lens, device=dev).cumsum(0)
if pad:
    cu = torch.cat([cu, cu.new_tensor([total + pad])])
cu = cu.to(torch.int32)
cu_model = cu.new_tensor([0, ids.numel()]) if args.leak else cu

out = model(input_ids=ids[None], position_ids=pos[None], attention_mask=None, cu_seqlens=cu_model,
            cu_seqlens_cpu=cu_model.cpu()).logits[0].float()                    # SP>1 时是本卡那一段
Lloc = out.shape[0]
if P > 1:                                        # 把各卡的 logits 拼回全长（只用于比较，不参与反向）
    parts = [torch.empty_like(out) for _ in range(P)]
    dist.all_gather(parts, out.detach().contiguous())
    full = torch.cat(parts)
else:
    full = out.detach()
# 反向：与参考同一个 loss（各序列 logits 平方均值之和）。SP 下每卡只对自己那段求导，梯度在卡间求和。
s0 = rank * Lloc
w = torch.zeros(Lloc, device=dev)
for i, (a, b) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
    if i >= len(lens):
        break
    lo, hi = max(a, s0), min(b, s0 + Lloc)
    if hi > lo:
        w[lo - s0:hi - s0] = 1.0 / (lens[i] * out.shape[-1])
(out.square().sum(-1) * w).sum().backward()
grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
if P > 1:
    for g in grads.values():
        dist.all_reduce(g)

if rank == 0:
    def grad_rel(g):
        return {n: ((g[n] - gold_grads[n]).norm() / gold_grads[n].norm().clamp_min(1e-12)).item()
                for n in gold_grads if n in g}
    lt = lnf = 0.0
    direct, direct_mean = [], []
    for i, (a, n) in enumerate(zip(cu[:-1].tolist(), lens)):
        dt_ = (full[a:a + n] - gold_logits[i]).abs().max().item()
        dn_ = (nf_logits[i] - gold_logits[i]).abs().max().item()
        lt, lnf = max(lt, dt_), max(lnf, dn_)
        dd = (full[a:a + n] - nf_logits[i]).abs()
        direct.append(dd.max().item()); direct_mean.append(dd.mean().item())
        print(f"  序列 {i}（长 {n:3d}）与 fp32 金标准最大差：被测 {dt_:.2e} | bf16 原生 {dn_:.2e}；"
              f"被测 vs bf16 原生（同精度，只差打包）：最大 {dd.max().item():.2e} 平均 {dd.mean().item():.2e}")
    gt, gn = grad_rel(grads), grad_rel(nf_grads)
    missing = [n for n in gold_grads if n not in grads]
    med = lambda d: sorted(d.values())[len(d) // 2]
    print(f"[{args.attn}] SP={P}：logits 最大差 被测 {lt:.2e} vs bf16 原生 {lnf:.2e}；"
          f"参数梯度相对误差（中位/最大）被测 {med(gt):.2e}/{max(gt.values()):.2e} vs bf16 原生 "
          f"{med(gn):.2e}/{max(gn.values()):.2e}；缺梯度 {len(missing)} 个")
    gd = {n: ((grads[n] - nf_grads[n]).norm() / nf_grads[n].norm().clamp_min(1e-12)).item() for n in nf_grads if n in grads}
    print(f"  被测 vs bf16 原生：logits 平均差 最大 {max(direct_mean):.2e}；参数梯度相对差 中位 {med(gd):.2e}")
    ok = (lt <= 2 * lnf + 1e-3 and med(gt) <= 2 * med(gn) + 1e-4 and not missing
          and max(direct_mean) < 2e-2 and med(gd) < 5e-2)
    print("PASS（误差在 bf16 噪声范围内）" if ok else "FAIL（误差明显超过 bf16 噪声）")
dist.destroy_process_group()
