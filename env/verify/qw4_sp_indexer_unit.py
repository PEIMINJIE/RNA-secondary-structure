"""QSA indexer 选择逻辑的隔离测试：同一份 hidden，单卡原实现 vs SP 版（本地 query + 全长段起点），下标逐个比对。
用法：torchrun --nproc_per_node=2 env/verify/qw4_sp_indexer_unit.py"""
import os
import torch, torch.distributed as dist, transformers
from transformers import AutoConfig
import transformers.masking_utils as mu

dist.init_process_group("nccl"); rank, P = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank); dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
cfg = AutoConfig.from_pretrained("/root/models/Qwen4-35B-A3B"); t = cfg.text_config
cls = getattr(transformers, cfg.architectures[0]); M = __import__(cls.__module__, fromlist=["x"])
from verl.utils.ulysses import set_ulysses_sequence_parallel_group
import verl.models.transformers.qwen4_moe_sp as spmod

class _Dummy: pass
fake = _Dummy(); fake.__module__ = cls.__module__
ok_all = True
for budget, lens in [(128, [700, 1500, 300, 2101, 9, 1393]), (2048, [5000, 3001, 13, 7987]), (64, [4096, 4096])]:
    t.indexer_budget = budget
    torch.manual_seed(0)
    idx = M.Qwen4MoeTextQSAIndexer(t, 3).to(dev).float()
    for p_ in idx.parameters(): dist.broadcast(p_.data, 0)
    rot = M.Qwen4MoeTextRotaryEmbedding(config=t).to(dev)
    total = sum(lens); pad = (-total) % P; seg = lens + ([pad] if pad else []); L = total + pad
    cu = torch.tensor([0] + seg).cumsum(0).to(torch.int32).to(dev)
    pos = torch.cat([torch.arange(n) for n in seg]).to(dev)[None]
    torch.manual_seed(1); h = torch.randn(1, L, t.hidden_size, device=dev)
    dist.broadcast(h, 0)
    x = torch.zeros(1, L, 1, device=dev)
    am = mu.create_compression_mask(config=t, inputs_embeds=x, attention_mask=None, cache=None, cu_seq_lens_q=cu)
    pid = pos[None].expand(3, -1, -1)
    cos, sin = rot(h, pid)
    with torch.no_grad():
        ref = idx(hidden_states=h, position_embeddings=(cos, sin), attention_mask=am, cache=None)
        if not hasattr(spmod, "_indexer_sp"):
            spmod.apply_qwen4_moe_ulysses(fake, M)
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        Ll = L // P
        loc = spmod._indexer_sp(idx, h[:, rank*Ll:(rank+1)*Ll], cos, sin, am, rank, Ll, L)
        set_ulysses_sequence_parallel_group(None)
    r_ = ref[:, rank*Ll:(rank+1)*Ll].sort(-1).values; l_ = loc.sort(-1).values
    nd = torch.tensor([(r_ != l_).any(-1).sum().item()], device=dev); dist.all_reduce(nd)
    # 跨序列泄漏检查：每个 query 选中的 KV 下标必须落在本序列 [起点, 自己] 之内
    q = torch.arange(rank*Ll, (rank+1)*Ll, device=dev)
    start = cu[torch.searchsorted(cu[1:], q, right=True)].long()
    v = l_[0]; valid = v >= 0
    leak = (valid & ((v < start[:, None]) | (v > q[:, None]))).sum(); dist.all_reduce(leak)
    if rank == 0:
        print(f"budget={budget} lens={lens} L={L}: 选择不同的 query {nd.item()} / {L}；越界(跨序列或看未来) {leak.item()}")
    ok_all &= nd.item() == 0 and leak.item() == 0
if rank == 0: print("PASS" if ok_all else "FAIL")
dist.destroy_process_group()
