"""第 1 轮 SFT（handoff §5.1）：合成破坏数据上的多轮监督。

设计取舍，都按 handoff 的硬约束来：
  * **不开 Sequence Parallel**（§6.5 ②：GDN 是沿时间的递推，SP 天生不友好；
    而我们最长样本 ~6.5k token，根本不需要 SP）。用 DDP，每卡一份完整模型。
  * loss 只在 assistant 轮（§2.1），掩码由 `render_sft.encode_manual` 算
    —— 不用 apply_chat_template 相减，那条路在这个模板上会静默算错（见该文件说明）。
  * **thinking 全程关闭**：训练和推理两边都不要 `<think>` 块（理由同上）。
  * 启动时报一次 kernel 实际走的是哪条路（§6.5 ①：不装 causal_conv1d 会静默退化，
    不报错）。这个数要写进报告，不能默认"装了就快"。
  * 存 checkpoint 之后立刻重新别名化（厂商名不许回到磁盘）。

用法（单机多卡）：
  torchrun --nproc_per_node=4 harness/train_sft.py --data 'data/sft/shard_00*.jsonl.gz' ...
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(msg, rank=0):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def open_any(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def expand(patterns):
    files = []
    for pat in patterns:
        files += sorted(glob.glob(pat if os.path.isabs(pat) else os.path.join(ROOT, pat)))
    return files


def load_records(files, limit):
    """按**文件**切给各 rank（而不是每个 rank 都把 189 万条读进内存 —— 那是 8×
    的宿主内存浪费）。读到还在写的 gz 就正常收尾。"""
    recs = []
    for p in files:
        try:
            with open_any(p) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        break          # gz 还在写，末尾半行，正常收尾
                    if limit and len(recs) >= limit:
                        return recs
        except (OSError, EOFError):
            continue                   # 还在写的 gz，跳过
    return recs


def kernel_report(model):
    """§6.5 ①：确认 DeltaNet 的快路径到底有没有生效。"""
    import importlib.util as u
    rep = {"causal_conv1d": bool(u.find_spec("causal_conv1d")),
           "fla": bool(u.find_spec("fla"))}
    names = []
    for n, m in model.named_modules():
        t = type(m).__name__
        if any(k in t.lower() for k in ("deltanet", "linearattention", "gatedlinear")):
            names.append(t)
    rep["linear_attn_module_count"] = len(names)
    rep["linear_attn_module_kinds"] = sorted({len(x) for x in names})  # 只报长度，不报类名
    rep["attn_impl"] = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/QW3.5-2B")
    ap.add_argument("--entry", default="QW35_2B")
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--prompts", default="data/prompts/prompts_100k.jsonl")
    ap.add_argument("--n-prompt-variants", type=int, default=100_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 条记录（0 = 全部）")
    ap.add_argument("--val-n", type=int, default=512)
    ap.add_argument("--token-budget", type=int, default=8192,
                    help="每个 micro-batch 的 padded token 上限。logits 峰值 = "
                         "token_budget × vocab × 4 字节，所以这个数直接决定会不会 OOM")
    ap.add_argument("--seq-per-step", type=int, default=64,
                    help="累积到这么多条序列就做一次优化步（取代固定 accum）")
    ap.add_argument("--micro-bs", type=int, default=0, help="已弃用，被 --token-budget 取代")
    ap.add_argument("--accum", type=int, default=0, help="已弃用，被 --seq-per-step 取代")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--steps", type=int, default=0, help="0 = 按 --epochs")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--time-budget-sec", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true", help="只跑几步验证链路")
    a = ap.parse_args()

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from load_qw35 import alias_saved_dir, load_model, load_tokenizer
    import render_sft as R

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)

    log(f"world={world} max_len={a.max_len} token_budget={a.token_budget} "
        f"seq_per_step={a.seq_per_step} 有效 batch={a.seq_per_step * world} 条", rank)

    tok = load_tokenizer(a.model, a.entry)
    model = load_model(a.model, a.entry, dtype=torch.bfloat16)
    model.to(dev)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if rank == 0:
        log("kernel 实况: " + json.dumps(kernel_report(model), ensure_ascii=False))
        n_par = sum(p.numel() for p in model.parameters())
        log(f"参数 {n_par/1e9:.2f}B（含 vision；我们只训文本通路用到的部分）")

    # ---- 数据 ----
    prompts = R.load_prompts(a.prompts, limit=a.n_prompt_variants)
    all_files = expand(a.data)
    if not all_files:
        log("FATAL: --data 没匹配到文件", rank)
        return 2
    # val 固定取第一个文件的前 val_n 条，**所有 rank 一致**，且从训练集中剔除，
    # 这样 val loss 跨 rank、跨 step 可比。
    val = load_records(all_files[:1], a.val_n)[:a.val_n]
    train_files = all_files[1:] if len(all_files) > 1 else all_files
    mine = train_files[rank::world] if world > 1 else train_files
    train = load_records(mine, a.limit)
    log(f"文件 {len(all_files)} 个（val 取 1 个，训练 {len(train_files)} 个；"
        f"本 rank {len(mine)} 个）", rank)
    log(f"本 rank train {len(train)} 条 / val {len(val)} 条（val 全 rank 相同）", rank)
    if len(train) < 32 or len(val) < 4:
        log("FATAL: 记录太少，没法训练", rank)
        return 2
    rng = random.Random(a.seed)

    def build(rec):
        msgs = R.to_messages(rec, prompts[rec.get("prompt_variant_id", 0) % len(prompts)])
        ids, labels, info = R.encode_manual(tok, msgs, a.max_len)
        return ids, labels, info

    def batches(data, token_budget, shuffle=True, shard=False):
        """长度分桶 + **按 token 预算**成批。

        为什么不是固定 micro_bs（实测，作业 53497356 OOM）：
          词表 248,320 很大，交叉熵的 fp32 logits 是 `batch × seq × vocab × 4 字节`。
          `micro_bs 4 × max_len 8192` 就是 **30.3 GB**，正好等于报错里那个数字
          （178 GB 的卡上仍然炸，因为还要叠模型 4.4 GB + AdamW 17.7 GB + 激活）。
          长度分桶本身会把几条最长的样本凑成一批，于是必然撞上这个上限。
        按 token 预算成批，logits 的峰值被预算钉死（8192 × 248320 × 4 = 8.1 GB），
        与单条样本多长无关；短样本自然一批装 8–16 条，长样本一批 1 条。

        shard 默认 False：训练数据已经**按文件**切给各 rank 了，这里再按下标切会
        把每个 rank 的数据又砍掉 1/world。val 本来就是全 rank 共享的同一份。
        """
        idx = list(range(len(data)))
        if shuffle:
            rng.shuffle(idx)
        if shard and ddp:
            idx = idx[rank::world]
        buf = []

        def flush(items):
            items.sort(key=lambda x: len(x[0]))
            cur = []
            for it in items:
                cand_max = max([len(it[0])] + [len(x[0]) for x in cur])
                if cur and (len(cur) + 1) * cand_max > token_budget:
                    yield cur
                    cur = []
                cur.append(it)
            if cur:
                yield cur

        for i in idx:
            ids, labels, info = build(data[i])
            if info["n_loss"] == 0:
                continue
            buf.append((ids, labels))
            if len(buf) >= 256:
                yield from flush(buf)
                buf = []
        if buf:
            yield from flush(buf)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def collate(group):
        L = max(len(x[0]) for x in group)
        ii = torch.full((len(group), L), pad_id, dtype=torch.long)
        ll = torch.full((len(group), L), -100, dtype=torch.long)
        am = torch.zeros((len(group), L), dtype=torch.long)
        for r, (ids, labels) in enumerate(group):
            ii[r, :len(ids)] = torch.tensor(ids)
            ll[r, :len(labels)] = torch.tensor(labels)
            am[r, :len(ids)] = 1
        return ii.to(dev), ll.to(dev), am.to(dev)

    net = DDP(model, device_ids=[local_rank]) if ddp else model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)

    # train 已经是**本 rank** 的条数，所以这里不再乘 world
    est_steps = a.steps or max(1, int(a.epochs * len(train) / a.seq_per_step))
    log(f"计划 {est_steps} 个优化步", rank)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        prog = (s - a.warmup) / max(1, est_steps - a.warmup)
        return 0.1 * a.lr + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, ntok = 0.0, 0
        for g in batches(val, a.token_budget, shuffle=False, shard=False):
            ii, ll, am = collate(g)
            out = model(input_ids=ii, attention_mask=am, labels=ll)
            n = int((ll != -100).sum())
            tot += float(out.loss) * n
            ntok += n
        model.train()
        return tot / max(1, ntok)

    os.makedirs(a.out, exist_ok=True)
    hist_path = os.path.join(a.out, "train_log.jsonl")
    t0 = time.perf_counter()
    t_win = [t0]
    step, micro, run_loss, run_tok = 0, 0, 0.0, 0
    stop = False
    model.train()
    opt.zero_grad(set_to_none=True)

    seq_in_step, tok_in_step, loss_sum_step = 0, 0, 0.0
    n_oom, n_skipped_seq = 0, 0
    params = [p for p in model.parameters() if p.requires_grad]

    for ep in range(math.ceil(a.epochs)):
        if stop:
            break
        for g in batches(train, a.token_budget):
            ii, ll, am = collate(g)
            ntok = int((ll != -100).sum())
            if ntok == 0:
                continue
            # 梯度按 token 加权：micro-batch 的大小是变的（token 预算决定），
            # 所以不能除以固定的 accum —— 那会让长样本的权重偏低。
            # 这里先乘上本批的 loss token 数，最后统一除以这一步的总 token 数。
            try:
                out = net(input_ids=ii, attention_mask=am, labels=ll)
                (out.loss * ntok).backward()
                loss_sum_step += out.loss.detach().item() * ntok
            except torch.OutOfMemoryError:
                # 单个 micro-batch 爆显存不该毁掉整个 70 分钟的训练：跳过并记账。
                n_oom += 1
                n_skipped_seq += len(g)
                opt.zero_grad(set_to_none=True)
                seq_in_step, tok_in_step, loss_sum_step = 0, 0, 0.0
                del ii, ll, am
                torch.cuda.empty_cache()
                continue
            tok_in_step += ntok
            seq_in_step += len(g)
            micro += 1
            if seq_in_step < a.seq_per_step:
                continue
            run_loss += loss_sum_step / max(1, tok_in_step)
            run_tok += tok_in_step
            for p in params:                      # 把按 token 加权的梯度归一化
                if p.grad is not None:
                    p.grad.div_(max(1, tok_in_step))
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            seq_in_step, tok_in_step, loss_sum_step = 0, 0, 0.0

            if step % a.log_every == 0:
                now = time.perf_counter()
                el = now - t0
                win = now - t_win[0]           # 只算**本窗口**的吞吐，不含模型加载和首步编译
                rec = {"step": step, "loss": round(run_loss / a.log_every, 4),
                       "n_oom": n_oom,
                       "lr": round(lr_at(step), 8),
                       "loss_tok_per_s": round(run_tok / max(1e-9, win), 1),
                       "elapsed_s": round(el, 1)}
                t_win[0] = now
                log(json.dumps(rec), rank)
                if rank == 0:
                    with open(hist_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                run_loss, run_tok = 0.0, 0
            if a.val_every and step % a.val_every == 0:
                vl = evaluate()
                log(f"=== val loss @step {step}: {vl:.4f} ===", rank)
                if rank == 0:
                    with open(hist_path, "a") as fh:
                        fh.write(json.dumps({"step": step, "val_loss": round(vl, 4)}) + "\n")
            if rank == 0 and a.save_every and step % a.save_every == 0:
                d = os.path.join(a.out, f"ckpt_{step}")
                (model.module if ddp else model).save_pretrained(d, safe_serialization=True)
                tok.save_pretrained(d)
                ch = alias_saved_dir(d, a.entry)
                log(f"存了 {d}；重新别名化 {ch}", rank)
            if a.smoke and step >= 6:
                stop = True
                break
            if a.time_budget_sec and (time.perf_counter() - t0) > a.time_budget_sec:
                log("到时间预算，收尾", rank)
                stop = True
                break
            if a.steps and step >= a.steps:
                stop = True
                break

    vl = evaluate()
    log(f"最终 val loss: {vl:.4f}（{step} 步，{(time.perf_counter()-t0)/60:.1f} 分钟，"
        f"跳过的 OOM micro-batch {n_oom} 个 / {n_skipped_seq} 条）", rank)
    if rank == 0:
        d = os.path.join(a.out, "final")
        (model.module if ddp else model).save_pretrained(d, safe_serialization=True)
        tok.save_pretrained(d)
        ch = alias_saved_dir(d, a.entry)
        log(f"存了 {d}；重新别名化 {ch}", rank)
        with open(hist_path, "a") as fh:
            fh.write(json.dumps({"final_val_loss": round(vl, 4), "steps": step,
                                  "oom_microbatches": n_oom,
                                  "oom_skipped_seqs": n_skipped_seq}) + "\n")
    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
