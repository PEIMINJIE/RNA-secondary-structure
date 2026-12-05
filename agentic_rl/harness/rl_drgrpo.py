"""Dr.GRPO + DAPO，多轮 agentic rollout，单卡（要求 ① 不做 SFT、④ 不用原版 GRPO）。

起点就是 post-trained 骨干本身 —— 要求 ① 规定不做 SFT，所以这里**没有**
任何加载 SFT checkpoint 的路径，`--model` 只接骨干目录。

## 四项修正都做成了开关，默认值 = Dr.GRPO+DAPO，关掉就退回原版 GRPO

| 开关 | 默认 | 原版 GRPO | 依据 |
|---|---|---|---|
| `--adv-std` | 关 | 开（A/=std） | handoff §6.1 修正① |
| `--norm` | `const` | `seq-mean` | §6.1 修正②（常数 normalizer，去长度偏置）|
| `--clip-high` | 0.28 | =clip_low | DAPO Clip-Higher |
| `--dynamic-sampling` | 开 | 关 | DAPO Dynamic Sampling |
| `--kl-coef` | 0.0 | >0 | DAPO 去掉 KL 项 |

所以「Dr.GRPO 比原版 GRPO 好在哪」是同一份代码翻两个开关的消融，
不是两套实现对比 —— 这条在审稿里是必问的。

## 🚨 三个口径上的坑，都在这里显式处理

**(a) reward 用的折叠不是策略花的折叠。**
逐轮 reward 要 `log p_t`，但模型未必去调 `ensemble`。环境侧自己算 p
（特权信息，RL 里 reward 用特权信息是标准做法），这部分折叠记在
`reward_folds`，**不进** episode 的 `mfe_equiv_charged`。
公布的「同等折叠预算」主轴只算策略自己的花费；我们训练侧的开销另行报告。
把两者混在一起，会让我们的方法看起来比实际贵几倍。

**(b) 常数 normalizer 必须真是常数。**
verl 的 `token-mean` 是「按本 batch 的总 token 数归一」，batch 之间会变；
Dr.GRPO 要的是固定常数（这里 = `max_response_length`）。两者都留着，
默认用 `const`，因为 §6.1 修正② 的原话是「常数 normalizer」。

**(c) ratio 在纯 on-policy 单次更新下恒等于 1，裁剪是空操作。**
所以 old_logp 单独算一次、`--ppo-epochs`/mini-batch 切分照 PPO 做，
否则 Clip-Higher 这一项写了也没生效，日志里 `clip_frac` 永远 0 ——
那就只是「看起来实现了 DAPO」。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402
import agent_loop  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_P_MIN = math.log(T.P_MIN)


# --------------------------------------------------------------------- reward
_SEED_POT: dict = {}        # target -> (log p_seed, ned_seed)，按靶标缓存


def _seed_potential(target: str, seed: str, md, counter) -> tuple[float, float]:
    """脚手架序列自己的势能。按靶标缓存，避免每条 rollout 重算。"""
    import RNA
    if target in _SEED_POT:
        return _SEED_POT[target]
    fc = RNA.fold_compound(seed, md)
    fc.pf()
    counter["reward_folds"] += 1
    p = fc.pr_structure(target)
    lp = max(LOG_P_MIN, math.log(p)) if p and p > 0 else LOG_P_MIN
    try:
        nd = fc.ensemble_defect(target)
        if not (0.0 <= nd <= 1.0):
            nd = 1.0
    except Exception:
        nd = 1.0
    _SEED_POT[target] = (lp, nd)
    return _SEED_POT[target]


def episode_reward(e, args, md, counter) -> dict:
    """§6.4：telescoping Δlog p + 终局项 − λ·C_T − β·malformed。

    环境侧对**每一轮出现的候选序列**自己算 p / ned（见模块 docstring (a)）。

    🚨 **基线势能必须是脚手架自己的势能，不是 p_min**（2026-12-04 实测逼出来的）。
       从 log(1e-20) ≈ -46.05 起算时，R ≈ log p_final + 46.05，于是「把 prompt 里
       给的那条起始序列原样吐出来」白拿约 +29 分，而且不调工具（λ·C_T = 0）、
       不出非法序列（β·malformed = 0）—— 这是一个**退化最优**，任何探索都只会
       降低 p。实测后果（作业 54169441，原版 GRPO 40 步）：
           eval@step30  R=+26.4  抄seed=21/24
           eval@step40  R=+30.9  抄seed=24/24   每步墙钟 38s → 4.7s
       也就是说策略完全停止调用工具、塌缩成复述。而「R 从 +3.5 涨到 +30」
       这条看起来很健康的学习曲线，涨的正是「学会抄」。
       改成以脚手架势能为起点后：抄 = 得 0 分，只有**改进**才有分。
       这仍然是严格的 potential-based shaping（只换了 Φ 的零点），不引入偏差。
    """
    import RNA

    cands = []            # 每轮第一次出现的候选（没有就继承上一轮）
    for turn in e.turns:
        seq = None
        for nm, args_ in turn.get("_calls", []):
            for k in ("sequence", "sequences"):
                v = args_.get(k)
                if v:
                    s = T.despace(str(v).splitlines()[0]).upper().replace("T", "U")
                    if len(s) == len(e.target) and set(s) <= T.ALPHABET:
                        seq = s
                        break
            if seq:
                break
        if seq is None and turn.get("final_seq"):
            s = turn["final_seq"]
            if len(s) == len(e.target) and set(s) <= T.ALPHABET:
                seq = s
        cands.append(seq)

    # 势能零点：脚手架自己的势能（新口径）或 p_min（旧口径）。
    # 🚨 **必须先算出零点，再用它当「上一轮」的初值**。
    #    没有新候选的轮次要继承上一轮；而第 0 轮如果也没有候选（比如只调了
    #    免费的 pair_table），它继承的就是这个零点。
    #    第一版把这种情况写成回落到 LOG_P_MIN —— 在旧口径下恰好等于零点所以无害，
    #    但在新口径下会变成 d_lp = log(1e-20) − log p_seed，一个巨大的负奖励，
    #    等于教模型「不要用免费的诊断工具」。方向和早先那个坑相反，根因相同。
    if args.baseline_potential == "seed" and getattr(e, "seed", None):
        base_lp, base_nd = _seed_potential(e.target, e.seed, md, counter)
    else:
        base_lp, base_nd = LOG_P_MIN, 1.0

    logp, ned = [], []
    for s in cands:
        if s is None:
            logp.append(logp[-1] if logp else base_lp)
            ned.append(ned[-1] if ned else base_nd)
            continue
        fc = RNA.fold_compound(s, md)
        fc.pf()
        counter["reward_folds"] += 1
        p = fc.pr_structure(e.target)
        logp.append(max(LOG_P_MIN, math.log(p)) if p and p > 0 else LOG_P_MIN)
        try:
            ned.append(fc.ensemble_defect(e.target))
        except Exception:
            ned.append(1.0)

    w = args.logp_weight
    r_turns = []
    prev_lp, prev_nd = base_lp, base_nd
    for lp, nd in zip(logp, ned):
        d_lp = min(lp, 0.0) - min(prev_lp, 0.0)
        d_nd = -(nd - prev_nd) * args.ned_scale
        r_turns.append(w * d_lp + (1.0 - w) * d_nd)
        prev_lp, prev_nd = lp, nd

    # 🚨 §6.4 的第二个退化最优：**不作为**。
    #    一轮都不给候选 → logp 全程停在零点 → Σd_lp = 0 → R = 0 − λ·0 − β·0 = 0。
    #    而失败的尝试（长度不对的序列喂给工具）要吃 β·n_malformed < 0。
    #    于是「什么都不交」稳拿 0 分、优于探索。
    #    实测（作业 54181105，scaffold=pairs）：10 步内 charged=0.00、
    #    24 条 eval 里只有 1 条给出候选、logp 精确停在 log(1e-20) 的地板。
    #    这正是 §6.4 在 λ 扫描那段担心过的「策略学会不作为」，
    #    但根因不是 λ 的大小 —— 是零点让不作为恰好等于 0。
    #    修法：对**没给出任何候选的轮次**收一笔固定代价，让不作为严格劣于
    #    任何合法尝试。idle_cost=0 可复现本次塌缩。
    n_idle = sum(1 for c in cands if c is None)
    r_shape = sum(r_turns)
    c_idle = args.idle_cost * n_idle
    R = r_shape - c_idle
    solved = e.solved_at is not None
    if solved:
        R += args.alpha_mfe
    # §6.4 里还有一项 α_umfe·1[uMFE 命中]。**这里刻意不加**：uMFE 要用 subopt(δ=0)
    # 判，而它的代价与共最优结构数成正比 —— verify.py 的注释记过，poly-GC 这类
    # 差设计的共最优结构数是天文量级，会把判定挂死（3270 条里有若干条 20 分钟出不来）。
    # RL 早期的 rollout 产出的正是这类差设计，所以把它放进 reward 回路等于给训练
    # 装一个随机挂死点。uMFE 只在**事后评测**里算（带超时），不进 reward。
    c_budget = args.lam * e.sess.charged
    c_mal = args.beta * e.sess.n_malformed
    c_long = args.overlong_pen if getattr(e, "truncated", False) else 0.0
    R -= c_budget
    R -= c_mal
    R -= c_long          # DAPO Overlong Shaping：软惩罚，不给硬 0
    return {"R": R, "r_turns": r_turns, "logp": logp, "ned": ned,
            "solved": solved, "charged": e.sess.charged,
            "n_malformed": e.sess.n_malformed,
            "baseline_logp": base_lp, "n_idle": n_idle,
            # 🚨 逐项分解：reward 有 5 项，哪一项在主导**必须由日志回答**，不靠推理。
            #    2026-12-04 一天里有四次「局部论证合理、全局地形相反」的误判，
            #    根源都是在没有分解的情况下猜是哪一项造成的塌缩。
            "term_shaping": r_shape,        # Σ telescoping（唯一的正项来源）
            "term_bonus": (args.alpha_mfe if solved else 0.0),
            "cost_idle": c_idle,            # idle_cost × 空转轮数
            "cost_budget": c_budget,        # λ × 策略自己花的折叠
            "cost_malformed": c_mal,        # β × 非法次数
            "cost_overlong": c_long,        # 截断的软惩罚
            "gave_candidate": any(c is not None for c in cands),
            "final_logp": (logp[-1] if logp else LOG_P_MIN)}


# ------------------------------------------------------------- 训练样本的拼装
def build_examples(e, tok, max_len):
    """一条 episode → 训练样本。prefix_ok 时是一条线性序列，否则逐轮拆开。

    绝不默认 prefix_ok；template_check.py 实测过，这里再逐条校验一次。
    """
    if not e.trace:
        return []
    pc = e.prefix_check(tok)
    if pc["prefix_ok"]:
        ids, mask = [], []
        full = []
        for k, t in enumerate(e.trace):
            p, g = t["prompt_ids"], t["gen_ids"]
            if k == 0:
                ids = list(p)
                mask = [0] * len(p)
            else:
                ids += list(p[len(full):])
                mask += [0] * (len(p) - len(full))
            ids += list(g)
            mask += [1] * len(g)
            full = list(p) + list(g)
        if len(ids) > max_len:
            ids, mask = ids[:max_len], mask[:max_len]
        return [{"ids": ids, "mask": mask, "linear": True}]
    out = []
    for t in e.trace:
        ids = list(t["prompt_ids"]) + list(t["gen_ids"])
        mask = [0] * len(t["prompt_ids"]) + [1] * len(t["gen_ids"])
        if len(ids) > max_len:
            ids, mask = ids[:max_len], mask[:max_len]
        if any(mask):
            out.append({"ids": ids, "mask": mask, "linear": False})
    return out


def logprobs_of(model, ids, mask, pad_id, micro, device, grad=False):
    """返回 [(logp_tensor, mask_tensor)]，与输入 example 一一对应。"""
    import torch
    outs = []
    for s in range(0, len(ids), micro):
        bi, bm = ids[s:s + micro], mask[s:s + micro]
        L = max(len(x) for x in bi)
        inp = torch.full((len(bi), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(bi), L), dtype=torch.long)
        msk = torch.zeros((len(bi), L), dtype=torch.float)
        for j, (x, m) in enumerate(zip(bi, bm)):
            inp[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
            msk[j, :len(m)] = torch.tensor(m, dtype=torch.float)
        inp, att, msk = inp.to(device), att.to(device), msk.to(device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=inp, attention_mask=att).logits[:, :-1]
            tgt = inp[:, 1:]
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            outs.append((tok_lp, msk[:, 1:]))
        if not grad:
            del logits, lp
    return outs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/QW3.5-2B")
    ap.add_argument("--entry", default="QW35_2B")
    ap.add_argument("--targets", default="data/rl_pool/train.jsonl")
    ap.add_argument("--dev", default="data/rl_pool/dev.jsonl")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=8, help="每靶标采几条（§6.2 的 rollout.n）")
    ap.add_argument("--targets-per-step", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-struct-len", type=int, default=90)
    ap.add_argument("--rollout-batch", type=int, default=8)
    ap.add_argument("--scaffold", default="seed", choices=["none", "pairs", "seed"],
                    help="默认 seed。实测（作业 54160182）scaffold=none 时模型产出 "
                         "0 条配对合法的序列 → 组内 reward 全同 → Dynamic Sampling "
                         "把每个组都丢掉，RL 没有信号。")
    # --- 算法开关
    ap.add_argument("--adv-std", action="store_true", help="开 = 原版 GRPO（A 除组内 std）")
    ap.add_argument("--norm", default="const", choices=["const", "token-mean", "seq-mean"])
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--no-dynamic-sampling", action="store_true")
    ap.add_argument("--max-gen-batches", type=int, default=4)
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--mini-batch", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=1)
    # --- reward
    ap.add_argument("--alpha-mfe", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--overlong-pen", type=float, default=1.0)
    ap.add_argument("--baseline-potential", default="seed", choices=["pmin", "seed"],
                    help="telescoping 的势能零点。seed（默认）= 脚手架自己的势能，"
                         "抄脚手架得 0 分；pmin = log(1e-20)，实测会导致策略塌缩成"
                         "复述脚手架（作业 54169441：末期 24/24 逐字节抄、墙钟 38s→4.7s）。"
                         "⚠️ scaffold=pairs/none 时 prompt 里没有序列、也就没有脚手架势能，"
                         "本项自动退回 pmin —— 于是 R 的零点不同，**不同 scaffold 之间的 R "
                         "不可直接比较**。eval 行里打印的「基线 logp」就是当前零点，看那个。")
    ap.add_argument("--idle-cost", type=float, default=0.25,
                    help="对「这一轮没给出任何候选序列」收的固定代价。"
                         "0 = 复现 2026-12-04 的「不作为」塌缩（作业 54181105："
                         "10 步内 charged=0、24 条 eval 只有 1 条给候选、logp 停在地板）。"
                         "默认 0.25：比 β·1=0.5 的单次非法惩罚小，所以"
                         "「试一下但写错」仍优于「不试」，而「不试」严格劣于「写对」。")
    ap.add_argument("--logp-weight", type=float, default=1.0,
                    help="telescoping 里 Δlog p 的权重 w；(1-w) 给 -ΔNED。"
                         "⚠️ 默认 1.0 = **纯 log p**，于是 §6.4「早期阶段的辅助信号」"
                         "那一路从未被启用 —— 2026-12-04 的全部跑都是这个口径，"
                         "而实测表明 2B 在 pairs 条件下能产出的序列 p 几乎全在 "
                         "1e-20 地板以下 → shaping 恒为 0 → 奖励在策略真正活动的"
                         "区域里完全平坦、没有梯度。用 --logp-ramp 启用 §6.4 的斜坡。")
    ap.add_argument("--logp-ramp", type=float, default=0.0,
                    help="§6.4：w 从 0 线性升到 1，在前这么大比例的训练步内升完。"
                         "0 = 不用斜坡（保持 --logp-weight 不变）。"
                         "§6.4 原话：『训练前 ~20% 用 -(ned_{t+1}-ned_t)·scale，"
                         "之后切到 log p；或者 w 从 0 线性升到 1』。"
                         "设 0.2 即照它的建议。NED 需要 compute_bpp=1，reward 侧已是。")
    ap.add_argument("--ned-scale", type=float, default=10.0)
    # --- 优化
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--time-budget-sec", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="每 N 步在**固定** dev 集上评一次。0 = 不评。"
                         "没有它，日志里的 R 步间差异里混着「这一步抽到哪几道题」。")
    ap.add_argument("--eval-n", type=int, default=8, help="固定评测集的靶标条数")
    ap.add_argument("--eval-samples", type=int, default=2, help="每个评测靶标采几条")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="开梯度检查点（9B 才需要；2B 在 183G 卡上不必，开了只是变慢）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    # KL 项在 DAPO 配方里是去掉的，本实现也**没有**保留参考策略，
    # 所以给了非零 kl_coef 必须报错，不能静默忽略 —— 否则日志会显示
    # 「kl_coef=0.1」而实际一点 KL 都没算。
    if a.kl_coef:
        print(f"❌ --kl-coef={a.kl_coef}：本实现按 DAPO 去掉了 KL 项，也没有留参考策略，"
              f"所以这个值无法生效。要用 KL 就得先加一份 frozen ref policy。")
        return 2

    import torch
    import rnaenv
    import load_qw35
    rnaenv.pin_env()
    md = rnaenv.model_details()
    # 🚨 reward 侧**必须** compute_bpp=1。实测（作业 54160837，ViennaRNA 2.8.0）：
    #    bpp=0 时 ensemble_defect 在 L=30/60/100/150 上一律返回 **-1.0** ——
    #    不抛异常、不报错，就是个越界值。而 §6.4 的早期阶段 reward 正是靠 NED
    #    （p 下溢到 1e-42 这种量级时只有它还有区分度），NED 恒为 -1 的话
    #    那条信号是死的，训练曲线上看不出来。
    #    代价：pf 的墙钟 bpp=1 / bpp=0 = 1.39x(L=30) ~ 1.86x(L=100)。
    #    但 reward 侧的折叠**不计入**策略的公布预算（见模块 docstring (a)），
    #    所以这里只影响我们自己的训练成本，不影响「同等折叠预算」那条主轴。
    #    工具侧仍用 bpp=0 以匹配 §1 的 0.854 价格（实测 pf/mfe = 0.906 @L=100）。
    md.compute_bpp = 1

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)

    pool = [json.loads(l) for l in open(os.path.join(ROOT, a.targets))]
    pool = [r for r in pool if a.min_len <= r["length"] <= a.max_struct_len]
    print(f"[rl] 训练池 {len(pool)} 条（长度 {a.min_len}–{a.max_struct_len}）")

    mp = os.path.join(ROOT, a.model)
    tok = load_qw35.load_tokenizer(mp, entry=a.entry)
    model = load_qw35.load_model(mp, entry=a.entry, dtype=torch.bfloat16, device_map=None)
    model = model.to("cuda")
    # 🚨 梯度检查点和 KV cache 是互斥的：开了检查点还留 use_cache=True，
    #    transformers 会在每次训练前向里打一次警告并强行关掉，而 rollout 的
    #    generate 又必须有 cache。所以做成开关 + 两段切换，不要一刀切。
    #    2B（bf16 权重 4.4 GiB + AdamW 两份状态 ~17.7 GiB）在 183 GiB 的卡上
    #    根本不需要检查点，默认关掉能省掉重算的开销。
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # 冻住的视觉塔不进 optimizer（AdamW 的两份状态是参数量的 8 倍）
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    print(f"[rl] 模型就位；显存 {torch.cuda.memory_allocated()/2**30:.1f} GiB；"
          f"可训练 {n_train/1e9:.2f}B / 共 {n_all/1e9:.2f}B"
          f"（冻住 {(n_all-n_train)/1e9:.2f}B = 视觉塔）；"
          f"grad_ckpt={a.grad_ckpt}")

    out = a.out or f"runs/drgrpo_{os.environ.get('SLURM_JOB_ID','manual')}"
    od = os.path.join(ROOT, out)
    os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, "train_log.jsonl"), "w")
    counter = {"reward_folds": 0}
    t_start = time.perf_counter()

    # ---- 固定 dev 集的周期评测
    devpool = []
    if a.eval_every and a.eval_n:
        devpool = [json.loads(l) for l in open(os.path.join(ROOT, a.dev))]
        devpool = [r for r in devpool
                   if a.min_len <= r["length"] <= a.max_struct_len][:a.eval_n]
        print(f"[rl] 固定评测集 {len(devpool)} 条（每 {a.eval_every} 步一次）")

    def evaluate(tag):
        """🚨 为什么必须有这个：训练循环**每步重新抽**靶标，所以日志里 `R=` 的
        步间差异里混着「这一步抽到哪几道题」。靶标难度的方差远大于 8–20 步里
        策略的变化量，拿那条曲线说「学会了」是不成立的。
        这里在**同一批** dev 靶标上、用同一个采样温度测，步间才可比。
        """
        if not devpool:
            return None
        model.eval()
        model.config.use_cache = True
        eps = agent_loop.rollout(
            model, tok, [r["target_structure"] for r in devpool],
            n_per_target=a.eval_samples, max_turns=a.max_turns, budget=a.budget,
            max_new_tokens=a.max_new_tokens, temperature=1.0, do_sample=True,
            batch_size=a.rollout_batch, scaffold=a.scaffold, log=lambda *x: None)
        for e in eps:
            for t_, m_ in zip(e.turns, [m for m in e.messages if m["role"] == "assistant"]):
                t_["_calls"] = [(c["name"], c["arguments"])
                                for c in T.parse_tool_calls(m_["content"])]
            e.truncated = any(len(t["gen_ids"]) >= a.max_new_tokens for t in e.trace)
        rs = [episode_reward(e, a, md, counter) for e in eps]
        # 🚨 生成长度必须单独记。2026-12-04 观察到 空转轮 3.58→2.88、charged→0、
        #    输出整体变短，提示塌缩可能是**长度塌缩**而非语义塌缩：
        #    早期大多数 rollout 的 advantage 为负，更新压低它们包含的所有 token，
        #    而这些 rollout 几乎都是长篇啰嗦 → 策略整体变短，
        #    而「写出一条 30–70 nt 的序列」恰好是长输出，被连带压掉。
        #    这两种解释对协议方的含义完全不同（一个是 reward 问题，一个是优化问题），
        #    所以必须用数据分开，而不是靠推理。
        for e, x in zip(eps, rs):
            x["gen_tokens"] = sum(len(t["gen_ids"]) for t in e.trace)
            x["gen_turns"] = len(e.trace)
            # 🚨 熵塌缩指标。2026-12-04 实测：5 步内生成长度腰斩（1153→579 tok）、
            #    候选归零、组内方差归零、R 区间收成单点 —— 四件同时发生，
            #    更像策略整体收敛到又短又确定的分布（熵塌缩），
            #    而不是「学会了不尝试」。而 DAPO 本该防这个的 Clip-Higher 在我们这里
            #    几乎没生效（clip_frac 0.001~0.017，ratio 贴近 1），
            #    §6.2 又规定 entropy_coeff=0.0 —— 没有任何反熵塌缩的力。
            #    不记这个指标就无法把「熵塌缩」和「学会不尝试」分开。
            x["first_turn_ids"] = tuple(e.trace[0]["gen_ids"][:64]) if e.trace else ()
        # 是不是在抄 prompt 里给它的 seed —— 这条必须跟着一起报。
        # 🚨 scaffold=pairs/none 时 prompt 里没有序列，e.seed 是 None，
        #    这个计数**在构造上恒为 0** —— 必须报成 n/a 而不是 0/N，
        #    否则「抄seed=0/4」会被误读成「它不抄了」（那是个好消息的形状），
        #    而真相是这个指标在该条件下无定义。
        has_seed = any(getattr(e, "seed", None) for e in eps)
        echo = (sum(1 for e in eps if e.first_seq and e.seed and e.first_seq == e.seed)
                if has_seed else None)
        have = sum(1 for e in eps if e.first_seq)
        row = {"eval_at": tag, "n": len(eps),
               "R_mean": sum(x["R"] for x in rs) / len(rs),
               "R_min": min(x["R"] for x in rs), "R_max": max(x["R"] for x in rs),
               "solved": sum(1 for x in rs if x["solved"]),
               "malformed_mean": sum(x["n_malformed"] for x in rs) / len(rs),
               "charged_mean": sum(x["charged"] for x in rs) / len(rs),
               "echo_seed": echo, "n_first_seq": have,
               "baseline_potential": a.baseline_potential,
               "idle_cost": a.idle_cost, "logp_weight": a.logp_weight,
               "idle_turns_mean": sum(x["n_idle"] for x in rs) / len(rs),
               **{k: sum(x[k] for x in rs) / len(rs) for k in
                  ("term_shaping", "term_bonus", "cost_idle", "cost_budget",
                   "cost_malformed", "cost_overlong")},
               "n_gave": sum(1 for x in rs if x["gave_candidate"]),
               "gen_tokens_mean": sum(x["gen_tokens"] for x in rs) / len(rs),
               "gen_tokens_per_turn": (sum(x["gen_tokens"] for x in rs)
                                       / max(1, sum(x["gen_turns"] for x in rs))),
               # 给出候选的 vs 没给的，生成长度分别是多少 ——
               # 若「给候选」那组明显更长，则压制它等于压制长输出
               "gen_tok_gave": (sum(x["gen_tokens"] for x in rs if x["gave_candidate"])
                                / max(1, sum(1 for x in rs if x["gave_candidate"]))),
               "gen_tok_idle": (sum(x["gen_tokens"] for x in rs if not x["gave_candidate"])
                                / max(1, sum(1 for x in rs if not x["gave_candidate"]))),
               # 不同的首轮输出占比：1.0 = 每条都不同，1/n = 全部相同（完全确定）
               "distinct_frac": len({x["first_turn_ids"] for x in rs}) / max(1, len(rs)),
               # 给出候选 vs 没给出候选 两组的 R 均值 —— 直接回答「尝试值不值」
               "R_gave": (sum(x["R"] for x in rs if x["gave_candidate"])
                          / max(1, sum(1 for x in rs if x["gave_candidate"]))),
               "R_idle": (sum(x["R"] for x in rs if not x["gave_candidate"])
                          / max(1, sum(1 for x in rs if not x["gave_candidate"]))),
               "baseline_logp_mean": sum(x["baseline_logp"] for x in rs) / len(rs),
               "final_logp_mean": sum(x["final_logp"] for x in rs) / len(rs)}
        logf.write(json.dumps({"eval": row}) + "\n")
        logf.flush()
        print(f"[eval@{tag}] w={row['logp_weight']:.2f} 固定 {row['n']} 条: R={row['R_mean']:+8.3f} "
              f"[{row['R_min']:+.2f},{row['R_max']:+.2f}]  solved={row['solved']}  "
              f"malformed={row['malformed_mean']:.2f}  "
              f"抄seed={(str(echo) + '/' + str(have)) if echo is not None else 'n/a(无脚手架序列)'}"
              f"  给出候选={have}/{row['n']}  空转轮={row['idle_turns_mean']:.2f}"
              f"  logp={row['final_logp_mean']:+.2f}"
              f"\n              分解: shaping={row['term_shaping']:+.3f} "
              f"bonus={row['term_bonus']:+.3f} -idle={row['cost_idle']:.3f} "
              f"-budget={row['cost_budget']:.3f} -malformed={row['cost_malformed']:.3f} "
              f"-overlong={row['cost_overlong']:.3f}"
              f"\n              尝试值不值: 给了候选的 R={row['R_gave']:+.3f} "
              f"（n={row['n_gave']}） vs 没给的 R={row['R_idle']:+.3f} "
              f"（n={row['n'] - row['n_gave']}）→ "
              f"{'尝试更优' if row['R_gave'] > row['R_idle'] else '**不尝试更优**'}"
              f"\n              生成长度: 全体 {row['gen_tokens_mean']:.0f} tok/episode "
              f"（{row['gen_tokens_per_turn']:.0f}/轮） | 给了候选的 {row['gen_tok_gave']:.0f} "
              f"vs 没给的 {row['gen_tok_idle']:.0f}"
              f"  | 首轮输出相异率 {row['distinct_frac']:.2f}"
              f"（1.0=各不相同，{1.0/max(1,row['n']):.2f}=全同）"
              f"（基线 logp={row['baseline_logp_mean']:+.2f}，口径="
              f"{a.baseline_potential}；baseline=seed 时 R>0 才算超过脚手架）")
        return row

    # 🚨 step0 评测必须用斜坡**起点**的 w，否则它和后续评测不是同一个 reward 定义。
    #    第一版把 evaluate("step0") 放在训练循环之前、w 还是默认 1.0，
    #    于是 step0 用纯 log p、step10 之后用斜坡值，两者不可比（2026-12-04 实测发现）。
    if a.logp_ramp > 0:
        a.logp_weight = 0.0
    evaluate("step0")

    w0 = a.logp_weight
    for step in range(a.steps):
        if a.logp_ramp > 0:
            # §6.4 的线性斜坡。evaluate() 也读 a.logp_weight，所以在这里改它，
            # 保证训练与评测同口径（否则评测会用另一个 reward 定义）。
            a.logp_weight = min(1.0, step / max(1e-9, a.logp_ramp * a.steps))
        if a.time_budget_sec and time.perf_counter() - t_start > a.time_budget_sec:
            print(f"[rl] 时间预算用完，停在 step {step}")
            break
        t0 = time.perf_counter()
        groups, gen_batches, dropped = [], 0, 0
        while len(groups) < a.targets_per_step and gen_batches < a.max_gen_batches:
            gen_batches += 1
            picks = [rng.choice(pool) for _ in range(a.targets_per_step)]
            model.eval()
            model.config.use_cache = True          # generate 要 KV cache
            eps = agent_loop.rollout(
                model, tok, [p["target_structure"] for p in picks],
                n_per_target=a.group_size, max_turns=a.max_turns, budget=a.budget,
                max_new_tokens=a.max_new_tokens, temperature=1.0, do_sample=True,
                batch_size=a.rollout_batch, scaffold=a.scaffold, log=lambda *x: None)
            # 把每轮的调用参数补进 turn 记录，供 reward 读（rollout 里不存，省内存）
            for e in eps:
                for t_, m_ in zip(e.turns, [m for m in e.messages if m["role"] == "assistant"]):
                    t_["_calls"] = [(c["name"], c["arguments"])
                                    for c in T.parse_tool_calls(m_["content"])]
                e.truncated = any(len(t["gen_ids"]) >= a.max_new_tokens for t in e.trace)
            by_t = {}
            for e in eps:
                by_t.setdefault(e.meta["target_idx"], []).append(e)
            for ti, grp in by_t.items():
                rs = [episode_reward(e, a, md, counter) for e in grp]
                R = [x["R"] for x in rs]
                if (not a.no_dynamic_sampling) and max(R) - min(R) < 1e-9:
                    dropped += 1            # DAPO Dynamic Sampling：组内全同 → 梯度为 0
                    continue
                groups.append({"eps": grp, "rs": rs, "target": grp[0].target})
                if len(groups) >= a.targets_per_step:
                    break

        if not groups:
            print(f"[rl] step {step}: 全部组被 Dynamic Sampling 丢掉"
                  f"（{gen_batches} 个生成 batch）→ 组内 reward 全同，策略还没有区分度。"
                  f"这不是超参问题，先回去看 run_agentic 的工具调用率。")
            logf.write(json.dumps({"step": step, "all_groups_dropped": True,
                                   "gen_batches": gen_batches}) + "\n")
            logf.flush()
            continue

        # ---------------- advantage
        exs, advs = [], []
        for g in groups:
            R = [x["R"] for x in g["rs"]]
            mu = sum(R) / len(R)
            if a.adv_std:                 # 原版 GRPO
                var = sum((r - mu) ** 2 for r in R) / max(1, len(R) - 1)
                sd = math.sqrt(var) or 1.0
                A = [(r - mu) / sd for r in R]
            else:                         # Dr.GRPO 修正①：只减均值
                A = [r - mu for r in R]
            for e, adv in zip(g["eps"], A):
                for ex in build_examples(e, tok, a.max_len):
                    exs.append(ex)
                    advs.append(adv)
        if not exs:
            print(f"[rl] step {step}: 没有可训练 token")
            continue

        ids = [x["ids"] for x in exs]
        msk = [x["mask"] for x in exs]
        model.eval()
        model.config.use_cache = False         # 训练前向不要 cache（和梯度检查点互斥）
        # old_logp **逐条**算（micro=1），这样 old_flat[k] 就是第 k 条样本，
        # 下标不会和 micro-batch 的分块对不上。
        old_flat = []
        for k in range(len(exs)):
            lp, _m = logprobs_of(model, [ids[k]], [msk[k]], pad_id, 1,
                                 model.device, grad=False)[0]
            old_flat.append(lp.detach())

        model.train()
        stats = {"loss": 0.0, "clip_frac": 0.0, "n_tok": 0, "nb": 0, "n_clip": 0}
        order = list(range(len(exs)))
        for ep in range(a.ppo_epochs):
            rng.shuffle(order)
            for s in range(0, len(order), a.mini_batch):
                sel = order[s:s + a.mini_batch]
                opt.zero_grad(set_to_none=True)
                # token-mean 的分母是本 mini-batch 的总 loss-token 数。
                # mask 不需要前向就知道，所以先算出来，不用两遍前向。
                mb_tok = sum(sum(msk[k]) for k in sel) or 1
                tot_tok, loss_acc = 0, 0.0
                for k in sel:
                    lp, m = logprobs_of(model, [ids[k]], [msk[k]], pad_id, 1,
                                        model.device, grad=True)[0]
                    o = old_flat[k][:, :lp.shape[1]]
                    ratio = torch.exp(lp - o)
                    A = advs[k]
                    un = ratio * A
                    cl = torch.clamp(ratio, 1 - a.clip_low, 1 + a.clip_high) * A
                    pg = -torch.min(un, cl) * m
                    ntok = int(m.sum().item())
                    if a.norm == "const":
                        # Dr.GRPO 修正②：常数 normalizer（与实际长度无关）
                        loss_k = pg.sum() / float(a.max_new_tokens * a.max_turns)
                        scale = 1.0 / len(sel)
                    elif a.norm == "token-mean":
                        # DAPO 的 token 级聚合：按本 batch 总 token 归一（**不**再除条数）
                        loss_k = pg.sum() / float(mb_tok)
                        scale = 1.0
                    else:
                        # 原版 GRPO：per-response 长度归一 → 引入长度偏置
                        loss_k = pg.sum() / float(max(1, ntok))
                        scale = 1.0 / len(sel)
                    (loss_k * scale).backward()
                    loss_acc += float(loss_k.detach()) * scale
                    tot_tok += ntok
                    with torch.no_grad():
                        clipped = (((ratio < 1 - a.clip_low) |
                                    (ratio > 1 + a.clip_high)).float() * m).sum()
                        stats["n_clip"] += float(clipped)
                    del lp, m, o, ratio, un, cl, pg, loss_k
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                stats["loss"] += loss_acc
                stats["n_tok"] += tot_tok
                stats["nb"] += 1

        allR = [x["R"] for g in groups for x in g["rs"]]
        solved = sum(1 for g in groups for x in g["rs"] if x["solved"])
        nep = sum(len(g["eps"]) for g in groups)
        row = {"step": step, "n_groups": len(groups), "groups_dropped": dropped,
               "gen_batches": gen_batches, "n_episodes": nep,
               "reward_mean": sum(allR) / len(allR),
               "reward_min": min(allR), "reward_max": max(allR),
               "solved": solved, "solve_rate": solved / max(1, nep),
               "charged_mean": sum(x["charged"] for g in groups for x in g["rs"]) / nep,
               "malformed_mean": sum(x["n_malformed"] for g in groups for x in g["rs"]) / nep,
               "final_logp_mean": sum(x["final_logp"] for g in groups for x in g["rs"]) / nep,
               "loss": stats["loss"] / max(1, stats["nb"]),
               "clip_frac": stats["n_clip"] / max(1, stats["n_tok"]),
               "train_tokens": stats["n_tok"], "n_examples": len(exs),
               "linear_frac": sum(1 for x in exs if x["linear"]) / len(exs),
               "reward_folds_cum": counter["reward_folds"],
               "wall_s": round(time.perf_counter() - t0, 1),
               "algo": {"adv_std": a.adv_std, "norm": a.norm,
                        "clip": [a.clip_low, a.clip_high],
                        "dynamic_sampling": not a.no_dynamic_sampling,
                        "kl_coef": a.kl_coef}}
        logf.write(json.dumps(row) + "\n")
        logf.flush()
        if a.eval_every and (step + 1) % a.eval_every == 0:
            evaluate(f"step{step+1}")
        print(f"[rl] step {step:3d}  R={row['reward_mean']:+8.3f} "
              f"[{row['reward_min']:+.2f},{row['reward_max']:+.2f}]  "
              f"solved={solved}/{nep}  loss={row['loss']:+.4f}  "
              f"clip={row['clip_frac']:.3f}  charged={row['charged_mean']:.2f}  "
              f"malformed={row['malformed_mean']:.2f}  "
              f"丢组={dropped}  {row['wall_s']}s")

    evaluate("final")
    logf.close()
    with open(os.path.join(od, "args.json"), "w") as fh:
        json.dump({**vars(a), "reward_folds": counter["reward_folds"]}, fh,
                  indent=2, ensure_ascii=False)
    print(f"[rl] 日志 → {od}/train_log.jsonl")
    print(f"[rl] 环境侧 reward 折叠累计 {counter['reward_folds']} 次"
          f"（**不**计入公布的策略预算，见模块 docstring (a)）")
    print("DONE_DRGRPO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
