# agentic 反馈流：第 1 轮 SFT 跑通了（2026-11-30）

这一包是按你写的 `handoff_rna_agentic.md` **实际跑出来的东西**，覆盖 §8 执行顺序的 ①–⑥。
在此之前这条线一行训练代码都没跑过（产出物 #3 两轮 SFT 脚本、#4 verl 配置都不存在）。

详细记录在 **`REPORT_qw35_pipeline.md`**，开头有「结论先行」，每条结论都带作业号。
本文件只讲**你最可能先想知道的六件事**、**要改 handoff 的地方**和**怎么复跑**。

---

## 1. 六个结论

### 1.1 ① tokenizer 验证通过 —— 空格分隔成立，但 §2.2 的退路不可用

你在 §2.2 要求先验证「空格分隔下每位置一个 token」。**成立**：
核苷酸与点括号都是 40 token / 40 符号；`' A' ' C' ' G' ' U'` 各 1 token、id 互异
（357 / 351 / 469 / 533），所以约束解码的前提也成立；`<struct>` 这类标签各 3 token、
往返一致，**不需要动词表**。

但 §2.2 写的退路——「若有特殊规则，退路是用 `|` 当分隔符」——**实测不可用**：
`|` 分隔在核苷酸上要 **79 token / 40 符号**，比空格差一倍。空格是唯一可行方案。

### 1.2 §2.4 的 token 账要上调 25%

| | 你估的 | 实测 |
|---|---|---|
| `<struct>`（L=60） | 60 | 66 |
| `<seq>` × 4 | 240 | 264 |
| `<fold>` × 4 | 360 | **496** |
| 合计 | 660 | **826** |
| loss 占比 | 36% | **32%** |
| L=400、6 轮 | ~5,400 | **6,484** |

`<fold>` 差得最多，因为 §2.3 要求 `got` 完整写出、还要 `pairs_got`。
→ 训练的 `max_len` 建议 **8,192**（实测最长样本 8,685 token）。

### 1.3 格式被完全学会了（0 → 100%）

2B、625 步、约 4 万条样本，就足够让它稳定吐出可解析的 `<seq>`：

| | 未训练 2B | SFT 后 |
|---|---|---|
| 格式合规轮（Eterna100-V1 前 20 题 × 4 轮） | **0 / 80** | **80 / 80** |

未训练模型的实际输出是 `<think>\n\n</think>\n\nGCGCGCGCGCGCGCGC` ——
**部分懂任务**（L=16 时恰好 16 个碱基），**完全不认标签格式**。

### 1.4 🚨 多轮闭环的贡献是零，而且有对照

这是本批最重要的结果，也是对你 §5.2 那句「别省 on-policy 修正」的直接验证。

| | T=0（贪心） | T=0.8 | T=1.0 |
|---|---|---|---|
| 四轮输出**逐字节相同**的题 | **19 / 19** | 0 / 20 | 0 / 20 |
| bpd 改善 | 0 | 7 | 7 |
| bpd 变差 | 0 | **8** | **9** |
| 解出 | 1 / 20 | 0 / 20 | 0 / 20 |

改善与变差对称 → 加温度只是把「原地不动」换成「随机游走」，没有净下降。

再加一组**归因对照**（同一批 20 题、同预算、同轮数，T=0.8）：

| 比较 | real 更好 | 对照更好 | 平手 | 双侧精确二项 p |
|---|---|---|---|---|
| real vs **shuffled**（诊断换成一条无关随机序列的）末轮 bpd | 10 | 7 | 3 | **0.629** |
| real vs **shuffled** 最好轮 bpd | 9 | 10 | 1 | **1.000** |
| real vs **none**（只回 `<fold> retry </fold>`） | 8 | 10 | 2 | **0.815** |

**给它真实的折叠诊断，和给它无关诊断、或者什么都不给，统计上分辨不出来。**

→ §5.2 的 on-policy 轮与 §6 的 RL **不是可选项**，是让闭环工作的必要条件。
→ 功效说明：n=20 只能排除大效应。要测小效应需要上 V2 全量 100 题 + 多 seed。

### 1.5 🚨 数据成本被低估 68 倍，§3.2 的 70/20/10 按原样做不出来

| | 条件 | 成本 / 1000 万条 |
|---|---|---|
| handoff §3.4 | — | 100 核时 |
| 实测（只均匀随机那一路） | — | 468 核时 |
| 实测（§3.2 三路混合 + §3.3(f) 均衡） | 2.46 s/条 | **6,826 核时** |

配比实测是 **85.4 / 10.3 / 4.3**，不是 70/20/10。根因不是抽样写错：
**ArchiveII 的共识结构有相当一部分根本不是任何序列的 MFE 结构**，
实测解出率 real 33–56% / grammar 17%，加预算也补不上。

修法 `--real-fallback`：解不出时不丢，改用「最好那条序列自己的 MFE」当靶标。
丢弃率从 **64.7% → 1.14%**（真实靶标 shard；补配比整批是 0.85%），单条成本 2.46 s → 1.00 s，
代价是靶标离原始共识结构**中位 1 个碱基对**（p75 = 2，最大 10）。
⚠️ 这批样本的 `target_source` 带 `_relaxed` 后缀。
说成「ArchiveII 衍生靶标（中位漂移 1 bp）」是准确的，说成「真实靶标」不准确。

### 1.6 🚨 §3.3(f) 的难度均衡在生成侧做又贵又没用

拒绝采样丢掉了 **1,584,795 次尝试（占全部尝试的 46.6%）**，而分层直方图仍然是
第 5 层独大（34%）：

```
层    1      2      3       4       5       6      7      8      9
数 11,058 63,140 173,641 241,180 412,162 241,432 26,596 22,052 11,712
```

原因：均匀随机序列折出的结构，配对率天然集中在窄带，靠「丢掉超额的」造不出稀有层。
→ **配比与均衡都该在 dataloader 里做**（可以对稀有层过采样，拒绝采样做不到）。
→ 现有语料已经能精确配出 70/20/10，最大规模 **146 万条**：

| 来源 | 现有 | 70/20/10 下 146 万条需要 |
|---|---|---|
| 均匀随机 | 1,027,297 | 1,022,000 ✅ |
| ArchiveII（含 relaxed 143,420） | 434,162 | 292,000 ✅ |
| 合成文法（含 relaxed 123,898） | 200,900 | 146,000 ✅ |

---

## 2. 要改 handoff 的地方

1. §3.4 / §8 ⑤「100 CPU-小时」→ **6,826 核时**（开均衡）/ 3,053 核时（不开）。
2. §2.2 的「退路用 `|` 分隔」→ **删掉**。
3. §2.4 的 token 账 → 全面 **+25%**；`max_len` 建议 8,192。
4. §6.5 ② 的「6 轮 ~5,400 token」→ **6,484**。
5. §3.2 的 70/20/10 → 注明需要 `--real-fallback`，并说明 `_relaxed` 的含义。
6. §3.3(f) → 均衡挪到取样侧，生成侧默认关闭。
7. **§6.5 ④ 的显存表要加一行 logits**：`token 数 × vocab(248,320) × 4 字节`。
   实测它是单项最大开销 ——`micro_bs 4 × max_len 8192` 的 fp32 logits 就是 **30.3 GB**，
   在 178 GB 的卡上照样 OOM。所以批的大小必须按 **token 预算**定，不能按固定 micro_bs。
   9B / 27B 上更严重。
8. **新增一节**：chat 模板只给**最后一个** assistant 轮插 `<think>` 块，
   前面的轮会被剥掉。于是多轮 SFT 的 loss mask **不能**用
   `apply_chat_template` 增量相减算 —— 实测 150 条里 97 条前缀校验失败，
   loss 占比从应有的 ~0.27 掉到 0.119，**不报错、静默算错梯度**。
   我们改成手写 ChatML 逐段拼，并全程关闭 thinking（§2 的格式里没有思维链，
   而且推理时第 k 轮带 think、进入第 k+1 轮上下文又被剥掉，一条线性序列没法自洽）。
9. **新增一节**：多文件权重仓库必须 `--max-workers 1` 串行下载
   —— 并行 worker 在 GPFS 上活锁（18 GB 的仓库 31 分钟只落 0.01 GB）。
10. **§3.1 步骤 7 与 §2.3 / §2.5 自相矛盾，需要你定稿**：
    §3.1 说「每轮的标准答案都是 x0」并用 diffusion 的 x0 预测来论证；
    但 §2.3 的 `<fold>` 块里**只有诊断、没有序列**，而 §2.5 那条真实样本的
    第 1 个 assistant 轮与 `answer` 逐位不同。teacher forcing 下 context 里的 token
    就是 label，所以不可能既让 context 显示 x_i、又让 loss 目标是 x0。
    → 我们按 §2.3/§2.5 的格式实现（x_{t-1} 式，最后一轮正好是 x0）。
    → 真正的 x0 预测需要把尝试**回显进 `<fold>` 块**，那是改格式。
      `gen_sft.py --label-mode` 两条路都留了口子，值得做成消融。

---

## 3. 怎么复跑

环境：ViennaRNA **2.8.0** + Turner 2004 + 37 °C + `dangles=2`，由 `harness/rnaenv.py`
的 `pin_env()` 锁定。**`pin_env()` 现在带版本硬检查** —— 我们新建的训练环境从
system-site-packages 继承到的是 2.7.0，不拦就会悄悄换一个能量模型实现。

```bash
# ① tokenizer 验证（先跑这个，它决定全部数据格式）
python -I harness/check_tokenizer.py --path <你的权重目录>

# ③④ 提问句变体（10 万条，确定性：同 seed 逐字节相同）
python -I harness/gen_prompts.py --n 100000 --seed 20261130 \
    --out data/prompts/prompts_100k.jsonl

# ⑤ 轨迹生成（shard 数 = 核数；--real-fallback 建议默认开）
python -I harness/gen_sft.py --n 3500 --shard 0 --n-shards 540 --seed 1234 \
    --source mix --real-fallback --max-solver-folds 400 --monotone-frac 0.8 \
    --time-budget-sec 5400 --out data/sft/shard_0000.jsonl.gz
# ⚠️ 不要加 --balance-difficulty（见 1.6）

# ⑥ 第 1 轮 SFT
torchrun --nproc_per_node=1 harness/train_sft.py \
    --model <权重目录> --data 'data/sft/shard_*.jsonl.gz' --out runs/sft1 \
    --max-len 8192 --token-budget 8192 --seq-per-step 64 \
    --lr 1e-5 --warmup 50 --steps 1250 --limit 80000 --val-n 512

# ⑦ 闭环推理 + 归因对照
python -I harness/infer_sft.py --model runs/sft1/final \
    --bench data/eterna100/eterna100_v1.jsonl --n 20 --max-turns 4 \
    --feedback real --out runs/eval_real.json
python -I harness/infer_sft.py ... --feedback shuffled --out runs/eval_shuffled.json
python -I harness/paired_fb_test.py          # 配对符号检验
python -I harness/diag_turn_collapse.py      # 坍缩 / 反馈失效判读

# ⑧ 独立重验证（和生成/推理侧分开的一套代码，§7.1 的硬要求）
python -I harness/eval_to_designs.py --inp runs/eval_real.json \
    --out runs/eval_real.designs.jsonl --all-turns
python -I harness/verify.py --in runs/eval_real.designs.jsonl \
    --out runs/eval_real.verified.jsonl
```

本批的 `verify.py` 重验证结果与推理侧的解出判定**逐题吻合**（77 + 104 条序列），
所以 `results/` 里的数字不是自说自话。

### 训练超参（本批实测，供参考）

1×B200，625 步 / 30.8 分钟，`token_budget 8192`、`seq_per_step 64`、
lr 1e-5 + 50 步 warmup + cosine 完整退火，`n_oom=0`，吞吐约 7,500 loss-token/s。
val loss **0.7754 (@200) → 0.7676 (@400) → 0.7660 (@625)**。
⚠️ `--steps` 必须等于真正会跑到的步数，否则 cosine 退不完、存下来的是中间态。

---

## 4. 没进包的东西和原因

| | 为什么 |
|---|---|
| 1,662,359 条轨迹语料（0.41 GB gzip） | 体积；且 `gen_sft.py` + 固定 seed 可复现。要原始语料请说，我单独传 |
| `prompts_100k.jsonl`（35 MB） | 同上，`gen_prompts.py --seed 20261130` 逐字节可复现 |
| 权重与 checkpoint | 体积；checkpoint 是 2B 的 pilot，结论不依赖它 |
| 1,080 个逐 shard `stats.json` | 文件数太多，`results/generation_aggregate.json` 给了汇总 |
| 我们内部的脱敏工具链 | 那是我们这边的做法，与本工作无关；见下 |

### 关于脚本里的 `env/devendor.py` 调用

我们这边的运行规范要求权重目录里的厂商字符串在落盘后别名化，所以
`slurm/*.sbatch` 里有几行调用 `env/devendor.py` / `env/check_no_vendor.sh`。
**那套工具不随包交付**（与本工作无关）。你复跑时把那几行删掉即可，
不影响任何数值结果。同理 `harness/load_qw35.py` 是「磁盘上别名、内存里还原」的加载器，
它需要一个本地的别名→真实仓库 id 映射文件；你直接用真实权重目录时不需要它，
把 `train_sft.py` / `infer_sft.py` 里的 `load_qw35.load_model/load_tokenizer`
换成 `AutoModelForCausalLM.from_pretrained` / `AutoTokenizer.from_pretrained` 就行。

---

## 5. 要你定的事

1. **9B 要不要上？** 2B 的工程坑（kernel、显存、掩码、多轮 rollout）已经踩完，
   按 §8 的说法换模型只改一行 model path。
2. **先做 §5.2 的 on-policy 轮，还是先把 §3.2 的配比补齐？**
   1.4 的结果说明 on-policy 是闭环能不能工作的关键一步；
   而配比现在已经可以在 dataloader 里配出来，不必再生成数据。
3. **§3.1 与 §2.3 的矛盾怎么定稿**（见 2.10）。这个决定数据格式，越早越好。
4. **要不要把 n 提到 V2 全量 100 题 + 多 seed** 来测 1.4 里的小效应。
