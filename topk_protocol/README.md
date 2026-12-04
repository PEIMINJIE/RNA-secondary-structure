# 统一 Top-K 评价协议（UEP 2026-12-03）：实现、审计与 baseline 复跑

本批交付的是 **Unified Evaluation Protocol（UEP，2026-12-03 版）** 的完整实现、
对现有 7 条 baseline 的协议打分、逐题配对检验，以及一份**必读的披露清单**。

- 协议本体实现：`harness/topk_eval.py`
- 报告表：`harness/topk_table.py` → `results/table_s7.md`
- 配对检验：`harness/topk_paired.py`
- 产物完整性普查（独立于评分流水线）：`harness/artifact_sweep.py`

```
Score = 0.5·Top-1 + 0.3·Top-5 + 0.2·Top-10
q_i   = p(y*|x_i) = exp(-E(y*,x_i)/RT) / Z(x_i)
```

**Top-K 的定义与 0.5 / 0.3 / 0.2 的权重未作任何改动**，权重是 `topk_eval.py` 里的
常量 `WEIGHTS`，并有 `assert len(q) == 10`。

---

## 0. 先读这一条：换成这个度量，已发表的方法排名被倒过来了

NEMO 在旧的 MFE `pass@8` 口径下是最强的（我们实测 Eterna100-V2 83.8/100，文献报 86），
在 UEP 的 Score 下 **ArchiveII 0.2506 / Taneda 0.2819 双双垫底**，逐题配对在 Taneda
上 **27/27 全败**给其他每一个方法。DesiRNA（NAR 2025）排第六。
而第一名 RNAinverse-**pf** 直接优化的就是 `p(y*|x)`，也就是被打分的那个量本身。

原因不是实现差异，是**目标对不对口**：

| 方法 | 它优化什么 | 与 q 的关系 |
|---|---|---|
| RNAinverse-pf | 直接优化 p(y*\|x) | **就是 q** |
| RNA-Design-LM | RL 目标含 Boltzmann probability / ensemble defect / MFE uniqueness | **含 q** |
| DesiRNA | ensemble defect | q 的单调相关量 |
| NEMO / SAMFEO | MFE 命中 | 只间接相关 |

**换度量等于换题目。这个排名变化必须随表一起交出去**，否则会被读成
「我们测出 NEMO 很差」。旧的 pass@k 口径对所有方法中立，q 不再中立。

## 1. 对无 ranking 的方法，`E[Score] ≡ Top-10`（精确相等）

Case B 的 10 条候选是 i.i.d. 的，谁进第 1 位是任意的。把顺序当均匀随机置换 π，
`Score = Σ w_i q_{π(i)}`，而 `Σ w_i = 0.58 + 4×0.08 + 5×0.02 = 1`，于是
`E[Score] = mean(q) = Top-10`。

也就是说：§5 的三项加权在期望意义上**不提供 Top-10 之外的任何信息**；它多出来的
那部分信息全部是「会不会把好的排前面」。噪声也有闭式：
`SD[Score] = 0.17127·sqrt(S_q)`，其中 `S_q = Σ(q_i-q̄)²`，每题都报在 `score_perm_sd`。

→ 直接的用处：要在 Score 上赢，**有两条独立的路** —— 抬高 q 的整体水平（抬 Top-10），
或者仅仅把已有的 10 条排对（吃掉 `score_oracle_order − score` 这个差）。
后者对 baseline 是白给的，**必须单独报**，否则「我们的方法赢了」会被归功到生成能力上，
而实际可能只是它会排序。表里的「有 ranking 能多拿多少」就是这一列。

---

## 2. 披露清单（这一份必须随表一起读）

### 2.1 NEMO 与 DesiRNA 都不是逐字节可复现的（两种不同的原因）

**NEMO —— 根本没播种，任何人都复现不了。**
`run_campaign_v2.py` 的 `run_nemo` 接受 `seed` 形参，但它调的是
`subprocess.run([nemo_bin, "-i", "1000000", target], env=env)` —— **seed 既没传给
二进制、也没进环境变量**，`nemo_bin` 自己按时钟/pid 播种。
所以 NEMO 的 10 个「seed 复制」实际是 **10 次互不相同的无种子独立运行**。
每一次都是合法的 Case B i.i.d. 采样（所以**数值不算错**），但**不可审计、不可复现**。
这一条与「NEMO 在本协议下垫底」是两件独立的事，不要混起来读。

**DesiRNA —— 播了种仍不确定（实测，有对照）。**
它是明确播种的（命令行 `-seed <seed>`），但同时 `-R 10` 跑 10 个 replica 的
replica-exchange、跨进程。2026-12-04 做了一次**同配置同核数**的整块重跑
（ArchiveII seed1/chunk22，44 题，10 核，与权威批逐项一致）：

| 对照 | 相同 / 总数 | 不同比例 |
|---|---:|---:|
| 同配置、同 10 核、重跑一遍 | 29 / 44 | **34.1%** |
| 跨核数（2 核 vs 10 核） | 37 / 50 | 26.0% |

→ **同配置重跑的差异比跨核数那次还大**，所以先前把 13/50 的差异归因于
「DesiRNA 对核数敏感」是**站不住的** —— 那个实验没有同配置对照，
而现在补上的对照说明：这个差异量级由方法自身的不确定性就能解释。
核数仍然钉成与权威批一致的 10，但理由只是**配置对齐**，不是「核数会改变结果」。

这次重跑是为了补回 §2.7-③ 那一格被误删的 `jsonl`/`provenance.json`。
因为不逐字节一致，**没有回填**：回填一份"不是原始运行"的 raw 会让产物自相矛盾。
那一格的分数仍按原始的 `verified.jsonl` 计（序列与 `p_target` 都在），
代价是那 44 条没有 `wall_sec` / `fold_counts`。普查脚本会一直把它报出来，
这是**有意保留的已知缺口**，不是漏修。

对比之下，SamplingDesign 是确定的：8 线程 vs 权威批 32 线程，
`designed_sequence` **150/150 逐字节相同**（`harness/sd_thread_check.py`），
所以才敢把它的核需求从 32 降到 8。`verify.py` 同样是确定的（见 §4）。
### 2.2 RNAinverse 的结果依赖**进程内的运行历史**

`harness/run_rnainverse.py` 只给 Python 侧的 RNG 播种，那只决定初始序列。真正做搜索的
`RNA.inverse_pf_fold` 是 ViennaRNA 的 C 实现，用库内**进程级全局** RNG（`urn()`），
而代码**从未调用 `init_rand()`**。后果两层：

1. 不播种 ⇒ C 侧静态种子是固定常量 ⇒ **一个全新进程**跑同一串题，结果可复现。
2. 同一道题的结果**取决于该进程在它之前跑过几道题** ⇒ **「分块方式」本身就是配置的一部分**。

→ **复跑 / 补跑 RNAinverse 必须整块重跑，不能只补块内缺的几题。**

权威批里有 **3 个格子是拆进程跑的**（`rnainverse_v1` seed4/chunk4、`rnainverse_v2`
seed2/chunk4 与 seed6/chunk4，均为 7+3+7+3=20），涉及 60/1600 = **3.75%** 的
RNAinverse V1+V2 数据。每条记录本身仍是合规运行，对 i.i.d. 的 Case B 只是换了一个
有效样本 → **数值不算错**，但**按文档配方不可复现**。已另补单进程版，
两份都保留并在表里注明，**不剔除任何一份**。

### 2.3 Eterna100 V1 与 V2 有 81 道题是同一个靶标

`harness/bench_overlap.py` 实测：V1 ∩ V2 = **81 / 100**（id 1→1 … 20→20 一一对应），
Taneda27 ⊂ Taneda29 = 27，ArchiveII 与三者交集 0，各文件内部 0 重复。

→ V1 与 V2 **不是独立样本**。任何跨 benchmark 的配对或平均都必须先披露这一点。

### 2.4 RNA-Design-LM 的预算与训练集

- 表里 LM 那两行的「折叠预算」是**决策折叠数**，**不含 GPU 解码成本**；
  它每次运行解码 N 条候选、折叠到命中就停。RNAinverse 的那个数还是**下界**
  （`lower_bound_c_internal_invisible`，折叠在 C 内部、Python 计数器数不到）。
  **这不是总算力的对比。**
- LM 的上游仓库把本批**四个 benchmark 全部声明为它自己的 test set**，
  本次核对未发现标注字段层面的混入；但它约 6 GB 的训练数据**未经审计**。

### 2.5 协议没规定、我们按字面读法处理的两处

1. **空位**：某个位置没吐出序列时按 `q=0` 计入，并单独报 `empty_slots`。
   读法是「没提交就是 0 分」。另一种读法（当缺测、按剩余位置平均）会让**截尾严重的
   方法得分变高**，所以没采用。这一列必须和分数一起看。
2. **长度不符**：序列长度 ≠ 靶标长度时 `q=0`（它折不出 y*）。

实测：ArchiveII 与 Taneda29 上空位**全部为 0**，所以这两条读法在本批数字里一次都没用上。

### 2.6 Taneda29 里有 2 道题被排除（id 16、23）

这两题的内环超过 ViennaRNA 的 `MAXLOOP=30`：配分函数不枚举该结构，而
`eval_structure` 照算 → `p` 可以 > 1（实测到 **40.2**）。
也就是说 **`q` 在这两题上无定义**，不是「算错了」。所以报 N=27 并显式列出
`excluded_ids`。注意：`data/taneda/taneda27.jsonl` 是**重新编号**过的，
**不能**用它去索引 taneda29 的产物（从 id=16 起会整体错位）。

### 2.7 本批修掉的三个流水线 bug（都会影响数字，必须交代）

1. **配对检验在 N=1144 上整个崩掉**：原实现 `math.comb(n,i) * 0.5**n`，
   `comb(1144,572) ≈ 1e342` 超出 float 上限 → `OverflowError`。
   N=27 侥幸没撞。已改到 log10 域（lgamma + log-sum-exp），Holm 校正同样在对数域做。
2. **产物 glob 过宽**：`seed*_chunk*.jsonl` 也匹配 samfeo 子块加速留下的
   `seed7_chunk10_sub03.jsonl`，49 个残留文件被当成独立 run 读入，撞了 244 个
   `(seed,id)`。已逐条核对这 244 条与合并产物**逐字节相同**（所以分数未变），
   但 `read_runs` 是「后读覆盖先读」，已改成严格正则。
3. **🚨 44 条有效答案被记成 0 分**：`desirna` 的 `seed1/chunk22` 的 `.jsonl` 曾被
   一个用**标称块大小**判末块完成度的清理脚本删掉（ArchiveII 末块只有 44 题，
   标称 50），而 `verified.jsonl` 未被删。评分代码只遍历 raw，于是这 44 条
   「有序列、验过、`p_target` 齐全」的记录变成空位记 `q=0`。
   表面毫无异常：进度 207/207、分数照样算出。
   已改成遍历 raw ∪ verified 并显式上报；DesiRNA 的 ArchiveII Score
   由 **0.4140 修正为 0.4148**。被删掉的 `jsonl`/`provenance.json` 已尝试同配置
   重跑补回，但**不逐字节一致**（见 §2.1），所以**没有回填** —— 这一格至今缺
   `wall_sec`/`fold_counts`，是有意保留的已知缺口，不是漏修。
   `harness/artifact_sweep.py` 就是为防这一类而写的
   独立普查。

---

## 3. 结果

见 `results/table_s7.md`（§7 报告表）、`results/archiveii_paired_*.md`、
`results/taneda29_paired_*.md`。逐题原始数据在 `results/archiveii.json.gz` 与
`results/taneda29.json`，里面每题带 10 个位置的 `q`、`slots`（含来源目录）、
`fold_counts`、`wall_sec`，**所有表里的数字都能从这两个文件重算**。

产物完整性由 `harness/artifact_sweep.py` 独立普查（不走评分流水线）：核对了 **1,627 个
`(method, bench, seed, chunk)`**，只剩 **1 个已知缺口**（§2.7-③ 那一格的 raw，见 §2.1）。
七条 baseline 的 `空位` / `重复行` / `缺 p_target` **全部为 0**。

### 完成状态

| benchmark | 题数 | 状态 |
|---|---|---|
| ArchiveII | 1144 | ✅ 10 个位置齐全（seed 0..9，其中 1..9 为本批补跑，共 1035 个块） |
| Rfam-Taneda(29) | 29（计分 27） | ✅ 齐全 |
| Eterna100-V1 | 100 | ⏳ RNAinverse 的 seed8/9 chunk4 整块重跑中 |
| Eterna100-V2 | 100 | ⏳ 同上 |

V1/V2 之所以还没出：那两格原批撞了 8 小时时限，而按 §2.2，RNAinverse **只能整块
重跑**、不能补块内缺题，所以必须等整块跑完。V1 的对应两块原批正常完成，用原始产物。

## 4. 环境

| | 生成侧 | 验证侧 |
|---|---|---|
| ViennaRNA | 各方法各自版本（NEMO/RNAinverse/DesiRNA 2.8.0；SAMFEO/SamplingDesign **2.6.4**） | 统一 **2.8.0** |
| 能量参数 / 温度 / dangles / noLP | Turner 2004 / 37 °C / 2 / 0 | 同左 |
| 版本钉死 | 复跑时显式放开（`RNA_ALLOW_VERSION`），实测版本打进日志 | 严格要求 2.8.0，不放开 |

`verify.py` 是完全确定性的、与机器无关：在第三台节点上用 `OMP_NUM_THREADS` = 1 和 10
各跑一遍，三组两两比较全部 50/50 逐字节相同。所以协议「所有方法必须使用相同的最终
folding evaluator 和概率定义」这一条，**不需要为协议重算一遍 q** —— `verify.py`
从一开始就在算 `p_target = fold_compound(x).pr_structure(y*)`，逐条写进了
`*.verified.jsonl`。

## 5. 复现

```bash
# 1) 协议打分（单核，约 20 秒）
python -I harness/topk_eval.py --bench archiveii --out results/archiveii.json
python -I harness/topk_eval.py --bench taneda29 --exclude-ids 16,23 \
       --out results/taneda29.json

# 2) 逐题配对检验（Score 与 Top-10 两套）
python -I harness/topk_paired.py --input results/archiveii.json --key score
python -I harness/topk_paired.py --input results/archiveii.json --key top10

# 3) §7 报告表
python -I harness/topk_table.py --inputs results/archiveii.json results/taneda29.json \
       --out results/table_s7.md

# 4) 产物完整性普查（独立于评分流水线）
python -I harness/artifact_sweep.py
```

生成侧的复跑见 `slurm/`：`topk_pool_v3.sh`（工作池）+ `topk_worker.sh`（单项）
+ `57f_topk_pool1_short.sbatch`（1 核 4 小时、最易回填的形状）。
`69_samfeo_subchunk.sbatch` + `70_samfeo_merge.sbatch` 是 SAMFEO 的子块加速，
其合法性先用「前 5 题单独跑 vs 整块跑」证明了 **5/5 逐字节相同** 才启用。
