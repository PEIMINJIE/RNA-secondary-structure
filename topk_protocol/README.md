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

其中 **§2.2（RNAinverse 跨进程不可复现）和 §2.8（ArchiveII 有 823 道题在我们自己的
SFT 训练数据里）是本次新增/改写的两条，都推翻了此前写过的说法**，建议先读这两条。

### 2.1 NEMO 与 DesiRNA 都不是逐字节可复现的（两种不同的原因）

> 加上 §2.2 的 RNAinverse，**七条 baseline 里有三条跨进程不可复现**，
> 三种不同的原因：NEMO 根本没播种；DesiRNA 播了种但 replica-exchange 跨进程；
> RNAinverse 被 ViennaRNA 库自己按时间播了种。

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
### 2.2 🚨 RNAinverse 跨进程**完全不可复现**（本条已于 2026-12-04 改写）

**先说改写了什么。** 本仓库 2026-12-03 的交付版在这一节写过：

> 「不播种 ⇒ ViennaRNA 的 C 侧静态种子是固定常量 ⇒ **一个全新进程**跑同一串题，
>   结果可复现。权威批能复现靠的就是这个。」

**这句话是错的，已实测推翻。** 下面是正确的机制与证据。

#### 证据一：同一整块、全新进程重跑 → 40 题只有 1 题相同

V1 的 `seed8/chunk4` 与 `seed9/chunk4` 同时存在两份产物：原批产物，以及后来
另一个 12 h 作业做的**整块**保险重跑（`_rerun`）。配置逐项一致 —— 题号 81–100
同一整块、同 seed、`--fold-budget 10000`、`--fuse-sec 7200`、ViennaRNA 2.8.0、
Turner 2004 / 37 °C / dangles=2 / noLP=0（两份 provenance 核对过）。

| 格子 | 逐字节相同 |
|---|---:|
| seed8 / chunk4 | **0 / 20** |
| seed9 / chunk4 | **1 / 20** |
| 合计 | **1 / 40** |

#### 证据二：机制 —— 库自己按时间播种，`fork()` 会把状态复制走

两次**独立启动**的 `python -I` 进程，同一道题各跑 3 次：

| 条件 | 跨进程相同 |
|---|---:|
| 不动种子 | **0 / 3** |
| 先 `RNA.init_rand(20261204)` | **3 / 3** |

即：ViennaRNA 2.8.0 的 `urn()` 在**首次使用时由库自己按时间（+pid）播种**，
而 `harness/run_rnainverse.py` 从未调用 `RNA.init_rand()`。
Python 侧的 `random.Random(seed)` 只决定**初始序列**，管不到 C 里的 adaptive walk。

#### 为什么我们之前得出了相反的结论（这条教训值得单独记）

2026-11-29 的探针 `harness/rnainverse_seed_probe.py` 第 3 关测的是
**两个 `fork` 出来的子进程**，结果「相同」，于是被读成「全新进程可复现」。
但 `fork()` 会把父进程**已经初始化好的** `rand_xsubi` 整份复制给子进程 ——
那一关在设计上就**无法区分**「静态固定种子」与「父进程播过种之后再 fork」。
真正的判据必须是两次**独立启动**的进程。

两套观测现在完全自洽：
- 同一次启动内部 fork 出来的子进程 → 共享父进程那一刻的状态 → **相同**；
- 两次独立启动 → 基准状态由时间决定 → **不同**。

#### 推论（三条，都要改口径）

1. **RNAinverse 与 NEMO 同类**：结果不可复现，只是一个在库里、一个在二进制里。
   每一次运行仍是合法的 Case B i.i.d. 采样，**数值不算错**，但不可审计。
2. **「分块方式是配置的一部分」这条失去意义**。它成立的前提正是「静态种子固定」。
   既然每次启动的随机基准都不同，拆不拆块都不改变「不可复现」这个事实。
   「补跑必须整块重跑」因此**没有可复现性上的收益**（只是记账更干净）。
   实测佐证：把全部 3 个拆进程格子换成单进程整块版，RNAinverse 的 Score 位移
   最大只有 **0.00022**（V1 +0.000066、V2 −0.000223，见 §3 的敏感性一节）。
3. **权威批里那 3 个拆进程格子不再是相对缺陷** —— 不是那 3 格特别不可复现，
   而是全部都不可复现。它们仍然保留并在表里注明，不剔除任何一份。

#### 修法：`RNA.init_rand(seed)` 是必要的，但**单独它不够**

```python
import RNA
RNA.init_rand(seed)      # 在每个求解进程（含 fork 出来的 worker）里调一次
```

**验证实验（2026-12-04，`slurm/96_initrand_real2.sbatch`）** —— 走的是产出权威批
的那条代码路径（`run_campaign_v2.py --method rnainverse`，`--fold-budget 10000`，
ViennaRNA 2.8.0），靶标取 Eterna100-V1 里长度 30–80 的最短 10 题，
每个 arm 都是**独立的进程启动**：

| arm 对比 | `designed_sequence` 逐字节相同 |
|---|---:|
| A1 vs A2（都 `init_rand(20261204)`） | **10 / 10** |
| B1 vs B2（都不播种 = 权威批口径） | 3 / 10 |
| A1 vs B1（跨 arm） | 1 / 10 |

B 组这个**阴性对照是必需的**：不播种时 7/10 不同，所以 A 组的 10/10 不是
"这些题答案唯一"造成的假象。靶标特意避开了 V1 最短的那几题（12–17 nt），
因为那种长度上解可能唯一，两组都会全同、什么也证明不了。

此前这条建议只有一个 24 nt 玩具靶标的证据（0/3 不播种 vs 3/3 播种）。

**不是用精度换来的**：四个 arm 的自判命中都是 7/10，平均 bpd 都是 0.90。

##### 🚨 但「可复现」只到答案那一层，搜索过程仍然不确定

同样这两个播种 arm，逐字段比下来是这样的：

| 字段 | A1 == A2 |
|---|---:|
| `designed_sequence` | **10 / 10** |
| `gen_reported_bpd` | **10 / 10** |
| `fold_calls_counted` | 8 / 10 |
| `steps_done`（重启次数） | 8 / 10 |
| `fold_calls_estimated` | **0 / 10** |
| `fold_calls_used_maxrule` | **0 / 10** |

原因在 `harness/run_rnainverse.py` 的 `solve_one()`：停止判据是

```python
def estimated(): return int((time.perf_counter() - t0) / per_call)
def used():      return max(counted(), estimated())
...
if used() >= budget: break
```

而 C 内部的折叠 Python 层看不见（`counting = lower_bound_c_internal_invisible`，
实测 `counted` 只有 2–56，而 `estimated` 上到 10,581）→ **预算实际由墙钟决定**。
播种钉住的是「第 r 次重启从哪条序列起步」，钉不住「一共重启几次」。
本次 10 题里有 2 题（id 57、66）重启次数就不同，只是多出/少掉的那几次重启
没能改进当前最好解，所以最终答案仍然相同。

**所以口径要写准**：`init_rand(seed)` 让答案在这 10 题上逐字节重现，
但**不是按构造保证**的。要拿到有保证的确定性，得同时满足两件事：

1. `RNA.init_rand(seed)`（钉随机流）；
2. **按计数而非墙钟计预算** —— 即启用 `harness/foldshim.c` 的 `LD_PRELOAD` 垫片
   （见 `slurm/88_rnainverse_counted.sbatch`），让 `counting` 变成真实计数，
   停止点也随之确定。

只做第 1 件，就是本次观察到的状态：答案大概率重现，但过程不可复现、
且没有理由保证答案一定重现。

⚠️ **本批已交付的数据全部产生于"未播种"状态**，不会追加这一行去重跑 ——
那会让新旧产物不可比。这条是给**将来**的运行用的。
实现上留了开关（默认关）：`harness/run_rnainverse.py --init-rand <seed>`，
或环境变量 `RNAINV_INIT_RAND=<seed>`。
**必须用环境变量那条路**才能作用于权威批的管线 —— 因为
`run_campaign_v2.run_rnainverse()` 直接调 `solve_one_bounded()`、不经过
`run_rnainverse.main()`，命令行开关在那条路径上是空操作（这个坑在验证实验的
第二次尝试里栽过一次）。实际用的种子会写进产物的 provenance。

一旦播了种，「进程内运行历史会影响结果」就会**真的**成立（因为随机流变成确定的
且被前面的题推进过），那时「整块重跑」才成为必要条件。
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

### 2.7 本批修掉的四个流水线 bug（都会影响数字，必须交代）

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

4. **变体选择曾按文件名排序"碰巧选对"，收紧 glob 后变成静默归零**。
   RNAinverse 的 `chunk4` 有三种后缀产物：`_pN`（当初拆进程跑的若干段，合起来才是
   一块）、`_rerun`（原块撞时限后整块重跑）、`_uniform`（为拆进程格子补的单进程整块版）。
   旧实现用宽 glob 把它们一起读进来，靠「后读覆盖先读」+ 文件名排序才刚好选对 ——
   那是**巧合，不是策略**。而 bug 2 把 glob 收紧成严格正则之后，这些后缀文件
   **全部被漏掉**，V1/V2 的那些格子会变成「没交答案」记 `q=0`。
   现在改成按**声明的优先级**选一份（`--variant-priority`），并把每个有多份的格子
   连同"可用性"一起打印，逐格可查。
   第一版的优先级只看「文件在不在」，于是 V2 的 `s8/s9 chunk4` 选了**撞时限的原块**
   （只剩半截 `.jsonl`、没有 `.verified.jsonl`）→ 未验证 33 条、空位 7 个，
   RNAinverse 的 V2 Score 0.5298 是错的。已把"可用"定义为**该变体至少有一个
   `.verified.jsonl`**，修正后 **0.5314**。
   这个错是被本批新加的「未验证 / 仅raw」计数抓出来的；按修改之前的代码它会静默通过。

### 2.8 🚨 ArchiveII 的 1,144 道题里有 823 道在我们自己的 SFT 训练数据里（2026-12-04 新增）

**这一条不影响上面七个方法的任何数字**，但它推翻了我此前的一个说法，必须单独列出。

#### 先说结论

| 本协议的 benchmark | SFT 轨迹里精确命中的条数 | 涉及该 benchmark 的题目 |
|---|---:|---:|
| Eterna100 V1 | **0** | 0 / 100 |
| Eterna100 V2 | **0** | 0 / 100 |
| Rfam-Taneda（27） | **0** | 0 / 27 |
| Taneda29（含被排除的 2 题） | **0** | 0 / 29 |
| **ArchiveII** | **292,447** | **823 / 1,144（71.9%）** |

总轨迹 1,662,589 条，其中 **17.6%** 的靶标与某道 ArchiveII 题目的
`target_structure` **逐字符相同**。

#### 为什么会这样：代码级的门对 ArchiveII 永远放行

`harness/gen_sft.py` 里的防泄漏检查只做一件事 —— 看真实靶标来源的**路径字符串**
里有没有出现黑名单里的文件名：

```python
FORBIDDEN_SOURCES = ("eterna100_v1.jsonl", "eterna100_v2.jsonl",
                     "taneda27.jsonl", "taneda29.jsonl", "designs.jsonl")
REAL_SOURCE       = "data/archiveii/archiveii1144.jsonl"
SOURCE_DIST       = [("uniform_random", 0.7), ("real_archiveii", 0.2),
                     ("synthetic_grammar", 0.1)]
```

`archiveii1144.jsonl` **不在黑名单里**，而 `SOURCE_DIST` 又特意按 20% 的比例
从它里面抽靶标。同时 `harness/topk_eval.py` 的
`BENCH_FILES["archiveii"]` 正是**同一个文件**。

所以这不是谁把代码写错了：SFT 数据生成于 2026-11-30，当时 ArchiveII 只是
一个「真实结构池」；ArchiveII 是 **2026-12-03 的统一协议**才纳入的第四个 benchmark。
是时间差造成的。但在新协议下它必须当污染处理。

**此前「这条在代码层面有保证」的说法是错的** —— 那道门覆盖 V1/V2/Taneda，
不覆盖 ArchiveII。上面的表不是读代码得出的，是用
`harness/leak_audit.py` 把 1,082 个分片逐条比内容扫出来的。

#### 命中来源的分解（这决定修法）

| 轨迹的 `target_source` | 精确命中条数 | 占命中 |
|---|---:|---:|
| `real_archiveii` | 290,805 | 99.44% |
| `real_archiveii_relaxed` | 1,640 | 0.56% |
| `uniform_random` | **2** | 0.001% |
| `synthetic_grammar` / `_relaxed` | 0 | — |

两点要注意：

1. **`relaxed` 不等于「已经不是那道题了」**。`real_fallback` 在解不出时改用
   「最好那条序列自己的 MFE 结构」当靶标，本意是让它漂开一两对；但其中
   **1,640 条漂了 0 对**，又落回原结构。所以不能靠「relaxed」来声称干净。
2. **随机生成几乎不会撞上**：1,027,430 条 `uniform_random` 轨迹里只有 **2** 条
   命中（长度 31 和 35）。所以修法的主体是换掉靶标来源，而不是去给随机生成
   加过滤 —— 但那 2 条说明过滤这道保险还是得有。

命中靶标的长度集中在 50–150 nt（98,224 + 186,163 条），与 ArchiveII 自身的
长度分布（中位 116）一致。

#### 对交付的影响（分清两件事）

- **对本次这张 benchmark 表：没有影响。** 表里七个方法
  （NEMO / RNAinverse-pf / SAMFEO / DesiRNA / SamplingDesign /
  RNA-Design-LM 的两种 ranking）**没有任何一个**用到这份 SFT 数据。
  表里的 LM 是上游仓库的模型，它自己的训练集问题见 §2.4，与本条无关。
- **对我们自己后续的方法：有影响，且必须先决定口径。** 用这份 SFT 数据训出来的
  模型在 ArchiveII 上的分数不可比。三条可选路（不该由我替着定）：
  1. 重新生成 SFT 数据，把真实靶标池换成与四个 benchmark 不相交的来源
     （代价：17.6% 的轨迹要重做，另 8.6% 的 `relaxed` 也源自同一池子）；
  2. 保留数据，我们自己的方法**只在 V1 / V2 / Rfam-Taneda 上报**，
     ArchiveII 一列标注为训练集内；
  3. 保留数据，ArchiveII 上只报那 **321 道未命中**的题（1144 − 823），
     并显式声明这是一个子集、与别人的 1144 题不可比。

#### 建议的代码改法（两处，都很小）

```python
# 1) 黑名单要覆盖**全部** BENCH_FILES，不能手抄文件名
from topk_eval import BENCH_FILES
FORBIDDEN_SOURCES = tuple(os.path.basename(v) for v in BENCH_FILES.values()) \
                    + ("designs.jsonl",)

# 2) 生成端再加一道内容级过滤（挡住 uniform_random 那 2 条偶然命中）
#    —— 路径检查挡不住「随机生成出来的结构碰巧等于某道题」。
if target in BENCH_STRUCTURES:
    stats["drop_bench_collision"] += 1
    return None
```

第 1 条是把「手抄的文件名列表」换成「从 benchmark 定义自动导出」；
这次出问题的根因就是前者 —— 新增一个 benchmark 时没人会想起去改那行常量。

---

## 3. 结果

四个 benchmark 全部完成。§7 报告表见 `results/table_s7.md`，配对检验见
`results/{archiveii,v1,v2,taneda29}_paired_{score,top10}.md`，逐题原始数据在
`results/*.json`（ArchiveII 为 `.json.gz`）—— 每题带 10 个位置的 `q`、`slots`
（含来源目录与所用变体）、`fold_counts`、`wall_sec`，**所有表里的数字都能从这些文件重算**。

### Final Score 一览

| 方法 | ArchiveII(1144) | Eterna100-V1(100) | Eterna100-V2(100) | Rfam-Taneda(27) |
|---|---:|---:|---:|---:|
| RNA-Design-LM (C, 自身 ranking) | **0.7142** | 0.4840 | 0.4842 | 0.7411 |
| RNA-Design-LM (B, 重切) | 0.7133 | 0.4833 | 0.4839 | 0.7403 |
| RNAinverse-pf | 0.6835 | **0.5217** | **0.5314** | **0.7494** |
| SAMFEO | 0.6749 | 0.4749 | 0.4866 | 0.7364 |
| SamplingDesign | 0.6283 | 0.4109 | 0.4189 | 0.5725 |
| DesiRNA | 0.4148 | 0.2726 | 0.2804 | 0.4966 |
| NEMO | 0.2506 | 0.1926 | 0.1805 | 0.2819 |

⚠️ **V1 与 V2 有 81 道题是同一个靶标**（§2.3），两列不是独立结果，不要平均。

### 🚨 第一名随 benchmark 翻转，而且两个方向都显著

逐题配对（双侧精确二项 + Holm 校正，覆盖各表全部 21 次两两比较）：

| benchmark | N | 谁更好 | 配对 | Holm 校正 p | 判读 |
|---|---:|---|---:|---:|---|
| ArchiveII | 1144 | **RNA-Design-LM** | 718 – 426 | 2.1e-17 | **显著** |
| Eterna100-V1 | 100 | **RNAinverse-pf** | 72 – 28 | 1.4e-04 | **显著** |
| Eterna100-V2 | 100 | **RNAinverse-pf** | 75 – 25 | 6.2e-06 | **显著** |
| Rfam-Taneda | 27 | — | 17 – 10 | 1 | 分辨不出 |

（上表取 `lm_rank` 与 `rnainverse` 的那一对；换成 `lm` 结论一致。）

**所以"谁是第一名"取决于引哪个 benchmark，而且不是"差一点点"——
两个相反方向都通过了 Holm 校正。** 只引一个 benchmark 就能得出任意一方胜出的结论，
因此四个 benchmark 必须一起报。

值得注意的是：LM 在 ArchiveII 上的候选数是四个 benchmark 里**最少**的
（每题每次运行解码 1,000 条，V2 是 80,000、Taneda29 16,000、V1 8,000），
却恰恰在 ArchiveII 上赢 —— 所以这个翻转**不是**候选数多寡能解释的。
另一个必须同时读的因素见 §2.4：LM 的上游把这四个 benchmark 全部声明为自己的
test set，而它约 6 GB 的训练数据未经审计。
### 拆进程格子的敏感性（§2.2 推论 2 的直接证据）

把权威批那 3 个拆进程格子全部换成单进程整块版（`--variant-priority plain,rerun,uniform,parts`）。
**三格的单进程版现在都已跑完**，所以下面两行都是「真换过」的结果，不再是「没得换」：

| benchmark | 受影响格子 | 主口径 Score | uniform 口径 Score | 差（uniform − 主） |
|---|---|---:|---:|---:|
| V1 | `s4/c4` | 0.521670 | 0.521736 | **+0.000066** |
| V2 | `s2/c4`、`s6/c4` | 0.531444 | 0.531221 | **−0.000223** |

受影响的方法只有 RNAinverse-pf；其余六个方法在两套口径下**逐位相同**
（它们没有拆进程格子）。两份产物都保留，不剔除任何一份。

量级参照：最大位移 0.00022，而 V2 上 RNAinverse-pf 与第二名 SAMFEO 的差距是
0.0448 —— 相差约 200 倍。**换口径不改变任何一个名次。**

（上一版 README 这张表里 V1 写的是 ±0.0000、V2 写的是 −0.0001。
那不是算错：当时 V1 的 `s4/c4` 和 V2 的 `s6/c4` 单进程版还没跑完，
V1 的 ±0.0000 其实是"没有可换的"，V2 的 −0.0001 只换了两格里的一格。
现在三格齐了，上表取代它。）

### 产物完整性

由 `harness/artifact_sweep.py` 独立普查（不走评分流水线）：核对 **1,627 个
`(method, bench, seed, chunk)`**，只剩 **1 个已知缺口**（§2.7-③ 那一格的 raw，见 §2.1）。
七条 baseline 在四个 benchmark 上的 `空位` / `重复行` / `缺 p_target` / `未验证`
**全部为 0**。同一格有多份产物时所选的变体逐格记在每个 json 的 `variant_choices` 里。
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
python -I harness/topk_eval.py --bench v1 --out results/v1.json
python -I harness/topk_eval.py --bench v2 --out results/v2.json
python -I harness/topk_eval.py --bench taneda29 --exclude-ids 16,23 \
       --out results/taneda29.json

# 2) 逐题配对检验（Score 与 Top-10 两套）
python -I harness/topk_paired.py --input results/archiveii.json --key score
python -I harness/topk_paired.py --input results/archiveii.json --key top10

# 2b) 拆进程格子的敏感性口径（§2.2 推论 2）。默认优先级是 plain,rerun,parts,uniform
#     = 用该批实际产出的那一份；这里把 uniform 提到 parts 之前。
python -I harness/topk_eval.py --bench v2 --variant-priority plain,rerun,uniform,parts \
       --out results/v2_uniformarm.json

# 3) §7 报告表（四个 benchmark 一起 —— 必须一起报，见 §3 的翻转）
python -I harness/topk_table.py --inputs results/archiveii.json results/v1.json \
       results/v2.json results/taneda29.json --out results/table_s7.md

# 4) 产物完整性普查（独立于评分流水线）
python -I harness/artifact_sweep.py

# 4b) 训练集污染的内容级核验（§2.8）。32 核约 4 分钟，扫 1,082 个轨迹分片 ×
#     五个 benchmark 的靶标集合做精确匹配。**不要只读 gen_sft.py 的黑名单**：
#     那道门只查路径字符串，对 ArchiveII 永远放行。
python -I harness/leak_audit.py --procs 32 --out results/leak_audit.json
```

生成侧的复跑见 `slurm/`：`topk_pool_v3.sh`（工作池）+ `topk_worker.sh`（单项）
+ `57f_topk_pool1_short.sbatch`（1 核 4 小时、最易回填的形状）。
`69_samfeo_subchunk.sbatch` + `70_samfeo_merge.sbatch` 是 SAMFEO 的子块加速，
其合法性先用「前 5 题单独跑 vs 整块跑」证明了 **5/5 逐字节相同** 才启用。
