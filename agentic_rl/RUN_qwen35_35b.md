# 怎么跑：Qwen3.5-35B-A3B + LoRA 的 RNA 设计 agentic RL

> **模型用 Qwen3.5-35B-A3B（`Qwen/Qwen3.5-35B-A3B`）。** 不要用 Qwen4-35B-A3B：
> 那个模型训练太慢（同样一步 77 分钟，这个 45 分钟），已经弃用。它的脚本 `train_rfam_qw4_2card_lora.sh` 只作参考，不要跑。

环境还没装的话，先看 `env/README_qw4rl.md`（第 2 步就是下这个模型）。卡数不限，2 卡、8 卡都行，脚本会自动用本机所有可见的 GPU。

**只用这一个脚本：`agentic_rl/train_rfam_qw35_lora.sh`。** 所有默认值都已经定好，正式跑不需要额外传参数。

## 1. 正式训练

```bash
cd /root/RNA-secondary-structure
OUT=$PWD/agentic_rl/runs/qw35_main \
  nohup bash agentic_rl/train_rfam_qw35_lora.sh > /root/logs/qw35_main.log 2>&1 &
```

- **`OUT` 一定要写死一个目录。** 不写的话会按启动时间自动命名，中断后再跑就成了一个新实验，续跑不上。
- **中断后续跑**：用**同一个 `OUT`** 再执行同样的命令，会自动从 `OUT/ckpt` 里最新的存档继续（verl 的 `resume_mode=auto`）。
- **只用部分卡**：设 `CUDA_VISIBLE_DEVICES=0,1,2,3`，脚本按可见卡数自动配置。也可以直接设 `NGPUS=4`。
- **停止训练**：杀掉 `main_ppo` 进程，再执行 `/root/venvs/qw4rl/bin/ray stop --force`，然后用 `nvidia-smi` 确认显存已经释放。

## 2. 先跑冒烟测试（推荐，约 12 分钟）

换机器或者改过代码以后，先跑 1 步小规模测试，确认整条链路能跑通：

```bash
OUT=$PWD/agentic_rl/runs/qw35_smoke SMOKE=1 TRAIN_BS=8 MINI_BS=4 STEPS=1 SAVE_FREQ=-1 \
  bash agentic_rl/train_rfam_qw35_lora.sh > /root/logs/qw35_smoke.log 2>&1
grep -a "step:1 " /root/logs/qw35_smoke.log | tr ' ' '\n' | grep -E "timing_s/(gen|update_actor|step):|score/mean"
```

日志里出现 `step:1` 这一行就说明跑通了。冒烟模式会自动关掉测试，免得多花半小时。

## 3. 默认配置（都写在脚本里，2026-12-10 定下的）

| 项 | 值 | 环境变量 | 说明 |
|---|---|---|---|
| 模型 | `/root/models/Qwen3.5-35B-A3B` | `MODEL` | |
| 数据 | `agentic_rl/data/verl_rfam_rl`，训练集 52216 题，长度 30 到 400 nt | `DATA` | 已在 git 里 |
| 每步题数 | 128 题 × 8 条 = 1024 条 | `TRAIN_BS` / `ROLLOUT_N` | DAPO 过滤整组同分的题，每步实际抽 192 题（`GEN_BS` = 1.5 × 128） |
| mini batch | 32 题 | `MINI_BS` | 一步更新 4 次 |
| 步数 | 272 步（约 1 个 epoch） | `STEPS` | |
| 存档 | 每 20 步存一次（和测试同步），只存 LoRA adapter，存在 `OUT/ckpt/global_step_<N>/` | `SAVE_FREQ` / `MAX_CKPT_KEEP` | 默认不删旧存档；`MAX_CKPT_KEEP=3` 只留最近 3 个 |
| **测试** | **开训前跑一次，之后每 20 步一次** | `VAL_BEFORE` / `TEST_FREQ` | 4 个 benchmark，见第 4 节 |
| LoRA | rank 32，alpha 64，all-linear，学习率 1e-5 | `LORA_RANK` / `LORA_ALPHA` / `LR` | |
| 多轮协议 | 最多 100 轮，回复最多 20000 token（含工具返回），开思考模式 | `MAX_TURNS` / `MAX_RESPONSE` / `THINKING` | |
| 工具 | 7 个：`pair_table`、`energy_of`、`energy_breakdown`、`fold`、`ensemble`、`mutate`、`seed` | `SEED_TOOL=0` 去掉 `seed` | 工具调用格式是 `qwen3_coder`（XML） |
| 奖励 | 最后一个候选序列的 MFE 和目标结构能量相同时，得目标结构的概率 p；否则 0 分 | | `agentic_rl/verl_rna/reward.py` |
| 训推纠偏 | rollout correction bypass + seq_mean_k3，阈值 0.5 | `RC` / `RC_RS_THRESHOLD` | |
| 卡数 | 本机所有可见的 GPU | `NGPUS` | 生成和训练共用这些卡（colocate） |
| 生成 | 每张卡一个 vLLM 引擎（TP=1） | `ROLLOUT_TP` | |
| 训练 | FSDP2 + Ulysses SP，**SP 默认等于卡数**（DP=1） | `SP` | 卡数必须能被 SP 整除 |
| vLLM 显存比例 | 0.9 | `GPU_MEM_UTIL` | |
| MTP 投机解码 | 开，每步猜 4 个 token | `MTP` / `MTP_K` | |
| 训练时每个 micro batch 的 token 预算 | 98304，指每张卡。一个 micro batch 总共最多 98304 × SP 个 token，切到 SP 张卡上（2 卡时实测约 16.5 万 token） | `PPO_MAX_TOKEN_LEN` | 显存峰值约 71 GB |
| 训练侧注意力 | flash_attention_2 | `ATTN_IMPL` | 备选 `torch_varlen` |
| 日志 | 只打控制台 | `LOGGER='["console","wandb"]' WANDB_MODE=online` 开 wandb | |

## 4. 测试（4 个 benchmark）

| 测试集 | 题数 | 长度（nt） | 文件 |
|---|---|---|---|
| Eterna100 V1 | 100 | 12 到 400 | `data/verl_test/eterna100_v1.parquet` |
| Eterna100 V2 | 100 | 12 到 400 | `data/verl_test/eterna100_v2.parquet` |
| Taneda27 | 27 | 54 到 382 | `data/verl_test/taneda27.parquet` |
| ArchiveII | 1144 | 28 到 234 | `data/verl_test/archiveii.parquet` |

- 这些文件由 `python agentic_rl/harness/make_test_parquet.py` 从 `data/eterna100`、`data/taneda`、`data/archiveii` 生成。prompt、工具、奖励和训练集完全一样。
- Taneda 用 27 题的版本：29 题版本里有一题 451 nt，超出训练用的 400 nt 窗口。
- 每题采 1 条，贪心解码（verl 默认的 `val_kwargs`）。要多采几条就设 `VAL_N`。
- **指标按测试集分别报告**（每个测试集各有一组）：
  - `val-core/test/<集合名>/reward/mean@1`：平均奖励，也就是平均 p(target)；
  - `val-aux/test/<集合名>/solved/mean@1`：MFE 命中率。
  - 集合名是 `eterna100_v1`、`eterna100_v2`、`taneda27`、`archiveii`。
- 每题的完整轨迹在 `OUT/val_rollouts/<步数>.jsonl`。
- **耗时**：一次测试共 1371 题，生成量和一步训练差不多，2 卡约 30 分钟，卡越多越快。其中 ArchiveII 占 83%。

看测试结果：

```bash
grep -a "val-core\|val-aux/test/.*/solved" /root/logs/qw35_main.log | tail -1 | tr ' ' '\n' | grep -E "val-core|solved/mean"
```

## 5. 输出在哪

| 内容 | 位置 |
|---|---|
| 完整日志 | 启动时重定向的文件（上面的例子是 `/root/logs/qw35_main.log`），`OUT/train.log` 里也有一份 |
| 每步的全部轨迹 | `OUT/rollouts/<步数>.jsonl`，字段有 input、output、gts（目标结构）、score |
| LoRA 存档 | `OUT/ckpt/global_step_<N>/` |
| hydra 配置 | `OUT/hydra/` |

看每一步的关键指标：

```bash
grep -a "step:[0-9]* " /root/logs/qw35_main.log | tail -1 | tr ' ' '\n' | \
  grep -E "timing_s/(gen|update_actor|update_weights|step):|critic/score/mean|response_length/(mean|clip_ratio)|num_turns/mean|filter_groups|k3_kl|max_memory_allocated"
```

## 6. 预期速度和资源（128/32 实测，2026-12-10）

| 项 | 数值 |
|---|---|
| 一步总耗时 | 约 45 分钟 |
| 其中生成 | 约 31 分钟 |
| 其中 update actor | 约 14 分钟 |
| 其中同步权重 | 约 30 秒 |
| 1 个 epoch（272 步） | **约 8.5 天**，另加测试 14 次 × 约 30 分钟 ≈ 7 小时 |
| 训练显存峰值 | 57 GB（预算 49152 时）；改成 98304 后约 71 GB |
| 第 1 步的初始指标 | 得分 0.574，平均回复 11100 token，30% 被 20k 上限截断，平均 40 轮 |

**注意**：
- 上表都是 **2 × B200** 上测的。8 卡时生成和训练都会快很多，但还没实测过；SP=8 也只做过理论检查（注意力头数能整除），没有在 8 卡上验证过数值。正式跑之前建议先跑一次冒烟。
- **8 卡对主机内存要求更高**：每个推理引擎睡眠时会把一份完整权重（约 67 GB）放到主机内存，8 个引擎就是约 540 GB，再加上训练侧的模型分片。**建议主机内存 ≥ 1 TB。**
- 上表是 MTP_K=3、token 预算 49152 时测的。现在的默认值是 MTP_K=4、预算 98304，这个组合还没完整跑过一步，正式训练的第 1 步就当作验证。
- 第 1 步会比后面慢 1 到 2 分钟，因为要首次编译 kernel。

## 7. 已知问题和还能优化的地方

1. **生成是瓶颈（约占 70%），主要原因是前缀缓存命中率低。**
   - 实测命中率只有 26%。vLLM 每秒要重算约 5.5 万个上下文 token，而真正的生成只有约 9 千 token/s。
   - 原因推测：KV 显存满了（占用 98% 以上），轨迹在两轮之间排队时，它的缓存被别的请求挤掉了。
   - 可以试的方向：优先级调度，让先开始的轨迹优先跑完。verl 支持给 vLLM 请求设置 `priority`。测试工具已经写好：`env/verify/qw35_gen_bench.sh` 配合 `--scheduling-policy priority` 和 `--priority`。
2. **很多轨迹不交卷。** 模型常常一直 `mutate` → `fold` → `ensemble`，直到撞上 2 万 token 上限。奖励取的是"最后一个候选"，所以截断前最后一次改坏了就是 0 分。这一点交给 RL 自己学，奖励没改。
3. **token 预算对训练速度影响很小。** 49152、98304、147456 三档的单 token 速度相差在几个百分点以内。update 的时间大头在固定开销：在 CPU 和 GPU 之间搬模型，每次 18 到 25 秒，一次 update 要搬好几次；优化器一步约 11 秒。
4. **MTP 有用。** 关掉后生成速度慢 21%。

## 8. 相关文件

| 文件 | 作用 |
|---|---|
| `agentic_rl/train_rfam_qw35_lora.sh` | **入口**：模型、资源、并行方式 |
| `agentic_rl/train_rfam_2b.sh` | 被入口调用：算法参数、数据、工具、奖励、DAPO 过滤 |
| `agentic_rl/verl_rna/tools.py`、`tool_config.yaml` | 工具在 verl 里的实现和声明（由 `gen_tool_config.py` 生成） |
| `agentic_rl/harness/rna_tools.py` | 工具的具体逻辑（折叠、能量、mutate、seed、长度出错时的定位） |
| `agentic_rl/verl_rna/reward.py` | 奖励 |
| `agentic_rl/harness/make_test_parquet.py` | 生成 4 个测试集的 parquet |
| `agentic_rl/train_rfam_qw4_2card_lora.sh` | 旧的 Qwen4 版本，已经弃用，仅作参考 |
