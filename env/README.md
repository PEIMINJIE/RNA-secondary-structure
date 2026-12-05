# 环境安装

本仓库要用到三个 Python 环境、一套 CUDA 12.8 编译工具和一份模型权重，脚本都在 `env/` 下，按顺序跑就行。
每一步都在 2026-12-05 实测过：

- 机器：2×H200（Hopper，sm_90）。
- 驱动 595.112.07（支持到 CUDA 13.2）。
- 系统：Ubuntu 24.04，uv 0.13.4。

## 0. 快速开始

```bash
git switch env-setup
bash env/install_cuda128.sh      # 需要 root；集群上换成 module load cuda/12.8.1，再设 CUDA128_HOME
bash env/install_rnad_eval.sh    # ViennaRNA 2.8.0，出论文数字用
bash env/install_qw35.sh         # 模型侧，仓库现有训练/推理脚本用的就是它（要现场编 causal-conv1d）
bash env/install_verl.sh         # verl 0.9.1 + vLLM（要现场编 flash-attn 和 causal-conv1d）
bash env/download_model.sh       # Qwen/Qwen3.5-2B（4.5 GB）；WITH_9B=1 时顺带下 9B（19 GB）
bash env/verify/run_all.sh       # 一键体检，约 5 分钟（某台机器第一次起 vLLM 另加约 6 分钟即时编译）
```

- venv 默认装在 `/root/venvs/`，模型默认放在 `/root/models/`，都在仓库外。
- 要换位置就设 `VENV_ROOT`、`MODEL_ROOT`；其余变量见 `env/common.sh`。
- 安装脚本发现目标 venv 已存在时会直接退出，不会覆盖。

用的时候：

```bash
source /root/venvs/qw35/bin/activate   # 会自动把 CUDA_HOME 切到 12.8
source /root/venvs/verl/bin/activate   # 必须激活，见「坑」第 4 条
```

## 1. 三个环境各管什么

| 环境 | Python | 用途 | 关键版本 |
|---|---|---|---|
| `rnad_eval` | 3.11 | ViennaRNA 侧：靶标池、统一验证、评测。**仓库规定唯一有权产出论文数字的环境**（`phase0/DEPLOY.md`） | ViennaRNA **2.8.0**，numpy 2.4.6，scipy 1.17.1，pandas 3.1.2 |
| `qw35` | 3.11 | 模型侧：tokenizer、模板、SFT、仓库自写的 Dr.GRPO。`agentic_rl/` 和 `agentic_sft/` 的 sbatch 里写死的 `PY=/path/to/venvs/qw35/bin/python` 就是它 | torch **2.11.0+cu128**，transformers **5.24.1**，fla-core 0.6.0，causal-conv1d 1.7.0，tilelang 0.1.15，ViennaRNA 2.7.0 |
| `verl` | 3.12 | verl 强化学习（FSDP 训练 + vLLM 采样 + Ray） | verl **0.9.1**（`third_party/verl`，可编辑安装），vllm **0.24.0**，torch **2.11.0**（cu130），transformers 5.9.0，ray 2.58.0，flash-attn 2.8.3，fla-core 0.5.2，causal-conv1d 1.7.0，tilelang 0.1.9，ViennaRNA 2.8.0 |

每个环境的完整包列表在 `env/locks/<环境>.txt`。这些锁文件是从实测可用的环境用 `uv pip freeze` 导出的，安装脚本按它们精确安装。

## 2. 版本是怎么定的

### qw35：和原作者对齐

| 包 | 版本 | 依据 |
|---|---|---|
| torch | 2.11.0+cu128 | `agentic_sft/slurm/05_env_qw35.sbatch` |
| transformers / fla-core / causal-conv1d | 5.24.1 / 0.6.0 / 1.7.0 | `agentic_rl/REPORT_agentic_rl.md` §2 的表 |
| ViennaRNA | 2.7.0 | `harness/rnaenv.py` 的注释：训练 venv 从 system-site-packages 继承来的就是 2.7.0 |

- **构建方式不同，版本相同：** 原作者是在 conda 环境 `rnad_lm` 上叠一层 `venv --system-site-packages`。这里平铺成一个独立 venv。
- **多装了 tilelang 0.1.15：** 在 Hopper 上必须有它，见「坑」第 1 条。原作者在 B200 上跑，碰不到这个问题。

### rnad_eval

- ViennaRNA 2.8.0。原作者用的是 conda 环境，这里改用 uv 加 PyPI 上的 ViennaRNA 轮子。
- 实测：用这个环境重跑 `agentic_rl/harness/make_rl_pool.py`，生成的 `rl_pool_v3` 与仓库存档的 provenance 19/19 个字段一致（`tries 4440`、`drop_seed_solvable 1225`、MFE 折叠次数 5955）。

### verl：照 verl 0.9.1 官方镜像

- **为什么选 0.9.1：** 仓库原来没有装 verl。`REPORT_agentic_rl.md` §2 写了原因：verl 要配套 vllm 和 ray，还得和 torch 2.11.0 对上版本。verl 0.9.1 正好是官方镜像用 torch 2.11 的版本。
- **组合照官方镜像：** 官方镜像 `third_party/verl/docker/Dockerfile.stable.vllm` 是 CUDA 13.0 + Python 3.12 + torch 2.11.0 + vllm 0.24.0 + flash-attn 2.8.3，这里完全一样。
- **唯一不同是 transformers：** 这里是 5.9.0，官方镜像是 5.3.0。原因见下一条。
- **依赖按发布日解析：** 用 `uv pip install --exclude-newer 2026-09-21`（verl 0.9.1 发布次日）解出来，拿到的是发布当时的生态。
  - ViennaRNA 2.8.0 的轮子 2026-11-06 才上传到 PyPI，所以单独放宽到 2026-11-07。
  - 锁文件就是这样解出来、实测可用之后导出的。
- **torch 用 cu130：** qw35 用的是 cu128，这里不同，因为 PyPI 上的 vllm 0.24.0 二进制链接的是 `libcudart.so.13`，只能配 cu130 的 torch。
- **verl 源码放进了仓库：** 在 `third_party/verl`，是上游标签 v0.9.1 的原样副本。它和 PyPI 上的 wheel 只差 2 个 TransferQueue 相关的文件，实际行为一致。细节见 `third_party/README.md`。

## 3. CUDA：两套编译工具并存

| 环境 | torch 的 CUDA | 编译、即时编译要用的 nvcc | 怎么设置 |
|---|---|---|---|
| qw35 | 12.8 | **12.x**，用 `/usr/local/cuda-12.8` | `install_cuda128.sh` 用 apt 装（只装 nvcc 和头文件）。`install_qw35.sh` 把 `CUDA_HOME` 和 `PATH` 写进 `qw35/bin/activate` |
| verl | 13.0 | **13.x**，用 `/usr/local/cuda`（本机是 13.2） | 默认就是 |

- **驱动：** 要支持 CUDA 13.0（因为 verl 环境的 torch 是 cu130）。
- **不要改系统默认的 `/usr/local/cuda`。**
- **哪些地方会用到 nvcc：**
  - 安装时编译 causal-conv1d 和 flash-attn；
  - 运行时 tilelang 即时编译（qw35 和 verl 都有）；
  - 运行时 flashinfer 即时编译（verl 环境里的 vLLM）。
- **nvcc 主版本必须和 torch 的 CUDA 主版本一致：** torch 会拒绝用 13.x 的 nvcc 给 cu128 的 torch 编扩展。

## 4. 坑（都是实际踩过的）

1. **Hopper（H100/H200）上 fla 的反向会报错拒跑。**
   - 报错原文：

     ```
     RuntimeError: Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg (see #640)
     ```

   - 原因：两个环境的 Triton 都是 3.6.0。这是 fla 主动拦下的，不是环境坏了。
   - 解决：装上 tilelang，fla 就会把这个内核换成 TileLang 实现。qw35 显式装了 tilelang 0.1.15；verl 环境里 vllm 已经带了 tilelang 0.1.9。
   - TileLang 运行时要即时编译，所以 nvcc 的版本得对。qw35 的 activate 里已经切到 CUDA 12.8。
   - 实测结果（`verify/gdn_grad_check.py` 和 `verify/kernel_trace.py`）：
     - 两个环境的梯度和 fp32 逐步递推参考实现比，最大相对误差 5.05e-3（通过线是 0.02）；
     - 反向确实跑了 TileLang 内核。
2. **DeltaNet 会悄悄退化。**
   - transformers 5.x 在运行时挑内核：fla 或 causal-conv1d 缺了不会报错，只会悄悄换成纯 PyTorch 实现，慢很多。
   - 光看「能不能 import」判断不了，要用 `verify/kernel_trace.py` 看实际跑了哪些 GPU 内核。
3. **causal-conv1d 和 flash-attn 都要现场编译。**
   - 两者都没有 torch 2.11 的预编译包，所以要现场编。编的时候要加 `--no-build-isolation`，nvcc 主版本要对上。
   - flash-attn 默认只编本机 GPU 的架构，H200 是 sm_90。换成 B200 时要设 `FLASH_ATTN_CUDA_ARCHS=100` 再装。
4. **verl 环境必须先 `source .../verl/bin/activate`。**
   - 原因：vLLM 用的 flashinfer 运行时要即时编译，会调用 venv 里的 `ninja`。
   - 不激活会报 `FileNotFoundError: ... 'ninja'`，vLLM 引擎起不来。
   - 第一次起 vLLM 约 6 分钟（实测 378 秒），之后有缓存。
5. **qw35 里的 ViennaRNA 是 2.7.0，会被仓库拦下。**
   - 这和原作者一致。但仓库的 `harness/rnaenv.py` 遇到不是 2.8.0 的版本会直接报错，除非设了 `RNA_ALLOW_VERSION`。
   - 仓库的 sbatch 会自己探测版本并设好。在 qw35 里手动跑 harness 时，要先 `export RNA_ALLOW_VERSION=2.7.0`。
   - 论文数字只认 rnad_eval（2.8.0）。
6. **verl 跑完最后会打一段报错，可以忽略。**
   - 原文：

     ```
     Exception ignored in atexit callback ... RuntimeError: DataLoader worker (pid …) is killed by signal: Killed.
     ```

   - 它出现在 `Training Progress: 100%` 之后，是进程退出时的清理动作。
   - 判断成败看退出码和日志里的 `step:N` 行。
7. **建 venv 时用 `--managed-python`。** 本机 `/usr/bin` 下还有系统自带的 Python 3.12.3，不一定带编译扩展要用的头文件；uv 自己的 Python 带。安装脚本都加了这个参数。

## 5. 模型

| 仓库里的别名 | Hugging Face | revision | 大小 |
|---|---|---|---|
| `QW3.5-2B` | `Qwen/Qwen3.5-2B`（对话版，不是 `-Base`） | `15852e8c16360a2fea060d615a32b45270f8a8fc` | 4.5 GB，单个 safetensors |
| `QW3.5-9B` | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 19 GB（可选，`WITH_9B=1`） |

- **`download_model.sh` 做了什么：**
  - 按上表固定 revision 下载，并校验 2B 权重的 sha256；
  - 建软链接 `agentic_rl/models/QW3.5-2B` 和 `agentic_sft/models/QW3.5-2B`（仓库脚本默认读这两个路径）；
  - 把这两个目录写进本地的 `.git/info/exclude`，防止误提交。仓库没有 `.gitignore`。
- **2B 的结构：**
  - `Qwen3_5ForConditionalGeneration`，带视觉部分，仓库的 loader 只用文本部分；
  - 24 层，其中 18 层是 Gated DeltaNet 线性注意力，6 层是全注意力；
  - 词表 248,320，许可证 Apache-2.0。
- **transformers 版本：** 需要 5.x。4.57.1 不认 `qwen3_5`。

## 6. 体检：`env/verify/`

`bash env/verify/run_all.sh` 依次跑下面 15 项。加 `--quick` 会跳过最慢的 14、15 两项。
它只用玩具输入，不碰仓库的实验代码和数据。

| # | 环境 | 检查什么 | 通过条件 |
|---|---|---|---|
| 1 / 3 / 8 | 三个都查 | 装的包和 `env/locks/*.txt` 逐行一致 | `diff` 为空 |
| 2 / 4 / 10 | 三个都查 | ViennaRNA 版本 + 折叠 `GGGGAAAACCCC` | 版本对；结构 `((((....))))`，能量 −5.4 |
| 9 | verl | verl 是从 `third_party/verl` 导入的 | 路径对 |
| 5 / 11 | qw35 / verl | `gpu_probe.py`：加载模型，2×1024 训练前向+反向，生成 | 没有快路径退化警告，loss 有限，梯度非零，有输出 |
| 6 / 12 | qw35 / verl | `kernel_trace.py`：profiler 抓前向+反向实际跑的内核 | 有 fla 和 causal-conv1d 的内核；Hopper 上还要有 TileLang 内核 |
| 7 / 13 | qw35 / verl | `gdn_grad_check.py`：fla 分块内核（bf16）对照逐步递推参考实现（fp32） | 输出和 5 个梯度的相对误差都 < 0.02，且没有 NaN |
| 14 | verl | `vllm_probe.py`：vLLM 批量对话 + 带工具声明的对话 | 4 道两位数加法至少对 3 道，且能产出 `<tool_call>` |
| 15 | verl | `verl_smoke/run.sh`：玩具加法数据，GRPO 跑 2 步，开 Dr.GRPO 的两个开关 | 退出码 0，日志里有 2 个 `step:` |

第 15 项覆盖了 verl 的整条链路：

- Ray 启动；
- FSDP 训练；
- vLLM 采样；
- 权重同步；
- 奖励和优势估计。

Dr.GRPO 的两个开关是 `algorithm.norm_adv_by_std_in_grpo=False` 和 `actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm`。实测 2 步用时 180–220 秒。

## 7. 文件一览

```
env/
├── README.md               本文
├── common.sh               路径变量：VENV_ROOT / MODEL_ROOT / MODEL_DIR / CUDA128_HOME / CUDA13_HOME
├── install_cuda128.sh      apt 装 CUDA 12.8 的 nvcc 和头文件，装到 /usr/local/cuda-12.8（需要 root）
├── install_rnad_eval.sh
├── install_qw35.sh
├── install_verl.sh
├── download_model.sh       下载 Qwen/Qwen3.5-2B（可选 9B），建 models/ 软链接
├── locks/                  三个环境的完整包列表（uv pip freeze）
└── verify/
    ├── run_all.sh          一键体检
    ├── gpu_probe.py  kernel_trace.py  gdn_grad_check.py  vllm_probe.py
    └── verl_smoke/         run.sh + make_toy_data.py
third_party/
├── README.md               verl 源码的来历、和 PyPI 版的差异、怎么改或升级
└── verl/                   verl v0.9.1 源码（Apache-2.0）
```

## 8. 改了环境之后

- 加包或换版本后，重新导出锁文件，保留文件开头的注释行：

  ```bash
  uv pip freeze --python /root/venvs/<环境>/bin/python
  ```

  verl 环境导出时要去掉 `-e` 那一行，因为 verl 自己不进锁文件。
- 再跑一遍 `bash env/verify/run_all.sh`。
