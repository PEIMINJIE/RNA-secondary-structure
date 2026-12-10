# 环境：Qwen3.5-35B-A3B 的 agentic RL（venv `qw4rl`）

> **训练用的模型是 Qwen3.5-35B-A3B（Hugging Face `Qwen/Qwen3.5-35B-A3B`）。** 下载命令见第 2 节第 2 步。
> 不要用 Qwen4-35B-A3B：它已经弃用，太慢。

这一份只讲 **Qwen3.5-35B-A3B + LoRA 的 RL 训练**用的环境（2026-12-10 实测可用）。
2B / 9B / 27B 那套旧环境（`qw35`、`verl`、`rnad_eval`）见同目录的 `README.md`，两者互不影响。
怎么启动训练见 `agentic_rl/RUN_qwen35_35b.md`。

> 环境名叫 `qw4rl` 是历史原因：它最初是给 Qwen4-35B-A3B 建的，后来主线换成了 Qwen3.5-35B-A3B，环境原样沿用。

## 1. 机器要求

| 项 | 实测用的 | 要求 |
|---|---|---|
| GPU | 2 × NVIDIA B200（sm_100，每张约 180 GB） | 2 张或更多（8 卡也行，脚本自动适配）。flash-attn、causal-conv1d 按本机架构现场编译 |
| 驱动 | 595.112.07（支持到 CUDA 13.2） | 至少支持 CUDA 13.0（torch 是 cu130） |
| nvcc | 13.2，在 `/usr/local/cuda` | 主版本必须是 13，和 torch 的 CUDA 版本一致 |
| 主机内存 | 3 TB | **2 卡建议 ≥ 512 GB，8 卡建议 ≥ 1 TB**。训练时每个推理引擎睡眠，会把一份完整权重（约 67 GB）放到主机内存；生成时，训练侧的模型分片也要搬到主机内存 |
| CPU | 288 核 | 工具调用（ViennaRNA 折叠）在 CPU 上跑，核越多越好 |
| 磁盘 | — | 模型 67 GB；每一步的轨迹 dump 约 35 MB |
| 软件 | Ubuntu 24.04，uv，git，curl | 要能连外网（PyPI、vLLM 的 wheel 站、GitHub、Hugging Face） |

## 2. 安装（3 步）

```bash
cd /root/RNA-secondary-structure

# 1) 建环境：约 20 分钟，其中编译 causal-conv1d 约 8 分钟、flash-attn 约 3 分钟
bash env/install_qw4rl.sh
#    会自动做这些事：
#    - 取 verl v0.10.0（锁定 commit 769b3e6），打本地补丁 env/patches/verl-0.10.0-local.patch，放到 /root/venvs/src/verl-0.10.0
#    - 装 vLLM nightly（锁定 0.35.0rc1.dev563+g087f3bfe3）、torch 2.14.0+cu130、transformers 5.26.0
#    - 装 flash-linear-attention 0.6.1；现场编 causal-conv1d 1.7.0 和 flash-attn 2.8.3
#    - 以可编辑方式装 verl，最后自检

# 2) 下模型：67 GB，锁定 revision
/root/venvs/qw4rl/bin/hf download Qwen/Qwen3.5-35B-A3B \
    --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a --local-dir /root/models/Qwen3.5-35B-A3B

# 3) 体检（要 GPU，见第 5 节）
/root/venvs/qw4rl/bin/python env/verify/qw35_format_check.py
torchrun --nproc_per_node=2 env/verify/qw35_varlen_equiv.py --attn flash_attention_2
```

- 环境默认装在 `/root/venvs/qw4rl`，模型默认放在 `/root/models/`。要换位置就设 `VENV_ROOT`，训练时用 `MODEL=` 指定模型目录。
- `/root/venvs/qw4rl` 已经存在时，安装脚本会直接退出，不会覆盖。
- 实测可用的完整包列表在 `env/locks/qw4rl.txt`。

## 3. 关键版本

| 包 | 版本 | 说明 |
|---|---|---|
| Python | 3.12（uv 管理） | |
| torch | 2.14.0+cu130 | 由 vLLM nightly 决定 |
| vllm | 0.35.0rc1.dev563+g087f3bfe3 | 锁定到具体 nightly。权重热更新这条路径对版本很敏感，**不要随便升级** |
| transformers | 5.26.0 | |
| verl | 0.10.0 + 本地补丁 | 用 `--no-deps` 安装，越过它自己钉死的 vllm / transformers 版本 |
| flash-attn | 2.8.3（现场编译） | 训练侧注意力，`attn_implementation=flash_attention_2` |
| flash-linear-attention | 0.6.1 | Gated DeltaNet 层，支持打包序列和 Ulysses SP（`cp_context`） |
| causal-conv1d | 1.7.0（现场编译） | 短卷积，打包序列要靠它隔开 |
| ViennaRNA | 2.8.0 | 工具和奖励 |
| peft / ray | 见 `env/locks/qw4rl.txt` | |

## 4. verl 的本地补丁

补丁共改 10 个文件，每处都带 `[local patch]` 标记，逐条说明见 `env/fetch_verl010.sh` 开头的注释。

**对 Qwen3.5 起作用的：**
- `qwen3_5.py`：transformers 5.26 删掉了 `Qwen3_5CausalLMOutputWithPast`，不改的话 import 直接报错。
- `vllm_rollout/utils.py`：设 `VERL_MTP_DRAFTER_SYNC=0` 时，MTP 草稿层用磁盘上的权重，不随 actor 同步。训练侧的模型本来就不含 MTP 层，不加这个，权重同步会报 "did not load 25 parameters"。
- `transformer_impl.py`：
  - LoRA 合并导出时不做原地合并（`VERL_LORA_MERGE_OUT_OF_PLACE=1`）；
  - 计时日志（`VERL_MB_TIMING=1` 才打）。
- `tool_agent_loop.py`：每条轨迹的计时日志（`VERL_AGENT_TIMING=1` 才打）。

**其余是 Qwen4 专用的**：按 model_type 判断，Qwen3.5 不会触发。

改了 verl 源码之后，要重新生成补丁，并确认它在干净的 v0.10.0 上能打上、打完和源码逐文件一致。具体做法参照 `env/fetch_verl010.sh`。

## 5. 体检脚本

| 脚本 | 查什么 | 通过条件 | 用时 |
|---|---|---|---|
| `env/verify/qw35_format_check.py` | chat 模板、多轮拼接、工具调用解析、奖励取最终序列 | 全部通过：verl 拼出的 token 和官方模板逐个一致，`qwen3_coder` 解析器取出的工具名和参数都对 | CPU，约 30 秒 |
| `env/verify/qw35_varlen_equiv.py` | 打包多条序列 + Ulysses SP 的前向和反向，与逐条单独计算对比 | SP=1、2 都输出 PASS；加 `--leak`（故意让序列串味）必须输出 FAIL | 1 到 2 卡，约 1 分钟 |
| `env/verify/qw35_gen_bench.sh` | 推理引擎的生成吞吐、前缀缓存命中率、MTP 接受率（用真实轨迹重放） | 只用来测速，没有通过线 | 1 卡，约 10 分钟 |

`qw35_varlen_equiv.py` 要用 torchrun 启动：
- SP=1：`torchrun --nproc_per_node=1 env/verify/qw35_varlen_equiv.py --attn flash_attention_2`
- SP=2：`torchrun --nproc_per_node=2 env/verify/qw35_varlen_equiv.py --attn flash_attention_2`

## 6. 坑（都是实际踩过的）

1. **单独起 vLLM（不经过 verl）要先把 venv 的 bin 加进 PATH。**
   - 做法：`source /root/venvs/qw4rl/bin/activate`，或者 `export PATH=/root/venvs/qw4rl/bin:$PATH`。
   - 原因：flashinfer 启动时要调用 venv 里的 `ninja` 即时编译 kernel，找不到就会报 `FileNotFoundError: 'ninja'`，引擎起不来。
   - 训练脚本自己会处理这个，不用管。
2. **flash-attn 2.8.3 要改成 C++20 才能编过。** torch 2.14 的头文件用到了 `std::strong_ordering`。安装脚本已经用 `sed` 把 setup.py 里的 `-std=c++17` 改成了 `-std=c++20`。
3. **flash-attn 只编本机的 GPU 架构**（B200 是 `FLASH_ATTN_CUDA_ARCHS=100`）。换了 GPU 型号就要重新编。
4. **训练的第一个 micro batch 很慢，这是正常的。** 第一次运行时 Triton / fla 要即时编译 kernel，可能多花 1 到 2 分钟，之后有缓存。
5. **verl 传给 vLLM 的 `max_num_seqs` 是 256，不是配置打印里看到的 1024。** 实测这个值不影响速度：真正的限制是 KV 显存，每张卡同时只能跑约 190 条长上下文的请求。
6. **用 `pkill -f <模式>` 杀进程时要小心。** 模式会匹配到执行 pkill 的那个 shell 自己的命令行，把它一起杀掉。最好按 PID 杀。
