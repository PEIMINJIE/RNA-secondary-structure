#!/usr/bin/env bash
# 2B agentic RL（verl 0.9.1 + vLLM，2×H200）。Dr.GRPO 不除 std + DAPO clip-higher + token-mean。
#
# 用法:
#   SMOKE=1 bash agentic_rl/train_rfam_2b.sh     # 冒烟：batch 32、2 步，几分钟
#   bash agentic_rl/train_rfam_2b.sh             # 正式：batch 1024 / mini 256
#
# 算法开关（对着 handoff §6.1 / DAPO 逐条）:
#   Dr.GRPO 修正①  norm_adv_by_std_in_grpo=False   优势不除组内 std
#   DAPO Clip-Higher clip_ratio_high=0.28 > low 0.2
#   DAPO token-mean  loss_agg_mode=token-mean
#   DAPO 去 KL       use_kl_loss=False, kl_coef=0
#
# 🚨 custom_reward_function 有两个键，必须都传:
#   custom_reward_function.*         → naive reward manager（同步通路）
#   reward.custom_reward_function.*  → reward_loop（多轮 + mode=async 走这条）
#   只传顶层那个的话，异步通路按 data_source 查内置注册表，报
#   NotImplementedError: Reward function is not implemented for data_source=...
#   而整个进程仍然 exit 0、一个 step 都不打印（2026-12-05 冒烟踩到）。
# 🚨 两条踩过的坑:
#  1) 杀训练要用 `ray stop --force`，不能 pkill -f main_ppo —— 后者只杀父进程，
#     Ray 起的 vLLM engine 会变孤儿并继续抱着 85% 显存，下一次启动就报
#     "Free memory on device cuda:0 (16.78/139.8 GiB) ... less than desired (0.85, 118.83 GiB)"。
#  2) multi_turn.format 必须是 qwen3_coder，不能用默认的 hermes。
#     hermes 按 JSON 解析 <tool_call> 里的内容，而 Qwen3.5 的模板发的是 XML
#     (<function=fold><parameter=sequence>)，于是每个调用都报
#     "Failed to decode tool call: Expecting value: line 2 column 1" 并被整条丢掉 ——
#     工具实际上全程没生效，但训练照跑不报错（2026-12-06 smoke6 踩到）。
#     verl 的 Qwen3XMLToolParser docstring 明写支持 qwen3_coder/qwen3.5。
#  3) 跑着的时候别改这个脚本 —— bash 增量读文件，会按旧偏移读到行中间执行出垃圾。
#  4) filter_overlong_prompts_workers 默认从 32 降到 4（2026-12-06）。
#     HuggingFace datasets 的 filter(num_proc=N) 会给每个 worker 复制一份数据集
#     并各自建一份分词器。train.parquet 只有 22.6 MB，32 个进程纯属浪费，
#     而且在 --mem 受限的作业里直接 OOM —— 作业 54462636 就是这么死的：
#     显存全程 4 MiB（模型一次都没加载），OOM 发生在数据过滤那一步。
#     内存紧的时候设 FILTER_WORKERS=1。
#  5) hydra.run.dir 显式指到 $OUT —— 默认是 ./outputs/<日期>/<时间>/，相对当前目录，
#     而当前目录是仓库根目录：每跑一次就在仓库里多一个带完整解析配置的输出目录。
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$PKG")
source "${VENV_ROOT:-/root/venvs}/${VENV_NAME:-verl}/bin/activate"   # 必须激活：flashinfer 即时编译要 venv 里的 ninja（VENV_NAME 默认 verl）

MODEL=${MODEL:-/root/models/Qwen3.5-2B}
[ -e "$MODEL" ] || { echo "❌ 找不到模型目录 $MODEL —— 用 MODEL= 指到权重目录" >&2; exit 1; }
DATA=${DATA:-$PKG/data/verl_rfam}        # 全池。干净池（剔掉脚手架自解）是 verl_rfam_hard
OUT=${OUT:-$PKG/runs/rfam_2b_$(date +%m%d_%H%M)}
NGPUS=${NGPUS:-2}

# ---- 靶标窗口与长度预算（两者必须配套，仓库记过「池建到 450、命令行写 70，前面全白做」）
MAX_STRUCT_LEN=${MAX_STRUCT_LEN:-400}
MAX_PROMPT=${MAX_PROMPT:-2048}            # 实测 400 nt 靶标 prompt 1582 tok
MAX_RESPONSE=${MAX_RESPONSE:-8192}        # 含工具返回；400 nt 最坏情况 6416 tok
MAX_TURNS=${MAX_TURNS:-4}
MAX_PARALLEL=${MAX_PARALLEL:-4}           # 历史 ~30% 的轮次是多调的，96% ≤4
# SEED_TOOL=0 -> 不给 seed 工具（scaffold=none 对照），见 rna_tools.seed_sequence 的 docstring
if [ "${SEED_TOOL:-1}" = 1 ]; then TOOL_CONFIG=tool_config.yaml; else TOOL_CONFIG=tool_config_noseed.yaml; fi
MAX_TOOL_RESP=${MAX_TOOL_RESP:-4608}      # 单位是**字符**（verl 按 len(str) 截，见 tool_agent_loop.py）。完整版 pair_table（unpaired 不再截到 60 个，2026-12-09）在训练集最长 1816 字符、2.3% 超过旧值 1152；4608 覆盖全部（energy_breakdown 自截到 4000 字符 + 表头，最长 ~4080）

# ---- batch
if [ "${SMOKE:-0}" = 1 ]; then
  # 冒烟：步数少、不跑 val；batch 仍可用 TRAIN_BS / MINI_BS 覆盖
  TRAIN_BS=${TRAIN_BS:-32}; MINI_BS=${MINI_BS:-32}; STEPS=${STEPS:-2}
  VAL_BEFORE=False; TEST_FREQ=-1
  # ── 冒烟**不再**削减回合数和响应预算（2026-12-07 改回正式值）──────────────
  # 之前这里把 SMOKE 下的预算砍成 max_response_length=3072 / max_assistant_turns=2，
  # 理由是「生成太慢、一步跑不完」。那个诊断是错的，砍预算反而是慢的**原因**：
  #
  #   reward 是稀疏的 —— 最终候选的 MFE 命中靶标才有分，否则 0（verl_rna/reward.py）。
  #   模型的惯常走法是 pair_table -> fold -> 交 <seq>，至少 3 个 assistant 回合。
  #   只给 2 回合时两回合都花在工具调用上，没有机会交答案 -> 0 分。
  #   作业 54492286 落盘的 160 条样本：116 条 0 分，其中 107 条恰好是 2 次工具调用收尾。
  #   一组 n 条全 0 分 -> std==0 -> 被 DAPO filter_groups 整组剔除重采。
  #   实测每步剔除 1291~2145 条才凑够 32 条（剔除率 97.6%~98.5%），
  #   一步 37~62 分钟里 97% 是在生成被扔掉的样本。
  #
  # 「finished 一直是 0」也不是吞吐问题：进度行里的 finished 数的是**通过过滤的组**，
  # 不是生成完的 episode，被剔除的组不计入。
  #
  # 所以 SMOKE 只缩 batch 和步数，**每条样本的协议（回合数 / 长度预算）必须和正式跑一致**，
  # 否则冒烟测的是另一个任务。确实要缩，调用方显式传 MAX_RESPONSE= / MAX_TURNS=。
  # 打开 vLLM 的吞吐统计（verl 默认 disable_log_stats=True，所以之前日志里
  # 一行 `Avg generation throughput` 都没有，等于把唯一的吞吐表拆了）。
  DISABLE_LOG_STATS=${DISABLE_LOG_STATS:-False}
else
  TRAIN_BS=${TRAIN_BS:-1024}; MINI_BS=${MINI_BS:-256}; STEPS=${STEPS:-200}
  VAL_BEFORE=${VAL_BEFORE:-True}; TEST_FREQ=${TEST_FREQ:-10}
fi
DISABLE_LOG_STATS=${DISABLE_LOG_STATS:-True}
ROLLOUT_N=${ROLLOUT_N:-8}
# DAPO Dynamic Sampling：std==0 的组被丢掉并重采，所以要多生成一些备用
GEN_BS=${GEN_BS:-$((TRAIN_BS * 3 / 2))}
MICRO_BS=${MICRO_BS:-1}                   # 8192+ token 的序列，每卡一条
SP=${SP:-2}                               # ulysses sequence parallel，切长序列

# ---- 下面几项原先写死在命令行里，这里提成变量；**默认值与原来逐字相同**，
#      不设环境变量时行为完全不变。提出来是为了让 1 卡 / 大模型 / LoRA 的变体
#      只改环境变量，不另抄一份脚本（抄一份就会分叉）。
FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp}       # fsdp（FSDP1，verl 默认）| fsdp2。见 LAYERED_SUMMON 段
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}        # vLLM 占显存比例。colocate 模式下这张卡上还有
                                          # 一份 FSDP 权重，模型一大就必须往下调，否则启动即 OOM
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}      # rollout 时把 FSDP 权重搬到主机内存
OPT_OFFLOAD=${OPT_OFFLOAD:-True}          # 优化器状态搬到主机内存
                                          # ⚠️ 这两项换来的是「主机内存 ≥ 一份权重」。27B bf16
                                          #    是 52 GB，主机额度不够时必须关掉（显存够就关）
# ⚠️ 这里必须是 JSON 式双引号。原来写的是 ['"'"'console'"'"']（bash 的嵌引号写法），
# 展开后值里**带着单引号**，hydra 解析成一个名叫 'console'（含引号）的后端，
# verl 在 tracking.py:71 断言 "'console' is not supported" 直接挂
# —— 作业 54469765 就死在这，而且是在 vLLM 全起来之后才挂，白烧 4 分钟。
LOGGER=${LOGGER:-'["console"]'}            # 原值。要同时写 wandb：LOGGER='["console","wandb"]'
# colocate 下 vLLM 的「睡眠」会把权重搬到**主机内存**（vLLM sleep level 1 的定义：
# 权重 offload 到 CPU、KV cache 丢弃）。verl 在 COLOCATED 分支里把 level 写死成 1
# （vllm_async_server.py:860），LoRA 下 HYBRID 分支算出来的也是 1
# （_resolve_sleep_level: lora_as_adapter -> 1），所以**躲不开**：
#   2B 要多占 4.3 GB 主机内存，27B 要多占 52 GB。
# 作业 54469218 就是在这一步被 OOM 杀的：vLLM engine 已经完全起来（显存 104 GiB），
# 日志打完 "checkpoint engine manager initialized"（它后面紧跟 "sleep all replicas"），
# anon 从 19.2 冲到 20.7/24 GiB 然后 2 次 oom_kill。
# free_cache_engine=False 直接关掉睡眠：主机内存不再被搬进来，代价是 vLLM 全程占着
# 显存，训练时 FSDP 要和它共存 -> 用 GPU_MEM_UTIL 给 vLLM 留小一点。
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-}
EXP_PREFIX=${EXP_PREFIX:-rfam_2b}         # 实验名前缀，换模型时覆盖
# verl 的 val_kwargs 用 SamplingConfig 的默认值，其中 **n 默认是 1**。
# n=1 的话训练中的验证每个靶标只采 1 条候选 → Top-5 / Top-10 没有定义，
# 协议里的 Score = 0.5·Top-1 + 0.3·Top-5 + 0.2·Top-10 算不出来。
# 这里显式写出来（默认 1，和原来等价），要按协议评估就设 VAL_N=10。
VAL_N=${VAL_N:-1}
# 学习率。1e-6 是**全参数** RL 的量级（原值，没动）。
# ⚠️ 换成 LoRA 时这个值偏低两个量级：LoRA 只有百分之一量级的可训参数，
#    常用 1e-5 ~ 5e-5。照 1e-6 跑 LoRA 很可能学不动。换法：LR=2e-5
LR=${LR:-1e-6}

# ---- 折叠预算：暂不约束（2026-12-08 决定：先把模型练好，同预算可比性以后再说）。
#   原来这里断言 max_turns × max_parallel × 1.0 < budget(30)，保证工具层不切断也不会超预算。
#   现在工具层仍不切断（tools.py budget=None），花费只记在 reward 的日志字段 charged 里，不影响分数。
#   以后要恢复同预算对比：在 verl_rna/tools.py 里按轨迹共享 ToolSession 并在工具层切断。

[ -f "$DATA/train.parquet" ] || python -I "$PKG/harness/make_verl_parquet.py" \
  --pool "$PKG/data/rl_pool_rfam" --out "$DATA" --max-struct-len "$MAX_STRUCT_LEN"

mkdir -p "$OUT"
export PYTHONPATH="$REPO:$PKG/harness:${PYTHONPATH:-}"   # 让 agentic_rl.verl_rna.tools 可导入
# reward 口径：R = p(target|final_seq) 若 MFE 命中靶标，否则 0 —— R ∈ [0,1]
#   不交 / 长度不对 / 含非 ACGU / 折错，全是 0 分。
#   工具花费、空转轮数、非法调用都不进 R，只记进 rollout dump 的日志字段。
#   详见 verl_rna/reward.py 的 docstring。该版 reward 没有可调权重，不需要环境变量。
export VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false

echo "[run] $OUT | batch $TRAIN_BS × n$ROLLOUT_N = $((TRAIN_BS*ROLLOUT_N)) 条/步 | mini $MINI_BS prompt"
echo "[run] 靶标 ≤$MAX_STRUCT_LEN nt | prompt $MAX_PROMPT | response $MAX_RESPONSE（含工具返回）"

# ---- LoRA（可选）
# 不设 LORA_RANK 时一项都不传 → verl 默认 lora_rank=0 →
# workers/engine/fsdp/transformer_impl.py 里 _is_lora = lora_rank > 0 为假 → 全参数训练。
# 这是原脚本的行为，没动。设了 LORA_RANK>0 才追加下面几项。
LORA_ARGS=()
if [ "${LORA_RANK:-0}" -gt 0 ]; then
  LORA_ARGS+=(actor_rollout_ref.model.lora_rank="$LORA_RANK")
  LORA_ARGS+=(actor_rollout_ref.model.lora_alpha="${LORA_ALPHA:-$((LORA_RANK * 2))}")
  LORA_ARGS+=(actor_rollout_ref.model.target_modules="${LORA_TARGETS:-all-linear}")
  # 下面两项是 verl 侧 LoRA 的硬性前提，不是可选调优（docs/advance/ppo_lora.rst:197-198）：
  #   load_format=safetensors  vLLM 直接从 safetensors 预载基座，之后每步只同步 adapter
  #   layered_summon=True      同步 adapter 时按层汇聚 FSDP 分片，削掉显存尖峰。
  #                            fsdp_utils.py:728 明写它要求「基座已在 vllm 里预载」，
  #                            所以必须和上面那条一起开，单开会报错。
  LORA_ARGS+=(actor_rollout_ref.rollout.load_format=safetensors)
  # layered_summon（同步 adapter 时按 FSDP 单元逐个汇聚）。默认关，LAYERED_SUMMON=1 打开。
  # 它要求基座已在 vllm 预载（fsdp_utils.py：`if not base_sync_done: raise`），
  # 即依赖上面的 load_format=safetensors。
  #
  # 它要解决的问题（作业 54492286 实测）：不开时同步走 `get_peft_model_state_dict(peft_model)`
  # -> 整个模型的 `state_dict()`。**FSDP1** 的 post-state-dict hook 会在显存里把每个参数
  # 克隆一遍（含冻结的基座），克隆完才按名字筛出 lora_。27B 就是为了取 ~1 GiB 的 adapter
  # 先在卡上多要 52 GiB；colocate 下 vLLM 没睡、占着它那一半，于是
  # FSDP 96.58 + vLLM 81.70 = 178.28 / 178.35 GiB，最低只剩 1.38 MiB，
  # 每步 ~240 条 `Failed to clone() tensor ... CUDA out of memory`（全程 1457 条）。
  #
  # ⚠️ 但 **FSDP1 + 单卡时 layered_summon 开不了**（作业 54535038，启动 13 分钟后死在第一次
  # update_weights）：verl 的 LoRA wrap policy 把每个 lora_A / lora_B 叶子单独包成 FSDP 单元，
  # 而 `layered_summon_lora_params` 的预检查找的是「单元内参数名里含 lora_」—— 叶子单元里
  # 参数名只是 `weight` / `_flat_param`，于是全部被跳过、返回空 -> 走回退分支
  # `summon_full_params(offload_to_cpu=True)` -> 单卡是 NO_SHARD ->
  # `NotImplementedError: offload_to_cpu=True and NO_SHARD is not supported yet`。
  # 所以 FSDP1 单卡下那次整份克隆**用配置消不掉**。
  #
  # FSDP2（FSDP_STRATEGY=fsdp2）没有这个问题：state_dict() 返回的是 DTensor 引用、不克隆，
  # LoRA 参数也留在层级单元里，预检查能过；回退分支在 FSDP2 下用的是 nullcontext，也不会抛。
  #
  # 副作用：vllm_rollout.py 里 `if config.layered_summon: self.sleep_level = 1`
  # （睡眠时把 vLLM 权重搬进主机内存，27B 是 52 GB）。sleep / wake 的入口都 gate 在
  # free_cache_engine 上，关了睡眠就没有这个副作用（作业 54464189 死在那：16 GiB、睡眠开着）。
  if [ "${LAYERED_SUMMON:-0}" = 1 ] && [ "${FSDP_STRATEGY:-fsdp}" = fsdp ] && [ "${NGPUS:-2}" = 1 ]; then
    echo "❌ LAYERED_SUMMON=1 在 FSDP1 + 单卡下必然失败（见本脚本 LAYERED_SUMMON 段的说明，作业 54535038）。" >&2
    echo "   要么 FSDP_STRATEGY=fsdp2，要么 LAYERED_SUMMON=0。" >&2
    exit 2
  fi
  # 存档只存 adapter（verl 的 CheckpointConfig.save_lora_only）。不设的话每次存档是
  # 整个模型的 state_dict —— 27B 一份 52 GB，SAVE_FREQ=1 几步就写满配额。
  # yaml 里没有这个键（只在 dataclass 里有默认值），所以要用 ++ 。
  LORA_ARGS+=(++actor_rollout_ref.actor.checkpoint.save_lora_only=True)
  if [ "${LAYERED_SUMMON:-0}" = 1 ]; then
    LORA_ARGS+=(actor_rollout_ref.rollout.layered_summon=True)
    echo "[run] layered_summon=True —— adapter 逐层汇聚，不再整份克隆基座（睡眠开着时 sleep level=1，会往主机内存搬权重）"
  fi
  # ── 基座按 bf16 加载。这一项**只在 LoRA 下设**，原因要说清楚：
  # verl 的 fsdp_config.model_dtype 默认是 fp32，而且是**故意的** ——
  # 全参数训练用纯 bf16 在数值上不稳（见 transformer_impl.py:258 附近那段注释：
  # 「if it is training, we force torch_dtype to fp32」）。
  # 但 LoRA 下基座是冻结的，只有那个小适配器参与训练，所以基座按 bf16 载入是标准做法，
  # 官方 LoRA 示例里也正是这么设的。
  # 代价差别是量级的：27B 在 fp32 下 104 GB、bf16 下 52 GB。
  # 作业 54463388 就是栽在这：连 2B（fp32 8 GB）都把 16 GiB 的额度撞满后被 OOM 杀，
  # 死在 "Loading weights: 0/617"，而日志里 transformers 已经警告过
  # 「Flash Attention 2 only supports float16/bfloat16, but the current dtype is torch.float32」。
  # ⚠️ 换回全参数训练时**不要**保留这两行 —— 那时 fp32 默认是对的。
  LORA_ARGS+=(actor_rollout_ref.actor.fsdp_config.model_dtype=bf16)
  LORA_ARGS+=(actor_rollout_ref.ref.fsdp_config.model_dtype=bf16)
  # ⚠️ 官方文档同一节还推荐 model.use_shm=True（把权重预载进 /dev/shm 加速加载）。
  #    这里**故意不开**：/dev/shm 算进 cgroup 内存，27B 是 52 GB，主机内存额度根本不够，
  #    开了会在加载阶段直接被 OOM 杀掉。
  # vLLM 只接受固定档位的 max_lora_rank（1/8/16/32/64/128/256/320/512），
  # verl 会把 lora_rank 向上取到最近档位（vllm_rollout/utils.py:83）。踩在档位上最省显存。
  echo "[run] LoRA rank=$LORA_RANK alpha=${LORA_ALPHA:-$((LORA_RANK * 2))} targets=${LORA_TARGETS:-all-linear} (+safetensors/bf16 基座)"
else
  echo "[run] 全参数训练（没设 LORA_RANK）"
fi

# ─── 按**实际分配到的内存**推导吃内存的旋钮（2026-12-06 加）───────────────
#
# 为什么必须有这一段：verl 和它依赖的库，默认值一律按「这台机器有多大内存」算，
# 而不是「这个作业分到了多少」。节点有 1 TB、作业只分到 16 G 时，每个默认值都
# 按 1 TB 来算，然后一个接一个悄悄超出 cgroup 上限：
#   - filter_overlong_prompts_workers 旧默认 32 -> 32 份数据集副本（54462636 死在这）
#   - Ray object store 默认「可用内存的 30%」-> 它读的是**节点**内存，不是 cgroup
#   - agent.num_workers x 折叠子进程，每个约 200 MB
# 这就是「修一个又冒一个」的根因 —— 同一个结构性缺陷的不同表现。
# 所以这里统一从 SLURM_MEM_PER_NODE 推，并把账打印出来。
MEM_MB=${SLURM_MEM_PER_NODE:-0}
if [ "$MEM_MB" -gt 0 ]; then
  MEM_GB=$((MEM_MB / 1024))
  # 数据过滤：每个 worker 约 0.5 GB（数据集副本 + 分词器），最多给 1/8 的额度，上限 8
  _fw=$(( MEM_GB / 4 )); [ "$_fw" -lt 1 ] && _fw=1; [ "$_fw" -gt 8 ] && _fw=8
  export FILTER_WORKERS=${FILTER_WORKERS:-$_fw}
  # Ray object store：这个 workload 张量走 GPU、不走 plasma，给额度的 1/16，上限 4 GB
  _os=$(( MEM_MB * 1048576 / 16 )); _cap=$((4 * 1024 * 1024 * 1024))
  [ "$_os" -gt "$_cap" ] && _os=$_cap
  export RAY_object_store_memory=${RAY_object_store_memory:-$_os}
  # ⚠️ `RAY_object_store_memory` 这个**环境变量不起作用** —— 2026-12-06 作业 54471410 里
  # `ray status` 实测报的是 `0B/186.26GiB object_store_memory`，正好是**节点** 1.68 TiB 的
  # 10%，说明它从头到尾用的是默认值。真正生效的只有 `ray.init(object_store_memory=...)`，
  # 而 verl 把 `ray_kwargs.ray_init` 下的所有键原样喂给 ray.init（main_ppo.py:74）。
  # 所以下面要作为 **hydra 覆盖**传进去，env 只留着给别的读它的代码。
  export RAY_OBJECT_STORE_BYTES="$RAY_object_store_memory"
  # agent-loop worker 数：**每个是独立 Ray actor，各自 import 一遍 torch+verl，约 2.5 GB**
  # （agent_loop.py:1198 `ray.remote(AgentLoopWorker)`，1210-1213 按 num_workers 起）。
  # 默认 8 就是 16~20 GB —— 比小额度作业的全部内存还多，而且这个开销**和模型大小无关**，
  # 它就是「地板」。54464973 等三次都死在 `reward loop manager initialized` 之后，
  # 正是这 8 个 actor 启动的时刻。
  # 留 8 GB 给其余部分（Ray head + TaskRunner + WorkerDict + vLLM 引擎 + page cache），
  # 剩下的按每个 2.5 GB 分。
  # agent worker 数**不要跟着内存涨** —— 踩过的坑：28 GiB 时旧公式给到 8 个，
  # 实测每个 AgentLoopWorkerTQ 常驻 **907 MB**（各自 import torch + 分词器），
  # 8 个就是 7.3 GB，是峰值时刻最大的一组，直接把 28 GiB 撑爆（作业 54470818，
  # anon 27.4 GiB、1 次 oom_kill，死在 rollout 阶段的 vLLM worker 上）。
  # 单卡时生成本身是瓶颈，agent 并发开大没有收益。按卡数定，封顶 4。
  # 2026-12-07 重算：之前按卡数定（单卡 -> 2 个），那是 28 GiB 额度下躲 OOM 的做法，
  # 但它把并行度砍掉了 4 倍 —— verl_rna/tools.py 写明「并行度主要来自
  # rollout.agent.num_workers（默认 8）」，而实测 6.85× 那一档正是 8 个 worker。
  # 现在两边一起定：**agent worker × 折叠子进程 ≤ CPU 数 − 4**（留 4 个给
  # 引擎/驱动/Ray），再按内存封顶（每个 AgentLoopWorkerTQ 实测常驻 907 MB，
  # 每个折叠子进程约 200 MB）。
  _tw=${RNA_TOOL_WORKERS:-1}; [ "$_tw" -lt 1 ] && _tw=1
  _cpu_room=$(( ${SLURM_CPUS_PER_TASK:-8} - 4 )); [ "$_cpu_room" -lt 2 ] && _cpu_room=2
  _aw=$(( _cpu_room / _tw ))
  # 内存封顶：给 agent 层的预算 = 额度的 1/4，每个 worker 算 907 MB + _tw×200 MB
  _per=$(( 907 + _tw * 200 ))
  _aw_mem=$(( MEM_GB * 1024 / 4 / _per )); [ "$_aw_mem" -lt 1 ] && _aw_mem=1
  [ "$_aw" -gt "$_aw_mem" ] && _aw=$_aw_mem
  [ "$_aw" -lt 2 ] && _aw=2; [ "$_aw" -gt 8 ] && _aw=8
  export AGENT_WORKERS=${AGENT_WORKERS:-$_aw}
  # reward loop worker：verl 默认 8 个，每个是独立 Ray actor、各自 import 过 torch，
  # 实测常驻 654 MB -> 8 个就是 5.2 GB，在 24 GiB 的额度里占了五分之一。
  # 作业 54468269 的进程分解（mem_by_proc.txt）里它们是第二大头，仅次于 WorkerDict。
  # 冒烟/单卡只需要够把 fold 调用铺开，2~3 个就行。
  # 同理：reward worker 实测 653 MB/个，也按卡数定而不是按内存
  _rw=$(( NGPUS * 2 )); [ "$_rw" -lt 2 ] && _rw=2; [ "$_rw" -gt 8 ] && _rw=8
  export REWARD_WORKERS=${REWARD_WORKERS:-$_rw}
  # ── Ray 自己的资源视图：必须钉死成「作业分到的」，不是「节点有多少」──────
  #
  # 2026-12-06 作业 54471410 的教训（这一条比上面所有旋钮都致命）。现象：2B 段跑到
  # rollout 阶段，vLLM 的 `sample_tokens` RPC 300 秒没返回 -> EngineCore 自杀
  # （`TimeoutError: RPC call to sample_tokens timed out.` -> `EngineDeadError`），
  # 之后 agent loop 对着死引擎无限重试，作业挂死到墙钟。**没有 oom_kill。**
  #
  # 在作业里 `ray status` 一问就露馅：
  #     10.0/112.0 CPU        <- 作业只有 8 个
  #     0B/1.68TiB memory     <- 作业只有 28 GiB
  #     0B/186.26GiB object_store_memory
  # Ray 读的是**节点**的 /proc，不是 cgroup。后果有两条，都实测到了：
  #   a) Ray 按 112 CPU 预起 worker 池 -> 实测 **100 个 `ray::IDLE` 进程、PSS 合计
  #      4.11 GiB**，纯浪费（整个作业 PSS 才 19 GiB）；
  #   b) 调度器以为有 112 个核，放行的并发远超 8 个核能跑的量 -> 实测
  #      `loadavg 12.31`（nproc=8），同时 cgroup 被挤到 `file` 只剩 **135 MiB**、
  #      `pgsteal_direct 881664` 页、`pgmajfault 79446`。页缓存被榨干意味着
  #      **mmap 的权重页和 .so 代码页被反复踢出去、再从 GPFS 换回来** ——
  #      这就是一个 GPU 采样步能卡过 300 秒的机制。
  # verl 的配置注释本来就写着「Use a fixed number instead of null when using SLURM」
  # （ppo_trainer.yaml:515），之前漏了。
  RAY_NUM_CPUS=${RAY_NUM_CPUS:-${SLURM_CPUS_PER_TASK:-8}}
  # TransferQueue 的存储单元：默认 8 个，每个是独立 Ray actor，实测 8 个合计
  # **PSS 3.03 GiB**（作业 54471410 的分解里是第三大头）。上游自己的注释写的是
  # 「Recommended: >= 2 x number of nodes」—— 单节点只需要 2 个。
  # （v1 trainer 会强制把 transfer_queue.enable 置 True，main_ppo.py:143，关不掉。）
  TQ_STORAGE_UNITS=${TQ_STORAGE_UNITS:-2}
  # 线程上限：上面 (b) 的另一半。~35 个进程各自让 torch/OpenBLAS 按「节点核数」开线程，
  # 8 个核上排到 loadavg 12。每进程 2 条足够（算力在 GPU 上，CPU 只做数据和折叠）。
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
  export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
  export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
  export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}
  # 安全带（不是修复）：把 vLLM 的 RPC 看门狗从 300 秒放宽，让「慢」退化成慢而不是
  # 引擎自杀。真修复是上面的 num_cpus + 内存额度。
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
  # 主机额度装不下「基座权重再来一份」时，关掉 vLLM 睡眠（见文件上方 FREE_CACHE_ENGINE 注释）
  if [ -z "$FREE_CACHE_ENGINE" ]; then
    if [ "$MEM_GB" -lt 96 ]; then FREE_CACHE_ENGINE=False; else FREE_CACHE_ENGINE=True; fi
  fi
  echo "[mem] 分配 ${MEM_GB} GiB / ${RAY_NUM_CPUS} CPU -> 过滤进程 $FILTER_WORKERS 个 | Ray object store $((RAY_object_store_memory/1024/1024)) MiB | agent worker $AGENT_WORKERS 个 | reward worker $REWARD_WORKERS 个 | vLLM 睡眠 free_cache_engine=$FREE_CACHE_ENGINE"
  echo "[mem] TransferQueue 存储单元 $TQ_STORAGE_UNITS 个（默认 8 个 = 3.03 GiB）"
  echo "[mem] 折叠并行: agent worker $AGENT_WORKERS × 子进程 ${RNA_TOOL_WORKERS:-1} = $(( AGENT_WORKERS * ${RNA_TOOL_WORKERS:-1} )) 个折叠进程（CPU ${SLURM_CPUS_PER_TASK:-?} 个）"
  if [ "${RNA_TOOL_WORKERS:-1}" -le 0 ]; then
    echo "[mem] ⚠️ RNA_TOOL_WORKERS=0 -> 折叠在同进程执行，会冻住事件循环（实测吞吐低两个数量级），只应用于对照"
  fi
  echo "[mem] Ray 资源视图钉死: num_cpus=$RAY_NUM_CPUS（不钉死它会看到整个节点，见上方注释）| 每进程线程上限 OMP=$OMP_NUM_THREADS | vLLM RPC 看门狗 ${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS}s"
  if [ "$MEM_GB" -lt 24 ]; then
    echo "[mem] ⚠️ 低于 24 GiB：27B colocate 还没有实测过能在这个额度下加载成功。"
    echo "[mem]    真实占用只能看 cgroup（/sys/fs/cgroup 下本作业那条路径的 memory.current）——"
    echo "[mem]    ps 汇总和 Slurm 的 MaxRSS 都按进程求和、重复计数共享页，会虚高好几倍。"
  fi
else
  # 不在 Slurm 里（独占整机）：除 FILTER_WORKERS 外全部等于 verl 的默认值，
  # Ray / TransferQueue 的资源覆盖项也不传 —— 行为与参数化之前相同。
  echo "[mem] 没有 SLURM_MEM_PER_NODE（不在 Slurm 里跑）—— worker 数 / 引擎睡眠 / Ray 资源视图沿用 verl 默认"
  export FILTER_WORKERS=${FILTER_WORKERS:-4}
  export AGENT_WORKERS=${AGENT_WORKERS:-8}        # verl 默认
  export REWARD_WORKERS=${REWARD_WORKERS:-8}      # verl 默认
  FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-True}    # verl 默认
fi

# Ray / TransferQueue 的资源覆盖项：只有上面（Slurm 分支）算出来、或调用方显式设了才传；
# 否则一项都不传，沿用 verl 默认。
RAY_ARGS=()
if [ -n "${RAY_NUM_CPUS:-}" ]; then
  RAY_ARGS+=(++ray_kwargs.ray_init.num_cpus="$RAY_NUM_CPUS")
fi
if [ -n "${TQ_STORAGE_UNITS:-}" ]; then
  RAY_ARGS+=(++transfer_queue.backend.SimpleStorage.num_data_storage_units="$TQ_STORAGE_UNITS")
fi
if [ -n "${RAY_OBJECT_STORE_BYTES:-}" ]; then
  RAY_ARGS+=(++ray_kwargs.ray_init.object_store_memory="$RAY_OBJECT_STORE_BYTES")
fi

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=False \
  algorithm.use_kl_in_reward=False \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.metric=reward \
  algorithm.filter_groups.max_inflight_gen_batches="${MAX_INFLIGHT_GEN:-4}" \
  data.gen_batch_size="$GEN_BS" \
  data.train_files="$DATA/train.parquet" \
  data.val_files="${VAL_FILES:-$DATA/val.parquet}" \
  data.train_batch_size="$TRAIN_BS" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESPONSE" \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers="${FILTER_WORKERS:-4}" \
  data.truncation=error \
  data.return_raw_chat=True \
  custom_reward_function.path="$PKG/verl_rna/reward.py" \
  custom_reward_function.name=compute_score \
  reward.custom_reward_function.path="$PKG/verl_rna/reward.py" \
  reward.custom_reward_function.name=compute_score \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.strategy="$FSDP_STRATEGY" \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BS" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0.0 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="$SP" \
  actor_rollout_ref.actor.fsdp_config.param_offload="$PARAM_OFFLOAD" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OPT_OFFLOAD" \
  actor_rollout_ref.ref.fsdp_config.param_offload="$PARAM_OFFLOAD" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size="$SP" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM_UTIL" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP:-1}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.rollout.val_kwargs.n="$VAL_N" \
  actor_rollout_ref.rollout.agent.num_workers="$AGENT_WORKERS" \
  reward.num_workers="$REWARD_WORKERS" \
  actor_rollout_ref.rollout.free_cache_engine="$FREE_CACHE_ENGINE" \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format="${TOOL_FORMAT:-qwen3_coder}" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls="$MAX_PARALLEL" \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length="$MAX_TOOL_RESP" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$PKG/verl_rna/$TOOL_CONFIG" \
  trainer.logger="$LOGGER" \
  trainer.project_name=rna_agentic_rl \
  trainer.experiment_name="${EXP_PREFIX}_$(basename "$OUT")" \
  trainer.n_gpus_per_node="$NGPUS" trainer.nnodes=1 \
  trainer.total_training_steps="$STEPS" \
  trainer.val_before_train="$VAL_BEFORE" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.save_freq=${SAVE_FREQ:--1} \
  trainer.default_local_dir="${CKPT_DIR:-$OUT/ckpt}" \
  trainer.max_actor_ckpt_to_keep="${MAX_CKPT_KEEP:-null}" \
  trainer.rollout_data_dir="$OUT/rollouts" \
  trainer.validation_data_dir="$OUT/val_rollouts" \
  "${LORA_ARGS[@]+"${LORA_ARGS[@]}"}" \
  actor_rollout_ref.rollout.disable_log_stats="$DISABLE_LOG_STATS" \
  "${RAY_ARGS[@]+"${RAY_ARGS[@]}"}" \
  hydra.run.dir="$OUT/hydra" \
  "$@" 2>&1 | tee "$OUT/train.log"
