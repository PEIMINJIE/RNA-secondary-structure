#!/usr/bin/env bash
# QW4-35B-A3B + LoRA 的**最少卡数**RL 配置：训练 1 卡 + 推理 1 卡（共 2 张 B200）。
#
# 用法（先做完三件事：① bash env/install_qw4rl.sh 建环境；② 模型目录放好；③ 可选：生成 NATIVE 目录，见下面「路径」段）:
#   MODEL=<模型目录> SMOKE=1 TRAIN_BS=8 MINI_BS=8 STEPS=3 SAVE_FREQ=1 bash agentic_rl/train_rfam_qw4_2card_lora.sh
#   已在 2 张 B200（各 ~180 GiB 显存）上跑；更小的卡没试过。主机内存：有 NATIVE 目录时 30 GiB 够，没有时 ≥40 GiB。
#   每步的组数（TRAIN_BS）、学习率（LR，LoRA 下建议 1e-5 量级）、步数（STEPS）都还没定，按需要覆盖。
#
# 验证状态（2026-12-08，作业 54731248，2 张 B200，30 GiB 主机内存）:
#   已验证  环境自检；训练卡 / 推理卡各自加载模型；启动后的第一次权重同步（1307 个张量、约 66 GiB）
#           之后引擎自检三问全部正常（之前的做法在这一步就把引擎弄坏了）；生成约 8 分钟凑够第一步的 8 组。
#   未验证  完整的训练步（fused kernels；那次停在 use_dynamic_bsz 的断言上，已修，见下面「micro batch」）、
#           适配器非零之后的同步、存档与续跑、RL 下的 DAPO 丢组率。
#
# 为什么是 2 张而不是 1 张（2026-12-08 实测/核对）：
#   这个模型加载后 104 GiB（bf16），其中 38 GiB 是**一张** n-gram 查表嵌入。RL 要同时有
#   一份推理副本（引擎）和一份训练副本（HF 实现）。27B 那次是两份挤在一张卡上（52×2），
#   这里 104×2 > 一张 B200 的 178 GiB。
#   模型的设计假设是把那张表放**主机内存**（引擎默认如此，显存只占 ~68 GiB；HF 加载器也在
#   主机内存里拼这张表），但那要 ≥38 GiB 主机内存，这次作业能用的只有 ~30 GiB。
#   所以这里：引擎把表放显存（engram_config.cpu_offload=false），训练侧从「免转换」权重目录
#   纯 mmap 加载（VERL_TRAINER_WEIGHTS_PATH，见 env/patches/verl-0.10.0-local.patch），一张卡一份。
#
# 做法：训练框架 0.10.0 的 separate_async 训练器 —— 训练卡上不起引擎，
#   推理由独占一张卡的 standalone 引擎承担（checkpoint engine = nccl）。
#   ⚠️ 这是**异步**训练器：训练那一两分钟里推理卡不停，样本最多落后 1 个权重版本。
#      27B 那次用的是同步训练器。两者算法设置（GRPO + DAPO 过滤）相同。
#
# LoRA 怎么同步到推理卡（2026-12-08 读源码确认，原版框架在这里有三个坑）：
#   1) 分离模式下，**未合并**的 LoRA 适配器根本不会发给引擎：训练侧走的是「基座导出」，
#      适配器被丢掉（engine_workers.update_weights 的非 naive 分支）。不报错，但引擎永远用原始基座采样。
#      → 必须 model.lora.merge=True（训练侧仍是适配器，只在同步时合并）。
#   2) 原版的合并导出会先把**全部**基座参数备份到主机内存（这个模型 104 GiB），再整份重发；
#      这里只有 30 GiB 主机内存。→ 本地补丁 VERL_LORA_MERGE_OUT_OF_PLACE=1：不做原地合并、不备份，
#      挂了 LoRA 的层现算 W + scale·B·A，其余参数原样发；那张 38 GiB 的查表（冻结）不发。
#      每次同步发 1307 个张量、约 66 GiB（卡到卡，2 GiB 一桶）。
#   3) 引擎的权重热更新（direct reload）要求「冷启动加载过的参数每次都重发」。查表不重发，
#      所以用 sleep_preserve_parameter_names=["*ngram_embedding*"] 把它（且只把它）声明为保留项。
#   ⚠️ 12-08 的教训（作业 54717798）：最初的做法是「只发挂了 LoRA 的 714 层 + 把保留项设成 *」，
#      等于绕过了 3) 的检查。结果第一次同步之后引擎输出变成乱码（每条轨迹写满 20000 token、
#      0 个可训练的组），而框架这一层没有任何报错。引擎库的文档写得很明白：没重发的参数
#      会被后处理再过一遍。单卡自检确认：完整重发之后输出与同步前一致。
#      那个只发 714 层的做法已经从补丁里删掉；保留项也**不要**再写成 *。
#      框架这一层看不出引擎坏没坏（进度行只显示「没有凑出可训练的组」），改动同步路径之后
#      用 tools/engine_probe.py 问引擎三句话确认：python agentic_rl/tools/engine_probe.py <引擎进程 pid>
#   引擎因此是**不带 LoRA 的普通引擎**（权重直接被改写），推理速度与纯推理实测一致。
#
# 注意力实现：框架默认向 HF 要 flash_attention_2，这个模型的 HF 实现不支持（只支持 sdpa），
#   不覆盖的话训练侧一建模型就抛 ValueError（作业 54691977）。→ override_config.attn_implementation=sdpa。
#   每个 micro batch 只有一条序列（MICRO_BS=1），所以 remove_padding 打包不会让不同序列互相看见。
#
# micro batch：框架 0.10.0 把 actor.use_dynamic_bsz 的默认值从 False 改成了 True（按 token 预算
#   ppo_max_token_len_per_gpu=16384 动态拼 micro batch；ref / rollout 的 log-prob 跟随它）。这里一条轨迹
#   最长 2048+20000 token，超过预算就在第一个训练步断言失败（作业 54731248：
#   max_token_len=16384 < max_seq_len=21352）；而且动态拼批会把多条短序列放进同一个 micro batch，
#   上面「一条序列一个 micro batch」的前提就不成立了。→ use_dynamic_bsz=False，回到固定的 MICRO_BS=1。
#
# 训练侧显存：词表 24.8 万，一条 2.2 万 token 的轨迹光 logits 相关的张量就要 ~86 GiB，
#   加上 104 GiB 权重单卡放不下（实测 OOM）。→ use_fused_kernels=True（框架自带，分块算
#   log-prob，不落整张 logits）。
#
# 打分：reward manager 换成 verl_rna/reward_manager.py（解码时保留轮次标记）。
#   verl 自带的 manager 解码时去掉 special token，reward.py 切不开轮、只会判**第一条**候选；
#   100 轮的协议下模型会反复改候选，按第一条判会把后来改对的全记成 0 分。
#
# 协议按 12-08 定的：100 轮 / 20000 token / 32 并行 / reasoning effort low。
# 算法参数仍由 train_rfam_2b.sh 提供，这里只定资源与模型。
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ---- 路径（默认值与 env/common.sh 一致，都可用环境变量覆盖）
# MODEL  模型目录（推理引擎读它）。
# NATIVE 训练侧读的「免转换」布局，一次性生成（CPU 作业，主机内存峰值 ~100 GiB，约 35 分钟）：
#          python agentic_rl/tools/make_native_ckpt.py --src "$MODEL" --dst "$MODEL-native"
#        没有它训练侧就从 MODEL 加载，主机内存要 ≥40 GiB（加载期要在内存里拼 38 GiB 的表）。
export MODEL=${MODEL:-${MODEL_ROOT:-/root/models}/QW4-35B-A3B}
[ -f "$MODEL/config.json" ] || { echo "❌ $MODEL 里没有 config.json —— 用 MODEL= 指到模型目录" >&2; exit 1; }
NATIVE=${NATIVE:-${MODEL%/}-native}
if [ -f "$NATIVE/model.safetensors.index.json" ]; then
  export VERL_TRAINER_WEIGHTS_PATH=${VERL_TRAINER_WEIGHTS_PATH:-$NATIVE}
else
  echo "⚠️ 没有 $NATIVE —— 训练侧将从原目录加载，主机内存要 ≥40 GiB（加载期要在内存里拼 38 GiB 的表）" >&2
fi
# 训练框架这边用标准分词器 + jinja 模板（模型目录自带的兼容版）；顶层那套是自定义 Python 编码器
TOK=${TOK:-$MODEL/tokenizer-compat}
[ -f "$TOK/tokenizer.json" ] || { echo "❌ $TOK 里没有 tokenizer.json" >&2; exit 1; }
export VENV_ROOT=${VENV_ROOT:-/root/venvs}
export VENV_NAME=${VENV_NAME:-qw4rl}
[ -x "$VENV_ROOT/$VENV_NAME/bin/python" ] || { echo "❌ 没有 $VENV_ROOT/$VENV_NAME —— 先跑 env/install_qw4rl.sh" >&2; exit 1; }

export NGPUS=1                      # 训练侧 1 卡；推理侧那 1 卡在下面的覆盖项里
export SP=1
export LORA_RANK=${LORA_RANK:-32}
export LORA_ALPHA=${LORA_ALPHA:-64}
export LORA_TARGETS=${LORA_TARGETS:-all-linear}
export FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
export LAYERED_SUMMON=0
export PARAM_OFFLOAD=False          # 训练卡独占，不需要也没有主机内存可以搬
export OPT_OFFLOAD=False
export FREE_CACHE_ENGINE=False      # 推理卡独占，引擎不睡
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
export VERL_LORA_MERGE_OUT_OF_PLACE=${VERL_LORA_MERGE_OUT_OF_PLACE:-1}   # 见上「LoRA 怎么同步」2)
# transformers 一上 GPU 会去 Hub 拉预编译内核；离线没有缓存就直接抛错。关掉 = 用它自带的纯 torch 实现
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}
FUSED_ARGS=()
if [ "${USE_FUSED:-1}" = "1" ]; then
  FUSED_ARGS=(actor_rollout_ref.model.use_fused_kernels=True
              ++actor_rollout_ref.model.fused_kernel_options.impl_backend="${FUSED_BACKEND:-torch}")
fi

export DATA=${DATA:-$PKG/data/verl_rfam_rl}      # 12-08 切出来的 RL 4/5
export MAX_TURNS=${MAX_TURNS:-100}
export MAX_RESPONSE=${MAX_RESPONSE:-20000}
export MAX_PARALLEL=${MAX_PARALLEL:-32}
export ROLLOUT_N=${ROLLOUT_N:-8}
export EXP_PREFIX=${EXP_PREFIX:-rfam_qw4_lora}
export OUT=${OUT:-$PKG/runs/rfam_qw4_lora_$(date +%m%d_%H%M)}
# 默认只打控制台。要写 wandb：LOGGER='["console","wandb"]' WANDB_MODE=online
export LOGGER=${LOGGER:-'["console"]'}
export WANDB_MODE=${WANDB_MODE:-disabled}

echo "[run] QW4-35B-A3B + LoRA r$LORA_RANK | 训练 1 卡 + 推理 1 卡 | batch ${TRAIN_BS:-?} × n$ROLLOUT_N | $MAX_TURNS 轮 / $MAX_RESPONSE token / $MAX_PARALLEL 并行 | effort ${REASONING_EFFORT:-low}"
exec bash "$PKG/train_rfam_2b.sh" \
  trainer.v1.trainer_mode=separate_async \
  trainer.v1.separate_async.parameter_sync_step="${PARAM_SYNC_STEP:-1}" \
  actor_rollout_ref.rollout.nnodes=1 \
  actor_rollout_ref.rollout.n_gpus_per_node=1 \
  actor_rollout_ref.rollout.checkpoint_engine.backend="${CKPT_ENGINE:-nccl}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.tokenizer_path="$TOK" \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.cpu_offload=false \
  ++actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPL:-sdpa}" \
  ++actor_rollout_ref.model.lora.merge=True \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  '++actor_rollout_ref.rollout.engine_kwargs.vllm.sleep_preserve_parameter_names=["*ngram_embedding*"]' \
  "${FUSED_ARGS[@]+"${FUSED_ARGS[@]}"}" \
  reward.reward_manager.source=importlib \
  reward.reward_manager.name=KeepMarkersRewardManager \
  reward.reward_manager.module.path="$PKG/verl_rna/reward_manager.py" \
  ++data.apply_chat_template_kwargs.reasoning_effort="${REASONING_EFFORT:-low}" \
  "$@"
