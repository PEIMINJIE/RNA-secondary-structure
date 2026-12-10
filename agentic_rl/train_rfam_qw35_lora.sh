#!/usr/bin/env bash
# ===================== Qwen3.5-35B-A3B 版（2026-12-10 从 train_rfam_qw4_2card_lora.sh 复制）=====================
# harness、算法参数、batch、LoRA、SP、MTP、rollout correction 全部与 Qwen4 版一致，只换模型。改动只有：
#   - MODEL 默认 /root/models/Qwen3.5-35B-A3B；没有 n-gram 表 → 不需要 NATIVE 目录、engram_config、sleep 保留项；
#   - 分词器 / chat 模板直接用模型目录自带的（工具调用格式同为 <function=…><parameter=…>，TOOL_FORMAT=qwen3_coder 不变）；
#   - 注意力：flash_attention_2（官方 flash_attn 2.8.3，本机为 B200 编译，见 env 记录）。verl 官方的 Qwen3.5 补丁
#     （打包序列 + Ulysses SP，GDN 走 fla cp_context）原样使用；Qwen4 的本地补丁按 model_type 判断，不会作用到它。
#     正确性：env/verify/qw35_varlen_equiv.py（SP=1/2 均 PASS，阴性对照 FAIL）。ATTN_IMPL=torch_varlen 是备选后端。
#   - 思考模式：Qwen3.5 没有 reasoning_effort，只有 enable_thinking（默认开）。THINKING=0 关。
# 2026-12-10 定下的默认值（不用再传）：SP=2、ROLLOUT_TP=1、TRAIN_BS=128、MINI_BS=32、PPO_MAX_TOKEN_LEN=98304、
#   MTP_K=4、GPU_MEM_UTIL=0.9、STEPS=272（≈1 epoch）、SAVE_FREQ=20。说明见 agentic_rl/RUN_qwen35_35b.md。
# 正式跑：OUT=agentic_rl/runs/<名字> bash agentic_rl/train_rfam_qw35_lora.sh
# 冒烟：  OUT=agentic_rl/runs/<名字> SMOKE=1 TRAIN_BS=8 MINI_BS=4 STEPS=1 SAVE_FREQ=-1 bash agentic_rl/train_rfam_qw35_lora.sh
# ============================================================================================================
# 以下为 Qwen4 版的原始说明（大部分同样适用；n-gram 表、QSA 相关的段落不适用于 Qwen3.5）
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
#   打包（dynamic bsz）时序列边界由本地补丁按 transformers 的键名交给模型，见下面「micro batch」段。
#
# micro batch（2026-12-09 改回 dynamic bsz）：按 token 预算把多条序列拼进一个 micro batch，
#   否则 update actor 要一条一条前向（正式规模一步上千条），慢到没法用。三件事一起改：
#   1) 预算 PPO_MAX_TOKEN_LEN（默认 49152）必须 ≥ 一条轨迹的最长长度 2048+20000，否则第一步断言失败
#      （12-08 作业 54731248 就是 0.10.0 默认的 16384 < 21352）。
#   2) 拼在一起的序列要互相看不见：transformers 里这个模型的实现只有拿到 cu_seq_lens_q/k + seq_idx 才分得开，
#      verl 0.10.0 原样不传；PLE 层的 dilation=3 卷积连现成 kernel 都没有。→ 本地补丁 4)、5)
#      （env/fetch_verl010.sh 开头）+ 环境里要有 fla 和 causal-conv1d（env/install_qw4rl.sh）。
#      不打补丁时实测第二条起每条序列段首 log-prob 平均偏 ~2 nats，而且不报错。
#   3) sdpa 不再需要「一个 micro batch 一条序列」的前提：边界由上面的键交给模型。
#   DYN_BSZ=0 退回 12-08 的做法（MICRO_BS=1 逐条前向）。
#
# 训练侧 / 推理侧偏差（2026-12-09 实测，env/verify/qw4_train_infer_gap.py，32 条真实 prompt）：
#   训练侧 vs 推理侧逐 token |log ratio| 均值 0.044，5.4% 的 token 在 PPO clip 区间外，K3 KL 0.0086；
#   训练侧自己换一种拼法也有同量级的差（0.038 / 4.3%）—— bf16 MoE 的路由对 GEMM 形状敏感，个别
#   「脆弱 token」一换形状就跳 1~5 nats。所以用训练侧重算 old log-prob 并不比直接用推理侧的 log-prob 准，
#   还要多一整遍前向、还会和 update 时拼法不同 → 默认 bypass 模式（RC=bypass）：
#     old log-prob = 推理侧采样时记下的 log-prob，PPO ratio = π_θ / π_rollout，偏差由 clip 兜住；
#     另加按序列平均 K3 的拒绝（阈值 RC_RS_THRESHOLD=0.5，正常序列实测最大 0.11），只拦真坏掉的序列
#     （比如权重同步把引擎弄坏）。verl 的预设阈值 0.01 在这里会拒掉一半以上的序列，不要用。
#   ⚠️ 要盯的指标：rollout_corr/*（KL、PPL 比、被拒比例）。哪一步突然跳上去，先怀疑同步路径。
#   RC=none 退回原来的行为（训练侧重算 old log-prob、不做任何修正）。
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
export MODEL=${MODEL:-${MODEL_ROOT:-/root/models}/Qwen3.5-35B-A3B}
[ -f "$MODEL/config.json" ] || { echo "❌ $MODEL 里没有 config.json —— 用 MODEL= 指到模型目录" >&2; exit 1; }
# Qwen3.5 没有 n-gram 表，训练侧直接从 MODEL 加载（不需要 NATIVE 目录）
# 训练框架这边用标准分词器 + jinja 模板（模型目录自带的兼容版）；顶层那套是自定义 Python 编码器
TOK=${TOK:-$MODEL}
[ -f "$TOK/tokenizer.json" ] || { echo "❌ $TOK 里没有 tokenizer.json" >&2; exit 1; }
export VENV_ROOT=${VENV_ROOT:-/root/venvs}
export VENV_NAME=${VENV_NAME:-qw4rl}
[ -x "$VENV_ROOT/$VENV_NAME/bin/python" ] || { echo "❌ 没有 $VENV_ROOT/$VENV_NAME —— 先跑 env/install_qw4rl.sh" >&2; exit 1; }

# ---- 部署方式（2026-12-09 加 MODE；默认 colocate）
#   colocate  推理、训练共用两张卡（同步训练器 + hybrid engine）：生成时 vLLM（TP=2）占两张卡，
#             训练侧 FSDP2 参数 offload 到主机内存；训练时 vLLM 睡眠（level 2，丢权重、KV），FSDP2 切两张卡（DP=2）。
#             每步同步时把合并好的 LoRA 权重进程内写回引擎（naive 后端），之后唤醒。主机内存要能放下一份
#             FSDP 分片（~104 GiB 合计）—— 12-08 那台作业只有 30 GiB 才不得不分开，这台 3 TiB 没有这个限制。
#             严格 on-policy（同步），和 bypass 的「old = 采样时的 log-prob」一致。
#   separate  12-08 的做法：训练 1 卡 + 推理 1 卡（separate_async），异步、样本最多落后 1 个版本。
MODE=${MODE:-colocate}
case "$MODE" in
  colocate)
    # 卡数：默认用本机所有可见的 GPU（2 卡、8 卡都行）。每张卡一个推理引擎（TP=1），训练侧 SP 默认 = 卡数。
    export NGPUS=${NGPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}
    export ROLLOUT_TP=${ROLLOUT_TP:-1}     # 2026-12-10：Qwen3.5 默认 TP=1（每张卡一个推理引擎，两份并行）
    export PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}     # 生成时把 FSDP 分片搬到主机内存，显存全给引擎
    export OPT_OFFLOAD=${OPT_OFFLOAD:-True}         # 只有 LoRA 的优化器状态，搬不搬差别不大
    export FREE_CACHE_ENGINE=True                   # 训练时引擎睡眠，显存还给 FSDP
    export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}     # 2026-12-10：0.80 → 0.90（Qwen3.5 训练峰值只有 ~57 GB）
    MODE_ARGS=(trainer.v1.trainer_mode=sync
               actor_rollout_ref.rollout.checkpoint_engine.backend="${CKPT_ENGINE:-naive}")
    MODE_DESC="推理/训练共用 $NGPUS 卡（vLLM 每 $ROLLOUT_TP 卡一个引擎，offload $PARAM_OFFLOAD）" ;;
  separate)
    export NGPUS=1                    # 训练侧 1 卡；推理侧那 1 卡在下面的覆盖项里
    export PARAM_OFFLOAD=False        # 训练卡独占，不需要搬
    export OPT_OFFLOAD=False
    export FREE_CACHE_ENGINE=False    # 推理卡独占，引擎不睡
    export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
    MODE_ARGS=(trainer.v1.trainer_mode=separate_async
               trainer.v1.separate_async.parameter_sync_step="${PARAM_SYNC_STEP:-1}"
               actor_rollout_ref.rollout.nnodes=1
               actor_rollout_ref.rollout.n_gpus_per_node=1
               actor_rollout_ref.rollout.checkpoint_engine.backend="${CKPT_ENGINE:-nccl}")
    MODE_DESC="训练 1 卡 + 推理 1 卡（separate_async）" ;;
  *) echo "❌ MODE 只认 colocate / separate" >&2; exit 1 ;;
esac
# 训练侧两张卡怎么放参数（FSDP_SIZE）：
#   -1（默认）FSDP2 把参数切到两张卡（各 ~52 GiB），每层前向 / 反向从对方拉另一半 —— 包括第 1 层那张 38 GiB
#            的 n-gram 表，每个 micro batch 前向、反向各拉一次 19 GiB。
#   1        每张卡一份完整副本（mesh = ddp 2 × fsdp 1，等价 DDP）：不逐层拉参数，LoRA 梯度的 all-reduce 只有几百 MB；
#            代价是每张卡给激活的显存少 ~52 GiB。B200 放得下一份 104 GiB 的完整权重，所以这是可选项（12-09 未实测）。
#   两种都是 DP=2（两张卡各算一半 micro batch）；生成时都 offload 到主机内存，不影响引擎。
export FSDP_SIZE=${FSDP_SIZE:--1}
MODE_ARGS+=(actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE")

# MTP 投机解码（只用在 rollout）。模型自带 1 层 MTP（权重 mtp.*）：
#   - 训练侧 HF 模型加载时直接忽略 mtp.*（_keys_to_ignore_on_load_unexpected），所以不占训练显存、不参与 update；
#   - vLLM 的 drafter 从 $MODEL 磁盘加载这层，actor 同步权重时不会覆盖它（LoRA 只改主干）。
#     因此 verl 会**自动把 sleep 从 level 2 降到 level 1**（drafter 权重不能丢，放 CPU 内存）。
#   - 投机解码用拒绝采样，输出分布与不开时一致；drafter 不随训练更新只影响接受率，不影响正确性。
# MTP=0 关闭；MTP_K = 每步猜几个 token。
export MTP=${MTP:-1} MTP_K=${MTP_K:-4}   # 2026-12-10 定为 4（3 时实测接受率 74%、每步平均多接受 2.2 个 token）
export VERL_MTP_DRAFTER_SYNC=0   # actor 没有 MTP 层，不给 drafter 同步（见 verl vllm_rollout/utils.py 的 local patch）
if [ "$MTP" = 1 ]; then
  MODE_ARGS+=(actor_rollout_ref.model.mtp.enable=True
              actor_rollout_ref.model.mtp.enable_train=False
              actor_rollout_ref.model.mtp.enable_rollout=True
              actor_rollout_ref.model.mtp.method=mtp
              actor_rollout_ref.model.mtp.num_speculative_tokens="$MTP_K")
fi
# Ulysses SP（SP=2：两张卡切同一个 micro batch 的 token 流，各算一半，不按整条序列分卡）：
#   verl 0.10.0 原本不支持这个模型，本地补丁 verl/models/transformers/qwen4_moe_sp.py（2026-12-09）：
#   全注意力按 query 切（all-gather K/V）、GDN 与两种卷积按 head / 通道 all-to-all、MoE 与各投影按 token。
#   开 SP 后每张卡每个 micro batch 仍是 ppo_max_token_len_per_gpu 个 token（verl 会把预算乘 SP）。
#   等价性：env/verify/qw4_sp_equiv.py（Qwen4）、env/verify/qw35_varlen_equiv.py（Qwen3.5，SP=1/2 均 PASS）。
#   Qwen3.5 走 verl 官方的 Ulysses 实现。SP 默认 = 卡数（NGPUS），即 DP=1：一个 micro batch 的 token 流切到所有卡上。
#   要求 NGPUS 能被 SP 整除；Qwen3.5-35B-A3B 有 16 个注意力头、2 个 KV 头（SP>2 时 verl 会复制 KV 头），SP 取 1/2/4/8/16 都合法。
#   实测只验证过 SP=1/2（2 × B200）；SP=8 未在 8 卡上跑过。
export SP=${SP:-$NGPUS}
[ $(( NGPUS % SP )) = 0 ] || { echo "❌ NGPUS=$NGPUS 不能被 SP=$SP 整除" >&2; exit 1; }
export LORA_RANK=${LORA_RANK:-32}
export LORA_ALPHA=${LORA_ALPHA:-64}
export LORA_TARGETS=${LORA_TARGETS:-all-linear}
export FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp2}
export LAYERED_SUMMON=0
export VERL_LORA_MERGE_OUT_OF_PLACE=${VERL_LORA_MERGE_OUT_OF_PLACE:-1}   # 见上「LoRA 怎么同步」2)
# transformers 一上 GPU 会去 Hub 拉预编译内核；离线没有缓存就直接抛错。关掉 = 用它自带的纯 torch 实现
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}
FUSED_ARGS=()
if [ "${USE_FUSED:-1}" = "1" ]; then
  FUSED_ARGS=(actor_rollout_ref.model.use_fused_kernels=True
              ++actor_rollout_ref.model.fused_kernel_options.impl_backend="${FUSED_BACKEND:-torch}")
fi

BSZ_ARGS=(actor_rollout_ref.actor.use_dynamic_bsz=False)
if [ "${DYN_BSZ:-1}" = "1" ]; then
  # log-prob（ref / rollout 那两项）的预算默认跟随 actor 的这一项（yaml 里是 oc.select）
  BSZ_ARGS=(actor_rollout_ref.actor.use_dynamic_bsz=True
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN:-98304}")
  "$VENV_ROOT/$VENV_NAME/bin/python" -c "import fla, causal_conv1d" 2>/dev/null || {
    echo "❌ DYN_BSZ=1 要 fla + causal-conv1d（打包前向靠它们隔开序列），先按 env/install_qw4rl.sh 装上，或者 DYN_BSZ=0" >&2; exit 1; }
  grep -q "_lp_hf_packed_kwargs_enabled" "$("$VENV_ROOT/$VENV_NAME/bin/python" -c 'import verl, os; print(os.path.dirname(verl.__file__))')/workers/engine/fsdp/transformer_impl.py" || {
    echo "❌ DYN_BSZ=1 要训练框架打上 12-09 的本地补丁（打包前向传序列边界）：重跑 env/fetch_verl010.sh" >&2; exit 1; }
fi
RC_ARGS=()
case "${RC:-bypass}" in
  bypass)
    RC_ARGS=(algorithm.rollout_correction.bypass_mode=True
             algorithm.rollout_correction.loss_type=ppo_clip
             algorithm.rollout_correction.rollout_rs=seq_mean_k3
             algorithm.rollout_correction.rollout_rs_threshold="${RC_RS_THRESHOLD:-0.5}"
             actor_rollout_ref.rollout.calculate_log_probs=True
             actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
             '++actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}') ;;
  none) ;;
  *) echo "❌ RC 只认 bypass / none" >&2; exit 1 ;;
esac

# 每步的组数：2B 脚本的默认 1024 组 × 8 条太大。默认 128 组 × 8 条、mini batch 16 组（一步 update 8 次）。
# LoRA 学习率默认 1e-5（2B 脚本的 1e-6 是全参数的量级）。验证默认关（先看训练曲线），要开设 TEST_FREQ / VAL_BEFORE。
export TRAIN_BS=${TRAIN_BS:-128}
export MINI_BS=${MINI_BS:-32}       # 2026-12-10：128 组 / 32 组 = 一步 update 4 次
export LR=${LR:-1e-5}
# 正式跑的步数：每步抽 GEN_BS = 1.5×TRAIN_BS = 192 道题，训练集 52216 道 → 1 个 epoch ≈ 272 步（实测一步约 45 分钟）。
# 存档只存 LoRA adapter（很小），默认每 20 步一次（和测试同步）；中断后同一个 OUT 重跑会自动从最新存档续跑（trainer.resume_mode=auto）。
export STEPS=${STEPS:-272}
export SAVE_FREQ=${SAVE_FREQ:-20}
# 测试：开训前跑一次，之后每 20 步一次，4 个 benchmark（data/verl_test，由 harness/make_test_parquet.py 生成）：
#   Eterna100 V1（100 题）、Eterna100 V2（100）、Taneda27（27）、ArchiveII（1144），共 1371 题，每题 1 条，贪心解码。
#   每个集合单独出指标：val-core/test/<集合名>/reward/mean@1（= 平均 p），以及 val-aux/test/<集合名>/solved/mean@1（命中率）。
#   一次测试约等于一步训练的生成量（~30 分钟，2 卡）。冒烟（SMOKE=1）时自动关闭。
export VAL_BEFORE=${VAL_BEFORE:-True}
export TEST_FREQ=${TEST_FREQ:-20}
TEST_DIR=${TEST_DIR:-$PKG/data/verl_test}
for _t in eterna100_v1 eterna100_v2 taneda27 archiveii; do
  [ -f "$TEST_DIR/$_t.parquet" ] || { echo "❌ 缺测试集 $TEST_DIR/$_t.parquet：先跑 python agentic_rl/harness/make_test_parquet.py" >&2; exit 1; }
done
export VAL_FILES=${VAL_FILES:-"[$TEST_DIR/eterna100_v1.parquet,$TEST_DIR/eterna100_v2.parquet,$TEST_DIR/taneda27.parquet,$TEST_DIR/archiveii.parquet]"}

export DATA=${DATA:-$PKG/data/verl_rfam_rl}      # 12-08 切出来的 RL 4/5
export MAX_TURNS=${MAX_TURNS:-100}
export MAX_RESPONSE=${MAX_RESPONSE:-20000}
export MAX_PARALLEL=${MAX_PARALLEL:-32}
export ROLLOUT_N=${ROLLOUT_N:-8}
export EXP_PREFIX=${EXP_PREFIX:-rfam_qw35_lora}
export OUT=${OUT:-$PKG/runs/rfam_qw35_lora_$(date +%m%d_%H%M)}
# 默认只打控制台。要写 wandb：LOGGER='["console","wandb"]' WANDB_MODE=online
export LOGGER=${LOGGER:-'["console"]'}
export WANDB_MODE=${WANDB_MODE:-disabled}

echo "[run] Qwen3.5-35B-A3B + LoRA r$LORA_RANK lr $LR | $MODE_DESC | batch $TRAIN_BS × n$ROLLOUT_N (mini $MINI_BS) | $MAX_TURNS 轮 / $MAX_RESPONSE token / $MAX_PARALLEL 并行 | thinking ${THINKING:-1}"
echo "[run] 训练侧 FSDP2 + Ulysses SP=$SP（DP=$(( NGPUS / SP ))）| 测试：开训前 $VAL_BEFORE、每 $TEST_FREQ 步 | MTP_K=$MTP_K"
echo "[run] dynamic bsz ${DYN_BSZ:-1}（预算 ${PPO_MAX_TOKEN_LEN:-98304} token）| rollout correction ${RC:-bypass}（K3 拒绝阈值 ${RC_RS_THRESHOLD:-0.5}）"
exec bash "$PKG/train_rfam_2b.sh" \
  "${MODE_ARGS[@]}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.tokenizer_path="$TOK" \
  ++actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPL:-flash_attention_2}" \
  ++actor_rollout_ref.model.lora.merge=True \
  "${BSZ_ARGS[@]}" \
  "${RC_ARGS[@]+"${RC_ARGS[@]}"}" \
  "${FUSED_ARGS[@]+"${FUSED_ARGS[@]}"}" \
  reward.reward_manager.source=importlib \
  reward.reward_manager.name=KeepMarkersRewardManager \
  reward.reward_manager.module.path="$PKG/verl_rna/reward_manager.py" \
  ++data.apply_chat_template_kwargs.enable_thinking="$([ "${THINKING:-1}" = 1 ] && echo True || echo False)" \
  "$@"
