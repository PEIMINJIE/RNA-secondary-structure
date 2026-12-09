#!/usr/bin/env bash
# 30B 量级（27B）+ LoRA，**单张 B200**。
#
# 这是 train_rfam_2b.sh 的薄包装，只设环境变量，不抄算法参数 ——
# Dr.GRPO / DAPO 的那几项、reward 口径、工具配置、长度预算全部由原脚本提供，
# 这样原脚本改了这里自动跟上，不会分叉。
#
# 用法:
#   MODEL=<27B 权重目录> bash agentic_rl/train_rfam_27b_1card_lora.sh
#   SMOKE=1 MODEL=... bash agentic_rl/train_rfam_27b_1card_lora.sh      # 2 步冒烟
#   路径默认值与 env/common.sh 一致（VENV_ROOT=/root/venvs、MODEL_ROOT=/root/models），都可用环境变量覆盖。
#   在 Slurm 里跑时 train_rfam_2b.sh 会按作业分到的内存 / CPU 推导 worker 数（见其中 [mem] 段）。
#
# ── 为什么这些值是这些值 ───────────────────────────────────────────────
#
# 1 卡 = 1 份 FSDP 权重 + 1 份 vLLM 权重同时在这张卡上（verl colocate）:
#     27B bf16 权重         51.8 GB × 2 = 103.6 GB
#     LoRA 参数+梯度+Adam                ≈   4 GB
#     激活（micro 1，seq 10240，开检查点）≈   8 GB
#     ───────────────────────────────────────────
#     小计                               ≈ 116 GB   （B200 可用约 183 GB）
# 所以 GPU_MEM_UTIL 必须从 0.85 降到 0.55：0.85 会让 vLLM 要 155 GB，和 FSDP
# 那 52 GB 直接撞，启动即 OOM。0.55 ≈ 100 GB（52 权重 + 48 KV cache）。
#
# PARAM_OFFLOAD / OPT_OFFLOAD 必须关：一开，rollout 时那 51.8 GB 要搬到主机内存，
# --mem 直接变成 85G+。关掉以后主机内存稳态 ≈ 17 GB、加载峰值 ≈ 35 GB。
# 代价是 rollout 期间显存里一直压着 FSDP 那份权重 —— 这正是上面算过的 116 GB。
#
# SP=1：ulysses 序列并行要 ≥2 张卡才有意义，1 卡必须是 1。
#
# batch：原脚本 1024×n8 = 8192 条/步，那是 2 卡的量。单卡按同一比例 (train/mini = 4)
# 缩到 64×n8 = 512 条/步，保持 PPO 内层 4 次更新的结构不变。
# ⚠️ 这是**单卡的权宜值，不是定稿**：有效 batch 变小会影响 GRPO 的组内优势估计，
#    用之前要先确认。要恢复大 batch 就覆盖 TRAIN_BS / MINI_BS。
#
# VAL_N=10：verl 的 val_kwargs 用 SamplingConfig 默认值，n 默认 1。
# n=1 时验证每个靶标只采 1 条 → Top-5 / Top-10 没定义 → 协议里的
# Score = 0.5·Top-1 + 0.3·Top-5 + 0.2·Top-10 算不出来。必须设 10。
#
# SAVE_FREQ=10：原脚本默认 -1 = 一次都不存。27B 跑这么久不存等于白跑。
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ---- 权重：MODEL 指到 27B 的权重目录（config.json 所在的那一层）
export MODEL=${MODEL:-${MODEL_ROOT:-/root/models}/QW3.5-27B}
[ -f "$MODEL/config.json" ] || { echo "❌ $MODEL 里没有 config.json —— 用 MODEL= 指到 27B 的权重目录" >&2; exit 1; }

# ---- 环境（env/install_verl.sh 建的那个）
export VENV_ROOT=${VENV_ROOT:-/root/venvs}
[ -x "$VENV_ROOT/verl/bin/python" ] || { echo "❌ 没有 $VENV_ROOT/verl —— 先跑 env/install_verl.sh" >&2; exit 1; }

# ---- 1 卡
export NGPUS=1
export SP=1

# ---- LoRA
export LORA_RANK=${LORA_RANK:-32}
export LORA_ALPHA=${LORA_ALPHA:-64}
export LORA_TARGETS=${LORA_TARGETS:-all-linear}

# FSDP 实现。默认 fsdp（FSDP1）= verl 默认、也是已经跑通 5 步的那条路。
# FSDP1 单卡下每步同步 adapter 都会在显存里整份克隆 52 GiB 基座（作业 54492286：
# 最低只剩 1.38 MiB），而且用配置消不掉 —— layered_summon 在 FSDP1 单卡下必然失败
# （作业 54535038）。fsdp2 没有这次克隆，layered_summon 也能用。
# 详见 train_rfam_2b.sh 的 LAYERED_SUMMON 段。
export FSDP_STRATEGY=${FSDP_STRATEGY:-fsdp}
if [ "$FSDP_STRATEGY" = fsdp2 ]; then
  export LAYERED_SUMMON=${LAYERED_SUMMON:-1}
else
  export LAYERED_SUMMON=${LAYERED_SUMMON:-0}
fi

# ---- 显存 / 主机内存
# vLLM 不再睡眠（free_cache_engine=False，见 train_rfam_2b.sh 里的说明），所以它全程
# 占着显存，训练时 FSDP 的 54 GB 基座要和它共存：
#   0.55 -> vLLM 拿 100 GiB（54 权重 + 46 KV）+ FSDP 54 = 154，再加激活就贴到 183 了
#   0.45 -> vLLM 拿 82 GiB（54 + 28 KV）+ FSDP 54 = 136，留 47 GiB 给激活和 LoRA 优化器
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.45}
export PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
export OPT_OFFLOAD=${OPT_OFFLOAD:-False}

# ---- batch（单卡权宜值，见上）
export TRAIN_BS=${TRAIN_BS:-64}
export MINI_BS=${MINI_BS:-16}

# ---- 评估 / 存盘 / 日志
export VAL_N=${VAL_N:-10}
export SAVE_FREQ=${SAVE_FREQ:-10}
export TEST_FREQ=${TEST_FREQ:-10}
export FILTER_WORKERS=${FILTER_WORKERS:-8}      # ≤ 分到的 CPU 数
export EXP_PREFIX=${EXP_PREFIX:-rfam_27b_lora}
export OUT=${OUT:-$PKG/runs/rfam_27b_lora_$(date +%m%d_%H%M)}

# ---- wandb：没有 key 就退到 offline，并把这件事说清楚，不要以为上传了
export WANDB_PROJECT=${WANDB_PROJECT:-rna_agentic_rl}
# key 是组织范围的话要显式设 WANDB_ENTITY，否则可能写到个人空间去。
# ⚠️ 在线模式会把解析后的完整配置、命令行和依赖清单一起上传；要不要上线、项目要不要公开，由人决定。
export WANDB_DIR=${WANDB_DIR:-$OUT}
if [ -n "${WANDB_API_KEY:-}" ]; then
  export LOGGER=${LOGGER:-'["console","wandb"]'}
  echo "[wandb] 在线模式，项目 $WANDB_PROJECT"
elif [ -f "$HOME/.netrc" ] && grep -q "wandb" "$HOME/.netrc" 2>/dev/null; then
  export LOGGER=${LOGGER:-'["console","wandb"]'}
  echo "[wandb] 用 ~/.netrc 里的凭证，项目 $WANDB_PROJECT"
else
  export WANDB_MODE=offline
  export LOGGER=${LOGGER:-'["console","wandb"]'}
  echo "[wandb] ⚠️ 没有 API key（WANDB_API_KEY 未设、~/.netrc 里也没有）→ 离线模式。"
  echo "[wandb]    曲线会落在 $WANDB_DIR/wandb/，事后 'wandb sync' 才会有链接。"
fi

echo "[run] 27B + LoRA r$LORA_RANK | 1 卡 | batch $TRAIN_BS × n${ROLLOUT_N:-8} | gpu_mem_util $GPU_MEM_UTIL | offload off | $FSDP_STRATEGY | layered_summon=$LAYERED_SUMMON"
exec bash "$PKG/train_rfam_2b.sh" "$@"
