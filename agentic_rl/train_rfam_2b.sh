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
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$PKG")
source /root/venvs/verl/bin/activate      # 必须激活：flashinfer 即时编译要 venv 里的 ninja

MODEL=${MODEL:-/root/models/Qwen3.5-2B}
DATA=${DATA:-$PKG/data/verl_rfam}        # 全池。干净池（剔掉脚手架自解）是 verl_rfam_hard
OUT=${OUT:-$PKG/runs/rfam_2b_$(date +%m%d_%H%M)}
NGPUS=${NGPUS:-2}

# ---- 靶标窗口与长度预算（两者必须配套，仓库记过「池建到 450、命令行写 70，前面全白做」）
MAX_STRUCT_LEN=${MAX_STRUCT_LEN:-400}
MAX_PROMPT=${MAX_PROMPT:-2048}            # 实测 400 nt 靶标 prompt 1582 tok
MAX_RESPONSE=${MAX_RESPONSE:-8192}        # 含工具返回；400 nt 最坏情况 6416 tok
MAX_TURNS=${MAX_TURNS:-4}
MAX_PARALLEL=${MAX_PARALLEL:-4}           # 历史 ~30% 的轮次是多调的，96% ≤4
MAX_TOOL_RESP=${MAX_TOOL_RESP:-1152}      # pair_table 在 400 nt 要 1115 tok，默认 256 会把它截废

# ---- batch
if [ "${SMOKE:-0}" = 1 ]; then
  # 冒烟：步数少、不跑 val；batch 仍可用 TRAIN_BS / MINI_BS 覆盖
  TRAIN_BS=${TRAIN_BS:-32}; MINI_BS=${MINI_BS:-32}; STEPS=${STEPS:-2}
  VAL_BEFORE=False; TEST_FREQ=-1
else
  TRAIN_BS=${TRAIN_BS:-1024}; MINI_BS=${MINI_BS:-256}; STEPS=${STEPS:-200}
  VAL_BEFORE=${VAL_BEFORE:-True}; TEST_FREQ=${TEST_FREQ:-10}
fi
ROLLOUT_N=${ROLLOUT_N:-8}
# DAPO Dynamic Sampling：std==0 的组被丢掉并重采，所以要多生成一些备用
GEN_BS=${GEN_BS:-$((TRAIN_BS * 3 / 2))}
MICRO_BS=${MICRO_BS:-1}                   # 8192+ token 的序列，每卡一条
SP=${SP:-2}                               # ulysses sequence parallel，切长序列

# ---- 预算假设自检（reward 在轨迹结束时数花费，不在工具层切断，前提是预算不会触发）
BUDGET=${BUDGET:-30}
python - "$MAX_TURNS" "$MAX_PARALLEL" "$BUDGET" <<'PY'
import sys
t, p, b = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
worst = t * p * 1.0
assert worst < b, (f"最坏花费 {worst} ≥ budget {b}：工具层没有切断，预算会失效。"
                   f"把 max_turns/max_parallel 调小，或改成共享 ToolSession 并在工具层切断。")
print(f"[check] 最坏花费 {worst} mfe-等效 < budget {b} ✅ 预算不会触发，reward 侧记账口径成立")
PY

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

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=False \
  algorithm.use_kl_in_reward=False \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.metric=reward \
  algorithm.filter_groups.max_inflight_gen_batches="${MAX_INFLIGHT_GEN:-4}" \
  data.gen_batch_size="$GEN_BS" \
  data.train_files="$DATA/train.parquet" \
  data.val_files="$DATA/val.parquet" \
  data.train_batch_size="$TRAIN_BS" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESPONSE" \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers="${FILTER_WORKERS:-32}" \
  data.truncation=error \
  data.return_raw_chat=True \
  custom_reward_function.path="$PKG/verl_rna/reward.py" \
  custom_reward_function.name=compute_score \
  reward.custom_reward_function.path="$PKG/verl_rna/reward.py" \
  reward.custom_reward_function.name=compute_score \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BS" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0.0 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="$SP" \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size="$SP" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BS" \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.format="${TOOL_FORMAT:-qwen3_coder}" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls="$MAX_PARALLEL" \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length="$MAX_TOOL_RESP" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$PKG/verl_rna/tool_config.yaml" \
  trainer.logger='["console"]' \
  trainer.project_name=rna_agentic_rl \
  trainer.experiment_name="rfam_2b_$(basename "$OUT")" \
  trainer.n_gpus_per_node="$NGPUS" trainer.nnodes=1 \
  trainer.total_training_steps="$STEPS" \
  trainer.val_before_train="$VAL_BEFORE" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.save_freq=${SAVE_FREQ:--1} \
  trainer.default_local_dir="$OUT/ckpt" \
  trainer.rollout_data_dir="$OUT/rollouts" \
  trainer.validation_data_dir="$OUT/val_rollouts" \
  "$@" 2>&1 | tee "$OUT/train.log"
