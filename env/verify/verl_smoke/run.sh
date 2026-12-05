#!/usr/bin/env bash
# verl 端到端冒烟：玩具加法数据 + GRPO（Dr.GRPO 的两个开关）跑 2 步。
# 覆盖 Ray 启动、FSDP 训练、vLLM rollout、权重同步、奖励、优势估计。
# 用法: bash run.sh [模型目录] [输出目录]      GPU 数取 NGPUS（默认：本机有 2 张以上就用 2 张，否则 1 张）
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../common.sh"
MODEL=${1:-$MODEL_DIR}
OUT=${2:-/tmp/verl_smoke_$$}
NGPUS=${NGPUS:-$(( $(nvidia-smi -L | wc -l) >= 2 ? 2 : 1 ))}
source "$VENV_ROOT/verl/bin/activate"          # 必须激活：flashinfer 即时编译要用 venv 里的 ninja
python "$HERE/make_toy_data.py" "$OUT" || exit 1
cd "$OUT"
export TOKENIZERS_PARALLELISM=false
start=$(date +%s)
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=False \
  data.train_files="$OUT/train.parquet" data.val_files="$OUT/val.parquet" \
  data.train_batch_size=8 data.max_prompt_length=256 data.max_response_length=256 \
  data.filter_overlong_prompts=True data.truncation=error \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  trainer.logger='["console"]' trainer.project_name=env_smoke trainer.experiment_name=verl_smoke \
  trainer.n_gpus_per_node="$NGPUS" trainer.nnodes=1 trainer.total_training_steps=2 \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.default_local_dir="$OUT/ckpt" \
  > "$OUT/train.log" 2>&1
rc=$?
echo "verl 冒烟 rc=$rc 用时 $(( $(date +%s) - start ))s  日志: $OUT/train.log"
grep -E 'step:[0-9]+ ' "$OUT/train.log" | sed -E 's/\x1b\[[0-9;]*m//g; s/ - /\n/g' \
  | grep -E '^.*step:[0-9]+$|^step:|critic/score/mean|actor/pg_loss|actor/grad_norm|timing_s/step' || true
n=$(grep -cE 'step:[0-9]+ ' "$OUT/train.log")
if [ "$rc" -eq 0 ] && [ "$n" -ge 2 ]; then echo "✅ verl 端到端通过（$n 步）"; exit 0; fi
echo "❌ verl 端到端失败，日志末尾："; grep -E 'Error|Traceback' "$OUT/train.log" | tail -n 8
exit 1
