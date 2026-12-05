#!/usr/bin/env bash
# 一键体检：依次检查三个环境。包版本逐个对锁文件，然后在 GPU 上真跑前向、反向、推理和训练。
# 只用玩具输入，不碰仓库的实验代码和数据。
#
# 用法：bash env/verify/run_all.sh            完整，约 5 分钟（某台机器第一次起 vLLM 要多约 6 分钟即时编译）
#       bash env/verify/run_all.sh --quick    跳过 vLLM 探针和 verl 端到端冒烟，约 1.5 分钟
# venv 或模型不在默认位置时：VENV_ROOT=... MODEL_DIR=... bash env/verify/run_all.sh
# 每一项的完整输出都在 LOG_DIR（默认 /tmp/env_verify.XXXX）。
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
[ -f "$MODEL_DIR/config.json" ] || die "找不到模型 $MODEL_DIR（先跑 env/download_model.sh，或设 MODEL_DIR）"
LOG_DIR=${LOG_DIR:-$(mktemp -d /tmp/env_verify.XXXX)}
mkdir -p "$LOG_DIR"
n_ok=0; n_bad=0

check() {   # 编号  环境  说明  命令...（在激活了该环境的子 shell 里跑）
  local id=$1 venv=$2 what=$3; shift 3
  local log="$LOG_DIR/$id.log" t0
  t0=$(date +%s)
  printf '%-3s %-10s %-34s ' "$id" "$venv" "$what"
  if ( source "$VENV_ROOT/$venv/bin/activate" && "$@" ) > "$log" 2>&1; then
    printf '✅ %4ss\n' $(( $(date +%s) - t0 )); n_ok=$((n_ok + 1))
  else
    printf '❌ %4ss  日志 %s\n' $(( $(date +%s) - t0 )) "$log"; n_bad=$((n_bad + 1))
  fi
}

lock_matches() {   # 已装的包和 env/locks/<环境>.txt 逐行一致（verl 自己是可编辑安装，不在锁文件里）
  diff <(uv pip freeze --python "$VIRTUAL_ENV/bin/python" | grep -v '^-e ') \
       <(grep -vE '^(#|$)' "$ENV_DIR/locks/$1.txt") && echo "与锁文件一致"
}

RNA_CHECK='
import sys, RNA
s, e = RNA.fold("GGGGAAAACCCC")
print(RNA.__version__, s, round(e, 2))
sys.exit(0 if RNA.__version__ == sys.argv[1] and (s, round(e, 2)) == ("((((....))))", -5.4) else 1)'

VERL_SRC_CHECK='
import os, sys, verl
p = os.path.realpath(verl.__file__)
print(verl.__version__, p)
sys.exit(0 if p.startswith(os.path.realpath(sys.argv[1]) + os.sep) else 1)'

echo "模型 $MODEL_DIR | venv 在 $VENV_ROOT | 日志 $LOG_DIR"
check 1  rnad_eval "包版本与锁文件一致"             lock_matches rnad_eval
check 2  rnad_eval "ViennaRNA 2.8.0 折叠"            python -I -c "$RNA_CHECK" 2.8.0
check 3  qw35      "包版本与锁文件一致"             lock_matches qw35
check 4  qw35      "ViennaRNA 2.7.0 折叠"            python -I -c "$RNA_CHECK" 2.7.0
check 5  qw35      "加载/训练前反向/生成（sdpa）"    python -I "$HERE/gpu_probe.py" "$MODEL_DIR"
check 6  qw35      "DeltaNet 走快路径（内核追踪）"   python -I "$HERE/kernel_trace.py" "$MODEL_DIR"
check 7  qw35      "DeltaNet 梯度数值正确"           python -I "$HERE/gdn_grad_check.py"
check 8  verl      "包版本与锁文件一致"             lock_matches verl
check 9  verl      "verl 来自 third_party/verl"      python -I -c "$VERL_SRC_CHECK" "$REPO_ROOT/third_party/verl"
check 10 verl      "ViennaRNA 2.8.0 折叠"            python -I -c "$RNA_CHECK" 2.8.0
check 11 verl      "加载/训练前反向/生成（FA2）"     python -I "$HERE/gpu_probe.py" "$MODEL_DIR" --attn flash_attention_2
check 12 verl      "DeltaNet 走快路径（内核追踪）"   python -I "$HERE/kernel_trace.py" "$MODEL_DIR"
check 13 verl      "DeltaNet 梯度数值正确"           python -I "$HERE/gdn_grad_check.py"
if [ "$QUICK" = 0 ]; then
  check 14 verl    "vLLM 推理 + 工具调用"            python "$HERE/vllm_probe.py" "$MODEL_DIR"
  check 15 verl    "verl GRPO 端到端 2 步"           bash "$HERE/verl_smoke/run.sh" "$MODEL_DIR" "$LOG_DIR/verl_smoke"
fi
echo
echo "通过 $n_ok 项，失败 $n_bad 项（日志 $LOG_DIR）"
[ "$n_bad" -eq 0 ]
