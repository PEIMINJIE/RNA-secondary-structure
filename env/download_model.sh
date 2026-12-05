#!/usr/bin/env bash
# 下载骨干模型（仓库里的别名 QW3.5-2B = Qwen/Qwen3.5-2B，对话版，不是 -Base），
# 然后在 agentic_rl/ 下建 models/QW3.5-2B 软链接（仓库脚本默认读这个路径）。
#
# 版本固定在 2026-12-05 实测用的 revision。WITH_9B=1 时顺带下载 9B（约 19 GB）。
# 公开模型，不需要 HF token（不设 token 只是限速）。
set -euo pipefail
source "$(dirname "$0")/common.sh"

HF=${HF:-$(command -v hf || echo "$VENV_ROOT/qw35/bin/hf")}
[ -x "$HF" ] || die "找不到 hf 命令行（装好 qw35 后会有 $VENV_ROOT/qw35/bin/hf）"

dl() {  # repo  revision  目标目录
  echo "下载 $1@$2 -> $3"
  "$HF" download "$1" --revision "$2" --local-dir "$3"
}

dl Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc "$MODEL_ROOT/Qwen3.5-2B"
want=aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1
got=$(sha256sum "$MODEL_ROOT/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors" | cut -d' ' -f1)
[ "$got" = "$want" ] || die "2B 权重 sha256 不对：$got"
echo "✅ 2B 权重 sha256 校验通过"

if [ "${WITH_9B:-0}" = 1 ]; then
  dl Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a "$MODEL_ROOT/Qwen3.5-9B"
fi

for pkg in agentic_rl; do
  mkdir -p "$REPO_ROOT/$pkg/models"
  ln -sfn "$MODEL_ROOT/Qwen3.5-2B" "$REPO_ROOT/$pkg/models/QW3.5-2B"
  if [ "${WITH_9B:-0}" = 1 ]; then
    ln -sfn "$MODEL_ROOT/Qwen3.5-9B" "$REPO_ROOT/$pkg/models/QW3.5-9B"
  fi
done
ls -l "$REPO_ROOT"/agentic_rl/models/ | grep -- '->'

# 仓库没有 .gitignore：把这两个软链接目录写进本地的 .git/info/exclude（不提交），免得被误加进 git
if EX=$(git -C "$REPO_ROOT" rev-parse --git-path info/exclude 2>/dev/null); then
  case $EX in /*) ;; *) EX=$REPO_ROOT/$EX ;; esac
  mkdir -p "$(dirname "$EX")"
  for p in agentic_rl/models/; do
    grep -qxF "$p" "$EX" 2>/dev/null || echo "$p" >> "$EX"
  done
fi
