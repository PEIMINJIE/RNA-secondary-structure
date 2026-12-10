#!/usr/bin/env bash
# 取训练框架 verl 0.10.0 的源码，并打上本仓库的本地补丁（env/patches/verl-0.10.0-local.patch）。
#
# 为什么要 0.10.0：新模型（4 系 MoE）的 RL 用的是它的 separate_async 训练器和对新版推理引擎的对接；
# third_party/verl 里随库带的是 0.9.1（2B / 27B 那套环境用），两者互不影响。
#
# 本地补丁（2026-12-10 重新生成：在干净的 v0.10.0 上打完与 $VENV_ROOT/src/verl-0.10.0 逐文件一致），共 10 个文件：
#   对 Qwen3.5-35B-A3B（当前主线）起作用的：
#     models/transformers/qwen3_5.py        transformers 5.26 删了 Qwen3_5CausalLMOutputWithPast，改用通用输出类（3 行兼容）
#     workers/rollout/vllm_rollout/utils.py VERL_MTP_DRAFTER_SYNC=0：MTP drafter 用磁盘权重，不随 actor 同步（actor 没有 MTP 层）
#     workers/engine/fsdp/transformer_impl.py  VERL_LORA_MERGE_OUT_OF_PLACE=1（LoRA 合并导出不做原地合并）、
#                                           VERL_MB_TIMING / 阶段计时日志、注册 torch_varlen 注意力后端（备选，默认不用）
#     models/transformers/torch_varlen_attn.py  上面那个备选后端（ATTN_IMPL=torch_varlen 时才用）
#     experimental/agent_loop/tool_agent_loop.py  每条轨迹的 生成 / 工具 耗时日志（VERL_AGENT_TIMING=1 才打）
#   只对 Qwen4（model_type 判断，Qwen3.5 不触发）：
#     utils/fsdp_utils.py（FSDP2 嵌套包装顺序，只在有嵌套时重排）、
#     utils/tokenizer/continuous_token_wiring.py、models/transformers/monkey_patch.py、
#     models/transformers/qwen4_moe_sp.py、models/transformers/qwen4_moe_fused.py（默认关）、transformer_impl.py 里的打包键名
#
# 用法:
#   bash env/fetch_verl010.sh [目标目录]      默认 $VENV_ROOT/src/verl-0.10.0（放在仓库外面）
# 已经取过且补丁没变就直接跳过。目标目录存在但对不上时不会动它，会报错让人来处理。
set -euo pipefail
ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UPSTREAM=${UPSTREAM:-https://github.com/volcengine/verl.git}
TAG=${TAG:-v0.10.0}
# 锁定到 commit，不只锁 tag —— tag 是可以被上游移动的。
WANT_SHA=${WANT_SHA:-769b3e600203af5257caad7b7cdb4588b75e4e2e}
DEST=${1:-${VERL_SRC:-${VENV_ROOT:-/root/venvs}/src/verl-0.10.0}}
PATCH=$ENV_DIR/patches/verl-0.10.0-local.patch
STAMP=$DEST/.fetch_stamp
die() { echo "❌ $*" >&2; exit 1; }

[ -f "$PATCH" ] || die "找不到补丁 $PATCH"
want="$WANT_SHA $(sha256sum "$PATCH" | cut -d' ' -f1)"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$want" ]; then
  echo "✅ $DEST 已是 $TAG + 当前补丁，跳过"
  exit 0
fi
[ -e "$DEST" ] && die "$DEST 已存在，但不是「$TAG + 当前补丁」（或缺 stamp）。确认里面没有要留的改动后删掉它再跑"

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
echo "clone $UPSTREAM @ $TAG ..."
git clone --quiet --depth 1 --branch "$TAG" "$UPSTREAM" "$TMP/verl"
got=$(git -C "$TMP/verl" rev-parse HEAD)
[ "$got" = "$WANT_SHA" ] || die "commit 不对：拿到 $got，期望 $WANT_SHA（上游可能移动了 $TAG）"

mkdir -p "$DEST"
git -C "$TMP/verl" archive --format=tar HEAD | tar -x -C "$DEST"
[ -f "$DEST/setup.py" ] || die "导出后缺 setup.py"
# 补丁里有一段是零上下文的（-U0），所以要 --unidiff-zero
( cd "$DEST" && git apply --unidiff-zero "$PATCH" ) || die "补丁打不上：$PATCH"
echo "$want" > "$STAMP"
echo "✅ 就绪：$DEST（$TAG @ ${got:0:12} + $(basename "$PATCH")）"
