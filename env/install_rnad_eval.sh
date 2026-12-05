#!/usr/bin/env bash
# 建 rnad_eval：统一验证环境（ViennaRNA 2.8.0），论文数字只认这个环境。
# 对应原作者 phase0/env/create_envs.sh 里的 conda 环境 rnad_eval，这里改用 uv + PyPI 的 ViennaRNA 轮子。
# 实测（2026-12-05）：用它重跑 make_rl_pool.py，得到的 rl_pool_v3 与 agentic_rl/results/rl_pool_v3_provenance.json
# 19 个字段逐项一致。
set -euo pipefail
source "$(dirname "$0")/common.sh"
V=$VENV_ROOT/rnad_eval
[ -e "$V" ] && die "$V 已存在；要重建请先删掉它"

uv venv --managed-python --python 3.11 "$V"   # 用 uv 自带的 Python（带头文件，编译扩展要用）
uv pip install --python "$V/bin/python" -r "$ENV_DIR/locks/rnad_eval.txt"

"$V/bin/python" - <<'EOF'
import RNA
assert RNA.__version__ == "2.8.0", RNA.__version__
s, e = RNA.fold("GGGGAAAACCCC")
assert (s, round(e, 2)) == ("((((....))))", -5.4), (s, e)
print(f"✅ rnad_eval 就绪：ViennaRNA {RNA.__version__}，折叠自检 {s} {e:.2f}")
EOF
