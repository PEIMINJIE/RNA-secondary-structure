#!/usr/bin/env bash
# 建 QW4-35B-A3B 的 RL 环境 qw4rl（2026-12-08）。
#
# 为什么要新建而不是复用 venvs/verl：
#   * 新模型的**训练侧实现**（transformers 里的 MoE 条件生成类）从 transformers 5.26.0 才有；
#   * **推理侧**：引擎 0.35.0 正式版的注册表里没有这个架构名，只有 nightly（main）有，
#     而且 nightly 才把 transformers 上限放到 <5.27；
#   * 训练框架 0.9.1 的引擎对接代码（vllm_async_server.py）与 0.10.0 相差 ~900 行，
#     0.10.0 是按引擎 0.34 写的，离 nightly 最近 → 用 0.10.0，--no-deps 越过它的版本钉
#     （它钉 transformers<5.19 / 引擎 ==0.34.0，官方没有任何一版支持这个组合，装完要实测）。
#   * 旧环境 $VENV_ROOT/verl（env/install_verl.sh 建的，2B / 27B 用）保持不动。
#
# 纯 CPU 可跑；不编译任何扩展（flash-attn / causal-conv1d 都先不装：新模型的 HF 实现
# 自带纯 torch 的门控递推，卷积核走 fallback；注意力先用 sdpa）。
#
# 用法: bash env/install_qw4rl.sh        需要 uv、git、能连外网
#   VENV_ROOT  环境放哪（默认 /root/venvs，与 env/common.sh 一致）→ 建出 $VENV_ROOT/qw4rl
#   VERL_SRC   训练框架 0.10.0 的源码目录（默认 $VENV_ROOT/src/verl-0.10.0；没有就由
#              env/fetch_verl010.sh 取上游 v0.10.0 并打上 env/patches/verl-0.10.0-local.patch）
# 实测跑通的那一组版本记在 env/locks/qw4rl.txt（推理引擎是 nightly，日期不同解析出的版本会不同；
# 要完全一致就按那个文件里的版本号装）。
set -euo pipefail
ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV_ROOT=${VENV_ROOT:-/root/venvs}
V=$VENV_ROOT/qw4rl
VERL_SRC=${VERL_SRC:-$VENV_ROOT/src/verl-0.10.0}
[ -e "$V" ] && { echo "❌ $V 已存在；要重建请先处理它"; exit 1; }
bash "$ENV_DIR/fetch_verl010.sh" "$VERL_SRC"
[ -f "$VERL_SRC/setup.py" ] || { echo "❌ 找不到训练框架源码 $VERL_SRC"; exit 1; }

uv venv --managed-python --python 3.12 "$V"
PY=$V/bin/python

echo "== 1/4 推理引擎 nightly（它自己钉 torch）+ transformers 5.26.x =="
# 引擎只从 nightly 索引解析（uv 默认 first-index：extra index 优先）；
# 版本号里带预发布标记是为了让 uv 允许这个包取 dev 版，其它包仍只取正式版。
uv pip install --python "$PY" --extra-index-url https://wheels.vllm.ai/nightly \
   "vllm>=0.35.0rc1.dev400" "transformers>=5.26,<5.27"
uv pip freeze --python "$PY" > "$V/freeze_step1.txt"
echo "第 1 步装了 $(wc -l < "$V/freeze_step1.txt") 个包"

echo "== 2/4 训练框架的运行依赖（以第 1 步结果为约束：不许动 torch / 引擎 / transformers）=="
cat > "$V/req_core.txt" <<'REQ'
pyzmq
msgspec
accelerate
codetiming
datasets
dill
hydra-core
numpy>=2.0.0
pandas
peft>=0.22.0
pyarrow>=19.0.0
pybind11
pylatexenc
ray[default]>=2.41.0
torchdata
wandb
packaging>=20.0
tensorboard
fastapi
uvicorn
mathruler
cachetools
einops
nvtx
safetensors
ViennaRNA==2.8.0
httpx
py-spy
REQ
uv pip install --python "$PY" -r "$V/req_core.txt" -c "$V/freeze_step1.txt"
# tensordict 必须**正好** 0.10.0，而且要单独、不带依赖装：
#   * 训练框架 0.10.0 的数据通路（list_of_dict_to_tensordict）断言 >=0.10，TransferQueue 0.2.0 声明 >=0.10.0，
#     框架自己声明 <=0.10.0 —— 交集只有 0.10.0；
#   * 0.10.0 依赖的 pyvers 0.1.0 把 packaging 钉在 <26，而第 1 步装的是 26.x。把 tensordict 写进上面的
#     req_core.txt，解析器会**不报错地**退回 0.8.3 —— 2026-12-08 第一版就是这样：环境自检只打印版本没有判断，
#     作业 54697839 跑到生成结束、往 TransferQueue 存轨迹时才逐条断言失败（白占两张卡 33 分钟）。
#   pyvers 是纯 Python 小包，那个上限只是保守写法；训练框架自带的 13 组 CPU 单元测试（352 项）在这个组合下全过。
uv pip install --python "$PY" --no-deps "tensordict==0.10.0" "pyvers==0.1.0"
# TransferQueue 按 0.10.0 的做法不带依赖装（它要的 ray / tensordict 上面已给）
uv pip install --python "$PY" --no-deps "TransferQueue>=0.1.12"
# cupy：训练框架 0.10.0 的 nccl 权重同步后端（rollout.checkpoint_engine.backend=nccl，训练卡 -> 推理卡）要它，
# 版本取框架自己 pyproject 里钉的那一个。以当前环境为约束装，不许它动已经装好的包。
uv pip freeze --python "$PY" > "$V/freeze_before_cupy.txt"
uv pip install --python "$PY" "cupy-cuda13x==14.0.1" -c "$V/freeze_before_cupy.txt"

echo "== 3/4 训练框架本体（可编辑安装、不带依赖）=="
uv pip install --python "$PY" --no-deps -e "$VERL_SRC"
uv pip freeze --python "$PY" > "$V/freeze_final.txt"

echo "== 4/4 自检（CPU 节点上能做的部分）=="
"$PY" - <<'PYEOF'
import codecs, importlib, os, re
out = {}
for m in ("torch", "transformers", "vllm", "peft", "ray", "tensordict", "verl", "accelerate", "RNA", "transfer_queue", "numpy"):
    try:
        mod = importlib.import_module(m)
        out[m] = getattr(mod, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out[m] = f"❌ {type(e).__name__}: {str(e)[:120]}"
for k, v in out.items():
    print(f"  {k:16s} {v}")
# 自检必须**判断**，不能只打印版本（第一版只打印，装错的 tensordict 0.8.3 就这么漏过去了）：
# 不带依赖装的包，它们的依赖声明在这里逐条核对；不满足就让脚本失败。
import importlib.metadata as md
from packaging.requirements import Requirement
from packaging.version import Version
bad = []
for dist in ("TransferQueue", "tensordict", "peft", "accelerate"):
    for r in md.requires(dist) or []:
        q = Requirement(r)
        if q.marker and not q.marker.evaluate({"extra": ""}):
            continue
        try:
            v = md.version(q.name)
        except md.PackageNotFoundError:
            bad.append(f"{dist} 要 {q.name}{q.specifier}：未安装")
            continue
        if q.specifier and not q.specifier.contains(Version(v), prereleases=True):
            bad.append(f"{dist} 要 {q.name}{q.specifier}：装的是 {v}")
for b in bad:
    print("  ❌", b)
assert not bad, "依赖声明不满足，见上面 ❌"
assert Version(md.version("tensordict")) >= Version("0.10"), "训练框架的数据通路要 tensordict >= 0.10"
print("  依赖声明核对：全部满足")
import verl.checkpoint_engine.nccl_checkpoint_engine as _nccl
assert _nccl.cp is not None and _nccl.collective is not None, "nccl 权重同步后端缺依赖（cupy / ray collective）"
print("  nccl 权重同步后端：依赖齐全")
import torch, transformers, vllm
print("  torch CUDA 构建:", torch.version.cuda)
fam = codecs.decode("Djra", "rot13")
cls = f"{fam}4MoeForConditionalGeneration"
print("  transformers 有新模型的训练类:", hasattr(transformers, cls))
vroot = os.path.dirname(vllm.__file__)
reg = open(os.path.join(vroot, "model_executor", "models", "registry.py"), encoding="utf-8").read()
print("  引擎注册表认这个架构名:", cls in reg)
low = fam.lower() + "4"
hits = []
for sub in ("tool_parsers", "reasoning", "entrypoints", "parser"):
    d = os.path.join(vroot, sub)
    for dp, _, fs in os.walk(d):
        for fn in fs:
            if fn.endswith(".py") and re.search(rf'["\']{low}["\']', open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()):
                hits.append(os.path.relpath(os.path.join(dp, fn), vroot))
print(f"  引擎里按该名字注册的解析器文件 {len(hits)} 个:", hits[:8])
PYEOF
du -sh "$V" | sed 's/^/  环境大小: /'
echo "✅ 建完：source $V/bin/activate"
