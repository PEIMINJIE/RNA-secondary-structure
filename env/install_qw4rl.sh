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
# 推理引擎钉到 12-08 实测跑通的那个 nightly commit（087f3bfe3，0.35.0rc1.dev563）。不钉的话每天解析出的版本不同
# （12-09 解析到 dev670）；权重热更新这条路径对引擎版本很敏感（见训练脚本开头 12-08 的教训）。要换版本就设 VLLM_SPEC。
VLLM_SPEC=${VLLM_SPEC:-"vllm @ https://wheels.vllm.ai/087f3bfe386780135d897e384d2fdfe70ac3ff0d/vllm-0.35.0rc1.dev563%2Bg087f3bfe3-cp38-abi3-manylinux_2_28_x86_64.whl"}
uv pip install --python "$PY" --extra-index-url https://wheels.vllm.ai/nightly \
   "$VLLM_SPEC" "transformers>=5.26,<5.27"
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
# tensordict 还要 importlib_metadata。12-08 那天的引擎 nightly 顺带装了它，12-09 的没有 —— 不带依赖装的包
# 漏掉的依赖只能在这里显式补（自检会逐条核对，漏了就失败）。
uv pip freeze --python "$PY" | grep -v -e '^-e' -e 'file://' > "$V/freeze_before_td_deps.txt"
uv pip install --python "$PY" "importlib-metadata==10.2.0" -c "$V/freeze_before_td_deps.txt"
# TransferQueue 按 0.10.0 的做法不带依赖装（它要的 ray / tensordict 上面已给）
uv pip install --python "$PY" --no-deps "TransferQueue>=0.1.12"
# cupy：训练框架 0.10.0 的 nccl 权重同步后端（rollout.checkpoint_engine.backend=nccl，训练卡 -> 推理卡）要它，
# 版本取框架自己 pyproject 里钉的那一个。以当前环境为约束装，不许它动已经装好的包。
uv pip freeze --python "$PY" > "$V/freeze_before_cupy.txt"
uv pip install --python "$PY" "cupy-cuda13x==14.0.1" -c "$V/freeze_before_cupy.txt"

# 线性注意力 / 短卷积的 kernel（2026-12-09 加）。训练侧要用 use_dynamic_bsz=True（一个 micro batch 拼多条序列）时
# **必须有**：transformers 的纯 torch 回退实现隔不开拼在一起的序列（带 seq_idx 直接抛错），
# 而且慢（它自己的警告是 "much slower"）。fla 是纯 triton；causal-conv1d 没有 torch 2.14 的预编译包，现场编，
# 架构默认取本机 GPU（B200 = 10.0），CPU 节点上编要显式给 TORCH_CUDA_ARCH_LIST。约 8 分钟。
uv pip freeze --python "$PY" | grep -v -e '^-e' -e 'file://' > "$V/freeze_before_kernels.txt"
uv pip install --python "$PY" "flash-linear-attention==0.6.1" -c "$V/freeze_before_kernels.txt"
ARCH=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1)}
[ -n "$ARCH" ] || { echo "❌ 没有 GPU 可探测架构；设 TORCH_CUDA_ARCH_LIST（B200 是 10.0）"; exit 1; }
( export CUDA_HOME=${CUDA13_HOME:-/usr/local/cuda} PATH="${CUDA13_HOME:-/usr/local/cuda}/bin:$PATH" \
         CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-64} TORCH_CUDA_ARCH_LIST="$ARCH"
  uv pip install --python "$PY" --no-build-isolation --no-cache "causal-conv1d==1.7.0" -c "$V/freeze_before_kernels.txt" )

# flash-attn（2026-12-10 加，Qwen3.5-35B-A3B 训练侧注意力用它：attn_implementation=flash_attention_2）。
# 没有 torch 2.14 的预编译包，从 sdist 现场编；torch 2.14 的头文件要 C++20，而 flash-attn 2.8.3 的 setup.py 写死 c++17，
# 所以先把 setup.py 里的 -std=c++17 改成 -std=c++20。FLASH_ATTN_CUDA_ARCHS 只编本机架构（B200 = 100），96 线程约 3 分钟。
# 正确性：env/verify/qw35_varlen_equiv.py（打包 + Ulysses SP=1/2 与逐条前向一致，阴性对照 FAIL）。
FA_ARCH=${FLASH_ATTN_CUDA_ARCHS:-$(echo "$ARCH" | tr -d '.')}
FA_TMP=$(mktemp -d)
curl -sfL https://files.pythonhosted.org/packages/source/f/flash_attn/flash_attn-2.8.3.tar.gz | tar -xz -C "$FA_TMP"
sed -i 's/-std=c++17/-std=c++20/g' "$FA_TMP/flash_attn-2.8.3/setup.py"
( export CUDA_HOME=${CUDA13_HOME:-/usr/local/cuda} PATH="${CUDA13_HOME:-/usr/local/cuda}/bin:$PATH" \
         FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="$FA_ARCH" MAX_JOBS=${MAX_JOBS:-64}
  uv pip install --python "$PY" --no-build-isolation --no-deps --no-cache "$FA_TMP/flash_attn-2.8.3" )
rm -rf "$FA_TMP"

echo "== 3/4 训练框架本体（可编辑安装、不带依赖）=="
uv pip install --python "$PY" --no-deps -e "$VERL_SRC"
uv pip freeze --python "$PY" > "$V/freeze_final.txt"

echo "== 4/4 自检（CPU 节点上能做的部分）=="
"$PY" - <<'PYEOF'
import codecs, importlib, os, re
out = {}
for m in ("torch", "transformers", "vllm", "peft", "ray", "tensordict", "verl", "accelerate", "RNA", "transfer_queue", "numpy",
          "fla", "causal_conv1d", "flash_attn"):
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
for k, v in out.items():
    if str(v).startswith("❌"):
        bad.append(f"{k} 导入失败")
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
