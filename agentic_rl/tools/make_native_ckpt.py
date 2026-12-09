"""把 QW4-35B-A3B 另存成「训练侧免转换」的权重目录（native 布局）。

## 为什么需要

transformers 加载这个模型时要做两类**加载期转换**，都在主机内存里产生匿名内存：
  * n-gram 查表嵌入：磁盘上是 128 个分片，加载时在 CPU 上拼成一张 ~38 GiB 的表
    （转换规则里写死 force_cpu=True）；
  * MoE 专家：磁盘上是逐专家的小张量，加载时堆叠成每层一个 3 维张量（合计 ~62 GiB）。
训练框架的 FSDP worker 是「先在 CPU 上 from_pretrained，再搬上显卡」，于是主机内存要
~100 GiB。RL 作业的主机内存只有 ~30 GiB 时放不下（作业 54677997 就是在拼表时被 OOM 杀的）。

做法：在内存充裕的 CPU 作业里按**官方路径**加载一次，把加载完成后的 state_dict
（已经是模型自己的键名和形状）原样落盘。之后从这个目录加载时没有任何键匹配转换规则，
全部走 safetensors mmap —— 主机内存只剩文件页（可回收），匿名内存接近 0。

权重数值与官方加载结果逐张量校验（另起进程，位置加权校验和）。
推理引擎仍然用原目录（它有自己的加载器，认原始分片）。

用法（CPU 即可；转换时主机内存峰值 ~100 GiB、约 35 分钟；校验另起一个进程）:
  python agentic_rl/tools/make_native_ckpt.py --src <模型目录> --dst <模型目录>-native
  python agentic_rl/tools/make_native_ckpt.py --verify <模型目录>-native
之后启动脚本 train_rfam_qw4_2card_lora.sh 会自动把 VERL_TRAINER_WEIGHTS_PATH 指到这个目录
（训练框架的本地补丁 env/patches/verl-0.10.0-local.patch 读这个变量）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time


def rss() -> dict:
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("RssAnon", "RssFile", "VmHWM")):
            k, v = line.split(":")
            out[k] = round(int(v.split()[0]) / 2**20, 2)
    return out


def checksum(t) -> list[int]:
    """位置加权校验和（分块算，不复制整张表）。对分块顺序敏感。"""
    import torch
    flat = t.detach().reshape(-1)
    if flat.dtype in (torch.bfloat16, torch.float16):
        flat = flat.view(torch.int16)
    elif flat.dtype == torch.float32:
        flat = flat.view(torch.int32)
    elif flat.dtype == torch.float64:
        flat = flat.view(torch.int64)
    elif flat.dtype == torch.bool:
        flat = flat.to(torch.uint8)
    s1 = 0
    s2 = 0
    step = 1 << 26
    for j, i in enumerate(range(0, flat.numel(), step)):
        c = flat[i:i + step].to(torch.int64)
        a = int(c.sum())
        s1 = (s1 + a) & 0xFFFFFFFFFFFFFFFF
        s2 = (s2 + (j + 1) * a + int((c[::4097] * 31).sum())) & 0xFFFFFFFFFFFFFFFF
    return [s1, s2]


def load(path: str):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(path)
    t0 = time.time()
    model, info = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, config=cfg, low_cpu_mem_usage=True, output_loading_info=True)
    info = {k: (len(v) if hasattr(v, "__len__") else v) for k, v in info.items()}
    print(f"[load] {time.time() - t0:.0f} s  loading_info(条数) {info}  进程内存 {rss()}", flush=True)
    return model, info


def convert(src: str, dst: str, shard_gib: float) -> int:
    import torch
    from safetensors.torch import save_file
    os.makedirs(dst, exist_ok=True)
    model, info = load(src)
    sd = model.state_dict()
    n = sum(v.numel() for v in sd.values())
    print(f"[conv] state_dict {len(sd)} 个张量，{n / 1e9:.3f} B 个元素，"
          f"{sum(v.numel() * v.element_size() for v in sd.values()) / 2**30:.2f} GiB", flush=True)
    big = sorted(((v.numel() * v.element_size(), k, list(v.shape)) for k, v in sd.items()), reverse=True)[:4]
    for b, k, s in big:
        print(f"        最大的张量: {k}  {s}  {b / 2**30:.2f} GiB", flush=True)

    sums = {}
    t0 = time.time()
    for k, v in sd.items():
        sums[k] = {"shape": list(v.shape), "dtype": str(v.dtype), "cs": checksum(v)}
    print(f"[conv] 校验和 {time.time() - t0:.0f} s", flush=True)

    # 分片：单个张量超过上限的独占一个文件
    limit = int(shard_gib * 2**30)
    groups, cur, cur_b = [], {}, 0
    for k, v in sd.items():
        b = v.numel() * v.element_size()
        if b >= limit:
            groups.append({k: v})
            continue
        if cur and cur_b + b > limit:
            groups.append(cur); cur, cur_b = {}, 0
        cur[k] = v; cur_b += b
    if cur:
        groups.append(cur)
    wm = {}
    t0 = time.time()
    for i, g in enumerate(groups, 1):
        fn = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        save_file({k: v.contiguous() for k, v in g.items()}, os.path.join(dst, fn), metadata={"format": "pt"})
        for k in g:
            wm[k] = fn
        if i % 5 == 0 or i == len(groups):
            print(f"[conv] 写了 {i}/{len(groups)} 个分片  {time.time() - t0:.0f} s  {rss()}", flush=True)
    total = sum(v.numel() * v.element_size() for v in sd.values())
    with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total, "layout": "native-state-dict"}, "weight_map": wm}, f, indent=1)
    with open(os.path.join(dst, "native_checksums.json"), "w", encoding="utf-8") as f:
        json.dump(sums, f)
    # 非权重文件：符号链接回原目录（config / tokenizer / 模板 / 远程代码）
    n_link = 0
    for fn in sorted(os.listdir(src)):
        sp = os.path.join(src, fn)
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json" or fn.startswith(".cache"):
            continue
        dp = os.path.join(dst, fn)
        if os.path.lexists(dp):
            os.unlink(dp)
        os.symlink(os.path.realpath(sp), dp)
        n_link += 1
    print(f"[conv] 完成：{len(groups)} 个分片 + 索引 + 校验和；符号链接 {n_link} 个非权重文件", flush=True)
    return 0


def verify(dst: str) -> int:
    import torch
    sums = json.load(open(os.path.join(dst, "native_checksums.json"), encoding="utf-8"))
    model, info = load(dst)
    bad_info = {k: v for k, v in info.items() if v}
    print(f"[verify] 加载后进程内存 {rss()}  （RssAnon 就是训练侧 CPU 加载要的匿名内存）", flush=True)
    sd = model.state_dict()
    miss = [k for k in sums if k not in sd]
    extra = [k for k in sd if k not in sums]
    bad = []
    t0 = time.time()
    for i, (k, v) in enumerate(sd.items()):
        e = sums.get(k)
        if e is None:
            continue
        if list(v.shape) != e["shape"] or str(v.dtype) != e["dtype"] or checksum(v) != e["cs"]:
            bad.append(k)
    print(f"[verify] 逐张量校验 {time.time() - t0:.0f} s：{len(sd)} 个张量，不一致 {len(bad)}，"
          f"缺 {len(miss)}，多 {len(extra)}，loading_info 非空项 {bad_info}", flush=True)
    for k in (bad + miss + extra)[:10]:
        print("   ", k)
    ok = not (bad or miss or extra or bad_info)
    print("[verify] ✅ native 目录与官方加载结果逐张量一致" if ok else "[verify] ❌ 不一致，见上", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--verify")
    ap.add_argument("--shard-gib", type=float, default=4.0)
    a = ap.parse_args()
    if a.verify:
        sys.exit(verify(a.verify))
    sys.exit(convert(a.src, a.dst, a.shard_gib))
