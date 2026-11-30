#!/usr/bin/env python3
"""campaign_spec v2 的统一驱动。相对 Phase 0 的 run_campaign.py，三处根本改动：

1. **控制从墙钟改成步数**（spec §5.2）。每个方法的步数由折叠预算 B 换算而来
   （换算系数在 harness/steps_per_fold.json，由 --steps-override 的标定跑测出）。
   这样方法是**正常退出**、自己打印最终最好解 —— spec §5.1 的「撞闸无输出」
   从根上消失，不需要给四个方法各打一个 checkpoint 补丁。
2. **墙钟只当保险丝**（spec §4）。--fuse-sec 设到正常情况下不该响；响了就如实记
   censored=true，并尽量从已经流出来的 stdout 里把当前最好解捞出来。
3. **分类型真计数**（spec §1）。mfe / pf / subopt 分开记，并标注每个方法是
   精确还是估计。DesiRNA 的 mp.Pool 子进程靠 foldcount 的周期性落盘覆盖。

用法：
    python -I harness/run_campaign_v2.py --method desirna --bench v2 --seed 0 \
        --fold-budget 100000 --out results/campaignV2/desirna_v2_s0.jsonl
    # 标定（固定步数，测出 折叠/步）：
    python -I harness/run_campaign_v2.py --method samfeo --bench v2 --ids 1,2,3 \
        --steps-override 500 --out /tmp/cal.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

BENCHES = {
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "v1": "data/eterna100/eterna100_v1.jsonl",
    "taneda29": "data/taneda/taneda29.jsonl",
    "taneda27": "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}

# spec §6：每个方法该给几个核
CPUS = {"nemo": 1, "samfeo": 1, "rnainverse": 1, "desirna": 10, "samplingdesign": 64}

# 每个方法「一步 ≈ 几次计入预算的折叠」。samplingdesign 是结构性恒等式
# （每步求值 sample_size 个样本），其余由标定跑测出，存在 steps_per_fold.json。
FPS_PATH = os.path.join(ROOT, "harness", "steps_per_fold.json")
DEFAULT_FPS = {"samfeo": 1.0, "desirna": 10.0, "samplingdesign": 2500.0}

NMC_RE = re.compile(r"^NMC:\s+(\S+)")
STR_RE = re.compile(r"^STR:\s+(\S+)\s+(-?[\d.]+)\s+(\d+)\s+(\d+)")
CNT_RE = re.compile(r"^CNT:\s+fold=(\d+)\s+eval_structure=(\d+)\s+stop=(\d+)\s+elapsed=([\d.]+)")
SAMFEO_DIST_RE = re.compile(r"dist_best:\s*\((\d+),\s*'([ACGU]+)'\)")
SAMFEO_PROB_RE = re.compile(r"prob_best:\s*\(([\d.eE+-]+),\s*'([ACGU]+)'\)")
SAMFEO_ITER_RE = re.compile(r"iter:\s*(\d+).*?mfe count:\s*(\d+).*?umfe count:\s*(\d+)")
SD_BEST_RE = re.compile(r"Best Design:\s+([ACGU]+)\s+([\d.eE+-]+)")
SD_STEPBEST_RE = re.compile(r"^best samples\s*$")
SD_SEQ_RE = re.compile(r"^([ACGU]+)\s+([\d.eE+-]+)\s*$")
SD_STEP_RE = re.compile(r"^step:\s*(\d+),")
SD_HDR_RE = re.compile(r"sample size:\s*(\d+).*?best k samples listed:\s*(\d+)")
SD_THREADS_RE = re.compile(r"num threads:\s*(\d+)")


def load_fps() -> dict:
    fps = dict(DEFAULT_FPS)
    if os.path.exists(FPS_PATH):
        try:
            fps.update({k: v["folds_per_step"]
                        for k, v in json.load(open(FPS_PATH))["methods"].items()
                        if v.get("folds_per_step")})
        except Exception as e:
            print(f"[warn] 读 {FPS_PATH} 失败，用默认系数: {e}", file=sys.stderr)
    return fps


def steps_for(method: str, budget: int, fps: dict) -> int:
    k = fps.get(method)
    if not k:
        return 0
    return max(1, int(round(budget / k)))


# --------------------------------------------------------------------------- #
# 各方法
# --------------------------------------------------------------------------- #
def run_nemo(target, budget, fuse, seed, workdir, steps_override=None):
    """NEMO：C++ 里已有 omp atomic 计数器 + NEMO_FOLD_LIMIT 预算闸，原版就在退出前
    打印 closest_seq，所以它本来就满足 spec §5.1。"""
    nemo_bin = os.path.realpath(os.path.join(ROOT, "build", "nemo_bin"))
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"          # RNG 非线程安全，必须钉死（spec §6）
    env["NEMO_FOLD_LIMIT"] = str(budget)
    env["NEMO_TIME_LIMIT"] = str(int(fuse))
    env.pop("NEMO_COUNT_FILE", None)
    t0 = time.perf_counter()
    censored = False
    try:
        p = subprocess.run([nemo_bin, "-i", "1000000", target], env=env,
                           capture_output=True, text=True, timeout=fuse + 120)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout) or ""
        rc, censored = None, True
    wall = time.perf_counter() - t0
    seq = struct = bpd = folds = evals = stop = None
    for ln in out.splitlines():
        m = NMC_RE.match(ln)
        if m:
            seq = m.group(1)
        m = STR_RE.match(ln)
        if m:
            struct, bpd = m.group(1), int(m.group(3))
        m = CNT_RE.match(ln)
        if m:
            folds, evals, stop = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return {
        "designed_sequence": seq,
        "gen_reported_structure": struct,
        "gen_reported_bpd": bpd,
        "gen_solved": (bpd == 0) if bpd is not None else None,
        "fold_counts": {"mfe": folds, "pf": 0, "subopt": 0, "eval": evals},
        "fold_budget_used": folds,
        "counting": "exact_cpp_counter",
        "steps_requested": None, "steps_done": None,
        "stop_reason": ("fuse_wall" if censored else
                        {0: "solved_or_exhausted", 1: "fold_budget",
                         2: "time_limit"}.get(stop, stop)),
        "censored": censored,
        "wall_sec": round(wall, 2), "rc": rc,
        "seed_note": "NEMO 二进制不接受 seed，内部 int_urn 自取；多 seed = 多次独立运行",
    }


def _counted_cmd(prefix, limit, cwd, tag, script, *script_args, shared_budget=False):
    cmd = [sys.executable, "-u", "-I", os.path.join(ROOT, "harness", "run_counted.py"),
           "--counts", prefix + ".final.json", "--counts-prefix", prefix,
           "--flush-every", "200", "--limit", str(limit)]
    if shared_budget:
        cmd.append("--shared-budget")
    return cmd + ["--cwd", cwd, "--tag", tag, "--", script, *script_args]


def _merge_counts(prefix):
    import foldcount
    m = foldcount.merge_pid_dumps(prefix)
    c = m["counts"]
    return {
        "fold_counts": {k: c.get(k, 0) for k in
                        ("mfe", "pf", "subopt", "eval", "pr", "ned", "sample", "inverse")},
        "fold_budget_used": m["budget_total"],
        "n_counting_processes": m["n_processes"],
    }


def run_samfeo(target, budget, fuse, seed, workdir, steps_override=None):
    steps = steps_override or steps_for("samfeo", budget, FPS)
    prefix = os.path.join(workdir, "cnt_samfeo")
    for f in glob.glob(prefix + "*"):
        os.remove(f)
    # SAMFEO 没有 --seed 开关，它的种子是 `seed_np = 2020 + args.start * 2021`
    # （third_party/samfeo/main.py:703，--online 模式下 args.start **只**用来算这个），
    # 所以 `--start` 就是官方的种子旋钮。
    # ❗不传的后果：8 个 seed 跑出**逐字节相同**的序列（实测 100/100 题相同），
    # 于是 ±std 恒为 0.0 —— 那不是「方差小」，而是同一次运行重复了 8 遍。
    cmd = _counted_cmd(prefix, int(budget * 1.5), workdir, f"samfeo_s{seed}",
                       os.path.join(ROOT, "third_party", "samfeo", "main.py"),
                       "--online", "--step", str(steps), "--start", str(seed))
    t0 = time.perf_counter()
    censored = False
    try:
        p = subprocess.run(cmd, input=target + "\n", capture_output=True, text=True,
                           timeout=fuse)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout) or ""
        err, rc, censored = "", None, True
    wall = time.perf_counter() - t0
    dist = seq = None
    m = SAMFEO_DIST_RE.search(out or "")
    if m:
        dist, seq = int(m.group(1)), m.group(2)
    if seq is None:
        m = SAMFEO_PROB_RE.search(out or "")
        if m:
            seq = m.group(2)
    first_hit = None
    last_iter = None
    for m in SAMFEO_ITER_RE.finditer(out or ""):
        it, nmfe = int(m.group(1)), int(m.group(2))
        last_iter = it
        if first_hit is None and nmfe > 0:
            first_hit = it
    res = {
        "designed_sequence": seq,
        "gen_reported_bpd": dist,
        "gen_solved": (dist == 0) if dist is not None else None,
        "counting": "exact_monkeypatch",
        "steps_requested": steps, "steps_done": last_iter,
        "samfeo_first_hit_iter": first_hit,
        # 原来崩溃也会被标成 steps_exhausted_or_solved —— 那是在给一次崩溃贴「正常跑完」
        # 的标签。实测 SAMFEO 会在 Rfam-Taneda 的 id=16(--start 4) 和 id=23(--start 12)
        # 上稳定崩掉：main.py:298 `np.exp(score_list)/sum(np.exp(score_list))` 里
        # score_list 能到 1e10，np.exp 溢出成 inf，inf/inf = NaN，于是 main.py:315 的
        # np.random.choice 抛 ValueError: probabilities contain NaN（缺 softmax 减最大值）。
        # 它自己 raise 后进程 rc=1 退出，只用掉 20/9806 次折叠。
        # 上游代码一律不改（baseline 必须是官方实现），但必须如实标出来并留下 stderr。
        "stop_reason": ("fuse_wall" if censored else
                        "fold_budget" if rc == 7 else
                        "upstream_crash" if rc not in (0, None) else
                        "steps_exhausted_or_solved"),
        "censored": censored,
        "wall_sec": round(wall, 2), "rc": rc,
        "samfeo_stderr_tail": (err or "")[-600:] if rc not in (0, 7, None) else None,
    }
    res.update(_merge_counts(prefix))
    return res


# DesiRNA 的 `-e/--exchange`（上游默认 100）：内层每跑多少步才回主循环做一次副本交换。
# 0 = 不传，保持原文配置。
#
# 为什么它要紧（baseline_fix_spec §A-2 #10）：默认 100 意味着一轮外层 =
# 10 个 replica × 100 个内层步，预算的分辨率粗到以「千次折叠」为单位，
# 根本没法在 B=10,000 这个尺度上约束它。
# ⚠️ 改这个**会改变搜索动力学**（副本交换频率变了），所以必须同时留一组
# `-e 100` 的原文配置作参考列，并验证解出题数没显著掉落。
DESIRNA_EXCHANGE = 0
# DesiRNA 源码目录。默认用原仓库；#11 的补丁打到 build/desirna_patched（见
# env/patch_desirna.py），两者并排可跑 —— 原配置就是 §A-3 #18 要的参考列。
DESIRNA_DIR = ""


def _desirna_patches(ddir: str) -> list:
    """补丁树自报的补丁清单（env/patch_desirna.py 写的 .rna_patches.json）。

    **为什么不能从「有没有给 --desirna-dir」反推**：先前的标签逻辑是
    `f"..._p11" if DESIRNA_DIR else ""`，于是用 build/desirna_p9out 跑出来的
    463 条 _gate2 记录被标成 `budget_resolved_e100_p11` —— 那棵树里只有 p9out，
    没有 p11（`% 10 == 0` 根本没动）。标签错了比没标签更糟：它会原样进复现附录，
    而读者会以为参考列也改了解出判定频率。所以让补丁树自己带清单。
    """
    f = os.path.join(ddir, ".rna_patches.json")
    if not os.path.isfile(f):
        return []                     # 原仓库，或 2026-11-29 之前打的旧补丁树
    try:
        return list(json.load(open(f)).get("patches") or [])
    except Exception:
        return []


def _desirna_config_label(ddir: str) -> str:
    if DESIRNA_EXCHANGE == 0 and not DESIRNA_DIR:
        return "original_paper"
    ps = _desirna_patches(ddir)
    tail = ("_" + "_".join(ps)) if ps else ("_unknownpatch" if DESIRNA_DIR else "")
    return f"budget_resolved_e{DESIRNA_EXCHANGE or 100}{tail}"


def run_desirna(target, budget, fuse, seed, workdir, steps_override=None):
    """DesiRNA。相对 Phase 0 改了三处（都是 spec §7 指出的）：
         -r 1   解出第一个解就停（Phase 0 用默认 10，要攒 10 个解）
         -s N   步数驱动，不再用 -t 墙钟
         10 核  -R 10 的 10 个 replica 真的各拿一个核（Phase 0 只给了 1 核）

    预算闸从 v2 起改成**跨进程共享**（baseline_fix_spec #9）。原来按
    `budget * 1.5 / 10` 给每个子进程，而子进程的计数器每轮 fork 都归零，
    所以那道闸从来没响过 —— 实测 800 次运行里低于名义预算的有 0 次。
    """
    steps = steps_override or steps_for("desirna", budget, FPS)
    inp = os.path.join(workdir, "in_desirna.txt")
    nl = chr(10)
    with open(inp, "w") as fh:
        fh.write(">name" + nl + "t" + nl + ">seq_restr" + nl
                 + ("N" * len(target)) + nl + ">sec_struct" + nl + target + nl)
    prefix = os.path.join(workdir, "cnt_desirna")
    for f in glob.glob(prefix + "*"):
        os.remove(f)
    # 闸按**全局总量** B 判（--shared-budget）。不再除以 10：那个除法的前提是
    # 「每个子进程各管自己的 1/R」，而子进程的计数每轮归零，前提本来就不成立。
    dargs = ["-f", inp, "-p", "2004", "-sws", "on", "-r", "1",
             "-s", str(steps), "-R", "10", "-seed", str(seed)]
    if DESIRNA_EXCHANGE > 0:
        dargs += ["-e", str(DESIRNA_EXCHANGE)]
    ddir = DESIRNA_DIR or os.path.join(ROOT, "third_party", "desirna")
    cmd = _counted_cmd(prefix, budget, workdir, f"desirna_s{seed}",
                       os.path.join(ddir, "DesiRNA.py"),
                       *dargs, shared_budget=True)
    t0 = time.perf_counter()
    censored = False
    try:
        p = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=fuse)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout) or ""
        err, rc, censored = "", None, True
    wall = time.perf_counter() - t0
    # DesiRNA 把解写到 <outname>_results.csv；同时 stdout 里也有。两边都找。
    seq = None
    for pat in (re.compile(r"(?<![ACGU])([ACGU]{%d})(?![ACGU])" % len(target)),):
        hits = pat.findall(out or "")
        if hits:
            seq = hits[-1]
            break
    if seq is None:
        for csvf in sorted(glob.glob(os.path.join(workdir, "*_results.csv"))):
            try:
                txt = open(csvf).read()
            except Exception:
                continue
            hits = re.findall(r"(?<![ACGU])([ACGU]{%d})(?![ACGU])" % len(target), txt)
            if hits:
                seq = hits[0]
                break
    # 轨迹 -> 首次命中的 RE 步。DesiRNA 的旋钮是 RE 步数而不是折叠数，而「一步折合
    # 几次折叠」测不出来（实测 折叠数 = 进程数 × 132.2，r = +1.000，78% 的运行卡在
    # 同一个值上；早期那个「中位 91.1」是它除以步数的假象，已作废）。所以这里只记录**命中发生在
    # 第几个 RE 步**：它给出的是「命中时用掉了步数预算的百分之几」，是 DesiRNA
    # 唯一自洽的预算陈述；绝对折叠数一律走 mfe_equiv.py 的 CPU 时间轴。
    import desirna_traj
    traj_path = desirna_traj.find_traj(workdir)
    tinfo = desirna_traj.first_hit(traj_path, target) if traj_path else None

    res = {
        "designed_sequence": seq,
        "gen_solved": (tinfo or {}).get("traj_hit"),
        "counting": "exact_monkeypatch_multiproc",
        "steps_requested": steps, "steps_done": None,
        "stop_reason": ("fuse_wall" if censored else
                        "fold_budget" if rc == 7 else "steps_exhausted_or_solved"),
        "censored": censored,
        "wall_sec": round(wall, 2), "rc": rc,
        "desirna_stderr_tail": (err or "")[-300:] if rc not in (0, 7, None) else None,
        "traj_path_found": bool(traj_path),
        "desirna_exchange": DESIRNA_EXCHANGE or "upstream_default_100",
        "desirna_dir": os.path.relpath(ddir, ROOT),
        "desirna_patched": bool(DESIRNA_DIR),
        "desirna_patches": _desirna_patches(ddir),
        "desirna_config": _desirna_config_label(ddir),
    }
    res.update(_merge_counts(prefix))
    # 跨进程共享计数：这是第一个真正能用的 DesiRNA 折叠总量。
    # 和 merge_pid_dumps 的加总并列记下，两者的差就是周期性落盘漏掉的量
    # （fork 子进程走 os._exit，atexit 不执行，最后一段可能丢）。
    try:
        with open(prefix + ".final.json") as _fh:
            _fin = json.load(_fh)
        res["fold_budget_shared"] = _fin.get("shared_budget_total")
        res["shared_gate_enabled"] = _fin.get("shared_budget_enabled")
        # 闸「只响一次」之后，该报的搜索成本是**触发点**而不是最终总量：
        # 触发之后的折叠属于 baseline 的收尾输出，不属于搜索。
        # post_gate 很大 = 有人吞了 FoldBudgetExceeded 还在搜，必须看得见。
        res["budget_fired_at"] = _fin.get("budget_fired_at")
        res["post_gate_folds"] = _fin.get("post_gate_folds")
    except Exception:
        res["fold_budget_shared"] = None
        res["shared_gate_enabled"] = None
        res["budget_fired_at"] = None
        res["post_gate_folds"] = None
    if tinfo:
        res.update({k: v for k, v in tinfo.items() if k != "hit_sequence"})
        res["folds_at_hit"] = desirna_traj.folds_at_hit(
            tinfo, res.get("fold_budget_used") or 0, steps)
        if tinfo.get("traj_hit") and not seq:
            res["designed_sequence"] = tinfo.get("hit_sequence") or seq
    return res


# SamplingDesign 的 `--sample_size`（短名 `-k`，上游默认 2500）。
# 0 = 不传，走上游默认 —— 那是**原文配置**，必须保留为参考列（baseline_fix_spec §A-3 #18）。
#
# 为什么这个旋钮要紧（§D-2 实测）：预算 B=10,000 在 k=2500 下只够 **4 步**，
# 而上游的早停判据是「50 步移动平均无新低」，窗口都填不满；mini 实现实测第 4 步的
# E[p] 与第 1 步相同、配对变量锐度一点没动。也就是说 k=2500 下我们测到的不是
# SamplingDesign 的优化，而是它手写 GC/A 偏置先验的采样。
# 同一个 B 改成 k=50 就有 200 步 —— 折叠预算一分不多，但优化真的发生了。
SD_SAMPLE_SIZE = 0


def run_samplingdesign(target, budget, fuse, seed, workdir, steps_override=None):
    """SamplingDesign。折叠数 = 步数 × sample_size（每步求值 sample_size 个样本），
    这是结构性恒等式，不是墙钟折算 —— 但 C++ 内部没插桩，所以标 structural。
    每步 stdout 里都有 `best samples` 块，所以流式读就能拿到任意时刻的当前最好解。
    """
    sd_dir = os.path.join(ROOT, "third_party", "samplingdesign")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or CPUS["samplingdesign"])
    cmd = [sys.executable, "-u", os.path.join(sd_dir, "main"),
           "--num_threads", str(cpus), "--seed", str(seed)]
    if SD_SAMPLE_SIZE > 0:
        # 预算守恒：步数由 B / k 定出来，所以换 k **不改变**折叠预算，只改变
        # 同一笔预算花在「多少步 × 每步多少样本」上的分配。
        steps = steps_override or max(1, int(round(budget / SD_SAMPLE_SIZE)))
        cmd += ["-k", str(SD_SAMPLE_SIZE)]
    else:
        steps = steps_override or steps_for("samplingdesign", budget, FPS)
    cmd += ["--step", str(steps)]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(cpus)
    t0 = time.perf_counter()
    lines, best_seq, best_val, step_done = [], None, None, None
    sample_size = threads_used = None
    expect_seq = False
    censored = False
    p = subprocess.Popen(cmd, cwd=sd_dir, env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        p.stdin.write(target + "\n")
        p.stdin.flush()
        p.stdin.close()
        while True:
            if time.perf_counter() - t0 > fuse:
                p.kill()
                censored = True
                break
            ln = p.stdout.readline()
            if not ln:
                break
            lines.append(ln)
            if sample_size is None:
                m = SD_HDR_RE.search(ln)
                if m:
                    sample_size = int(m.group(1))
            if threads_used is None:          # 和 sample_size 不在同一行，必须独立判断
                m = SD_THREADS_RE.search(ln)
                if m:
                    threads_used = int(m.group(1))
            m = SD_STEP_RE.match(ln)
            if m:
                step_done = int(m.group(1))
            if SD_STEPBEST_RE.match(ln):
                expect_seq = True
                continue
            if expect_seq:
                m = SD_SEQ_RE.match(ln.strip())
                if m:
                    best_seq, best_val = m.group(1), float(m.group(2))
                    expect_seq = False
                elif ln.strip():
                    expect_seq = False
        p.wait(timeout=30)
    except Exception:
        p.kill()
    wall = time.perf_counter() - t0
    out = "".join(lines)
    m = SD_BEST_RE.search(out)
    if m:                      # 正常跑完的话用它最终那行
        best_seq, best_val = m.group(1), float(m.group(2))
    ss = sample_size or 2500
    nsteps = (step_done + 1) if step_done is not None else 0
    # 每步的折叠数是 sample_size **+ 1**：除了 sample_size 条采样序列，主循环还要
    # 对当前的 argmax 序列 x* 求值一次（src/main.cpp:707 那段，先评估再施加梯度）。
    # 这个 +1 不是推断，是 baseline_fix_spec #6 的插桩实测值：在 LinearPartition.cpp
    # 和 LinearFold.cpp 的 parse() 最内层加 omp atomic 计数器，量到**精确 2,501 次/步**
    # （作业 53307873，两道题、三次重复，Best Design 逐字节一致 → 插桩是纯测量）。
    # 影响：2026-11-28 之前产出的记录按 nsteps*ss 记账，低报 nsteps 次。
    # B=10,000 下 nsteps=4 → 低报 4 次 = 0.04%，不触发重跑；换算系数
    # harness/steps_per_fold.json 里仍是 2500，而 round(10000/2501)=4 与
    # round(10000/2500)=4 相同，所以步数本身不受影响。
    per_step = ss + 1
    return {
        "designed_sequence": best_seq,
        "gen_reported_prob": best_val,
        "gen_solved": None,
        "fold_counts": {"mfe": 0, "pf": nsteps * per_step, "subopt": 0, "eval": 0},
        "fold_budget_used": nsteps * per_step,
        "counting": "instrumented_steps_x_(samplesize+1)",
        "steps_requested": steps, "steps_done": nsteps,
        "sd_sample_size": ss, "sd_threads_reported": threads_used, "sd_cpus_given": cpus,
        # 请求值和实测值分开记：ss 是从 stdout 解析出来的**上游实际用的**样本数，
        # 下面这个是我们要求的。两者不符就说明 `-k` 没被上游接受，必须看得出来。
        "sd_sample_size_requested": SD_SAMPLE_SIZE or None,
        "sd_config": ("original_paper" if SD_SAMPLE_SIZE == 0
                      else f"budget_limited_k{SD_SAMPLE_SIZE}"),
        "stop_reason": "fuse_wall" if censored else "steps_exhausted_or_solved",
        "censored": censored,
        "wall_sec": round(wall, 2), "rc": p.returncode,
    }


def run_rnainverse(target, budget, fuse, seed, workdir, steps_override=None):
    """RNAinverse-pf：进程内调 RNA.inverse_pf_fold。预算本来就是折叠数驱动的，
    而且它按构造随时持有当前最好解，所以不存在截尾问题。

    计数（baseline_fix_spec #13）：C 内部的折叠 Python 层看不见，所以 Python 侧的
    `foldcount` 只能给下界。启用 LD_PRELOAD 垫片（`harness/foldshim.c`）后，
    `fold`/`pf_fold` 在动态链接层被换成计数转发，`inverse_pf_fold` 内部的调用
    就都能数到，而且返回值逐字节不变（作业 53322966 验过）。
    垫片要在 python 启动前由外部设好 LD_PRELOAD/FOLDSHIM_SHM/FOLDSHIM_LIB ——
    见 slurm/88_rnainverse_counted.sbatch。没设时照旧走下界口径，字段自证是哪种。
    """
    import run_rnainverse as rinv
    import rnaenv
    import foldcount
    import foldshim
    rnaenv.pin_env()
    foldcount.install()
    foldcount.reset()
    shim_base = foldshim.read()
    t0 = time.perf_counter()
    res = rinv.solve_one_bounded(target, budget, "pf", seed, "random", fuse)
    wall = time.perf_counter() - t0
    snap = foldcount.snapshot()["counts"]
    shim_d = foldshim.delta(shim_base)
    shim_on = bool(shim_d.get("_active"))
    # C 层真计数 = fold + pf_fold（inverse_* 那两项是入口次数，不是折叠次数，
    # 单独记下来是为了能算「每次 inverse 调用平均折几次」）
    c_folds = shim_d.get("fold", 0) + shim_d.get("pf_fold", 0)
    out = {
        "designed_sequence": res.get("sequence"),
        "gen_reported_bpd": res.get("dist"),
        "gen_solved": bool(res.get("mfe_hit")),
        "fold_counts": {"mfe": snap.get("mfe", 0), "pf": snap.get("pf", 0),
                        "subopt": snap.get("subopt", 0),
                        "inverse": snap.get("inverse", 0)},
        "fold_budget_used": (c_folds if shim_on else res.get("fold_calls_used")),
        "counting": ("ld_preload_c_layer_exact" if shim_on
                     else "lower_bound_c_internal_invisible"),
        "steps_requested": None, "steps_done": res.get("restarts"),
        "stop_reason": "fuse_wall" if res.get("censored") else "solved_or_budget",
        "censored": bool(res.get("censored")),
        "wall_sec": round(wall, 2), "rc": 0,
    }
    # 三个口径一律并排记。**它们不是同一个量的三种精度，是三个不同的量**：
    #   fold_calls_counted    Python 可见的折叠（我们自己发起的）→ 真下界
    #   fold_calls_estimated  墙钟 ÷ 按题长标定的单次成本 → **时间折算的估计**
    #   fold_calls_used       = max(counted, estimated)（run_rnainverse.py:108）
    #                         所以它**不是下界** —— 估计值偏大时它就偏大。
    #                         实测真计数/它 = 0.95–1.98×，0.95 那个就是估计偏大。
    # 旧表那一列用的是 used，所以必须原样留着才能对账。
    out["fold_calls_counted"] = res.get("fold_calls_counted")
    out["fold_calls_estimated"] = res.get("fold_calls_estimated")
    out["fold_calls_used_maxrule"] = res.get("fold_calls_used")
    if shim_on:
        out["fold_counts_c_layer"] = {k: shim_d.get(k, 0) for k in
                                      ("fold", "pf_fold", "inverse_fold",
                                       "inverse_pf_fold")}
    return out


RUNNERS = {"nemo": run_nemo, "samfeo": run_samfeo, "desirna": run_desirna,
           "samplingdesign": run_samplingdesign, "rnainverse": run_rnainverse}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(RUNNERS))
    ap.add_argument("--bench", required=True, choices=sorted(BENCHES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold-budget", type=int, default=100_000)
    ap.add_argument("--fuse-sec", type=float, default=7200.0,
                    help="墙钟保险丝。spec §4：设到正常情况下不该响")
    ap.add_argument("--steps-override", type=int, default=0, help="标定用：固定步数")
    ap.add_argument("--desirna-dir", default="",
                    help="仅 desirna：源码目录。给 build/desirna_patched 则用 #11 的补丁版"
                         "（env/patch_desirna.py 生成）。空 = 原仓库（参考列）")
    ap.add_argument("--desirna-exchange", type=int, default=0,
                    help="仅 desirna：上游的 -e/--exchange（默认 100）。给 1 则内层每步"
                         "就回主循环，预算分辨率变细。0 = 不传，保持原文配置（参考列）")
    ap.add_argument("--sd-sample-size", type=int, default=0,
                    help="仅 samplingdesign：上游的 --sample_size / -k（默认 2500）。"
                         "给 50 则同一预算跑 200 步而不是 4 步。"
                         "0 = 不传，保持原文配置（参考列）")
    ap.add_argument("--ids", default="")
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    global FPS, SD_SAMPLE_SIZE, DESIRNA_EXCHANGE, DESIRNA_DIR
    FPS = load_fps()
    SD_SAMPLE_SIZE = args.sd_sample_size
    DESIRNA_EXCHANGE = args.desirna_exchange
    DESIRNA_DIR = os.path.abspath(args.desirna_dir) if args.desirna_dir else ""
    if DESIRNA_DIR and not os.path.isfile(os.path.join(DESIRNA_DIR, "DesiRNA.py")):
        return print(f"--desirna-dir 里没有 DesiRNA.py: {DESIRNA_DIR}") or 2
    if SD_SAMPLE_SIZE and args.method != "samplingdesign":
        return print(f"--sd-sample-size 只对 samplingdesign 有意义，当前 --method={args.method}") or 2
    if DESIRNA_EXCHANGE and args.method != "desirna":
        return print(f"--desirna-exchange 只对 desirna 有意义，当前 --method={args.method}") or 2

    import rnaenv
    rnaenv.pin_env()

    bench_path = os.path.join(ROOT, BENCHES[args.bench])
    puzzles = [json.loads(l) for l in open(bench_path) if l.strip()]
    only = {int(x) for x in args.ids.split(",") if x.strip()} if args.ids else None
    if only:
        puzzles = [p for p in puzzles if p["id"] in only]
    if args.max_length:
        puzzles = [p for p in puzzles if p["length"] <= args.max_length]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    # 工作目录必须按**输出文件**命名，不能只按 (method, bench, seed)：
    # 同一个 seed 的不同 chunk 是并发跑的，共用一个 work_root 的话，先跑完的那个
    # 在收尾时 `rmtree(work_root)` 会把还在跑的那个的工作目录整个删掉 ——
    # 表现为对方的 designed_sequence 变 None、折叠计数丢失、甚至读到对方的中间文件
    # （DesiRNA 的轨迹和按 pid 落盘的计数都在这里面）。out 的 stem 在 full 模式下
    # 是 seed{S}_chunk{C}，天然唯一。
    _stem = os.path.splitext(os.path.basename(os.path.abspath(args.out)))[0]
    work_root = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                             f"_work_{args.method}_{args.bench}_{_stem}")
    runner = RUNNERS[args.method]
    n_done = n_cens = 0
    t_start = time.time()
    # 排他锁：两个进程同时写同一个 --out 会产生**撕裂行**（两条记录交织在一行）。
    # 实测受害者 results/campaignV2/desirna_v2_B10000/seed0_chunk0.jsonl —— 该文件
    # 本该是 ids 1–20，第 8 行却是 `{"id": 8, "puzzle_nam{"id": 97, ...`，
    # id 97 属于 chunk4（ids 81–100）。坏行吃掉了 ids 8–11，那个 seed 只剩 87/100 题。
    #
    # 怎么发生的：slurm/51_campaign_v3.sbatch 的输出名由 **array 下标**算出
    #   SEED=$((TASK/N_CHUNKS))  CI=$((TASK%N_CHUNKS))  STEM=.../seed${SEED}_chunk${CI}
    # 而题号 IDS 可以从外部单独给（补跑超时 chunk 用）。两者不联动，所以
    # 「给了 IDS 但没给 STEM_SUFFIX」就会让补跑的任务写进原 chunk 的文件。
    # 脚本注释里要求手动把原产物挪走 —— 手动防线挡不住，所以这里加机械的一道。
    #
    # 非阻塞锁 + 立即报错，而不是等待：两个写同一文件的任务本身就是配置错误，
    # 排队等它只会把错误变成「跑完了但数据是混的」。
    _lockfd = os.open(args.out + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        import fcntl
        fcntl.flock(_lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"❌ 另一个进程正在写 {args.out}\n"
              f"   两个任务写同一个输出会产生撕裂行（见本函数注释）。\n"
              f"   如果这是补跑，给 51_campaign_v3.sbatch 设 STEM_SUFFIX 换个文件名。",
              file=sys.stderr)
        return 9
    with open(args.out, "w") as out:
        for p in puzzles:
            wd = os.path.join(work_root, f"p{p['id']}")
            shutil.rmtree(wd, ignore_errors=True)
            os.makedirs(wd, exist_ok=True)
            try:
                res = runner(p["target_structure"], args.fold_budget, args.fuse_sec,
                             args.seed, wd, args.steps_override or None)
            except Exception as e:
                import traceback
                traceback.print_exc()
                res = {"designed_sequence": None, "stop_reason": f"harness_error:{e}",
                       "censored": False, "fold_counts": {}, "fold_budget_used": None,
                       "counting": "n/a", "wall_sec": None, "rc": -1}
            row = {
                "id": p["id"], "puzzle_name": p.get("name"), "benchmark": args.bench,
                "target_structure": p["target_structure"], "length": p["length"],
                "method": args.method, "variant": f"B={args.fold_budget}",
                "gen_engine": "turner2004", "seed": args.seed,
                "budget": args.fold_budget, "fuse_sec": args.fuse_sec,
                "cpus": int(os.environ.get("SLURM_CPUS_PER_TASK") or CPUS[args.method]),
                "protocol": "campaign_spec_v2",
                **res,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_done += 1
            n_cens += bool(res.get("censored"))
            # 打印优先用可信字段：budget_fired_at（闸触发点）> fold_budget_shared
            # （跨进程共享计数）> fold_budget_used（各 pid 周期落盘加总，多进程方法
            # 下实测低报 30%，DesiRNA 上甚至退化成「进程数 × 常数」）。
            # 监控时看到的那个数必须是真的，否则人会按假数判断要不要掐掉作业。
            _f = next((res[k] for k in ("budget_fired_at", "fold_budget_shared",
                                        "fold_budget_used") if res.get(k)), None)
            _src = next((s for k, s in (("budget_fired_at", "fired"),
                                        ("fold_budget_shared", "shared"),
                                        ("fold_budget_used", "dumps"))
                         if res.get(k)), "-")
            print(f"[{args.method}/{args.bench}/s{args.seed}] id={p['id']} "
                  f"L={p['length']} folds={_f}({_src}) "
                  f"wall={res.get('wall_sec')}s stop={res.get('stop_reason')}", flush=True)
            # 工作目录很占地方（SAMFEO 单题能写出 9 MB），跑完就清
            shutil.rmtree(wd, ignore_errors=True)
    shutil.rmtree(work_root, ignore_errors=True)
    print(f"\n[done] {n_done} 题，保险丝响了 {n_cens} 次（spec §4 要求这个数是 0），"
          f"总墙钟 {time.time() - t_start:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
