"""统一 Top-K 评价协议（Unified Evaluation Protocol, UEP，2026-12-03 版）。

实现的是协议原文，**不改 Top-K 的定义，也不改 0.5 / 0.3 / 0.2 的权重**：

    q_i   = p(y* | x_i)                          # 单条候选折回靶标的概率
    Top-1 = q_1
    Top-5 = mean(q_1..q_5)
    Top-10= mean(q_1..q_10)
    Score = 0.5*Top-1 + 0.3*Top-5 + 0.2*Top-10
          = 0.58*q_1 + 0.08*(q_2..q_5) + 0.02*(q_6..q_10)
    FinalScore(M) = mean_j Score(M, y*_j)

q_i 的来源（协议 §9.2 / §9.9）：**ViennaRNA 配分函数的精确玻尔兹曼概率**

    p(y*|x) = exp(-E(y*,x)/RT) / Z(x)

由 `RNA.fold_compound(x).pr_structure(y*)` 给出，环境由 `rnaenv.pin_env()` 钉死
（ViennaRNA 2.8.0 / Turner 2004 / 37 °C / dangles=2 / noLP=0）。
这是真正意义上的概率，不是结构相似度、也不是模型置信度 —— 协议 §9.9 要求确认这一点。
它已由 `verify.py` 逐条算好写进 `*.verified.jsonl` 的 `p_target` 字段，本脚本不重算。

候选顺序（协议 §3 Case B / §9.5）：
  这 5 个 baseline 都没有自身的 ranking 机制，所以用**预先规定的采样顺序 = seed 序号**。
  seed 0..9 的运行全部在协议出现之前就跑完（campaign v2，2026-11-25~27），
  **不存在看到最终测试结果后再排序的可能**。
  空位（该 seed 没吐出序列）按 q=0 计入，并单独报空位数 —— 见 `empty_slots`。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

# q 的容许上界。p > 1 不是浮点误差：Rfam-Taneda id 16 / 23 的内环分别有 83 / 67 个
# 未配对碱基，超过 ViennaRNA 的 MAXLOOP = 30 —— 配分函数的 Zuker DP **根本不枚举**
# 这类环，而 eval_structure / pr_structure 照算分子，于是分子不在分母里，比值可以
# 任意大（实测到 1.9e4）。也就是说在这两道题上 `p(y*|x)` 在 ViennaRNA 的模型下
# **没有定义**，协议 §4 的 q_i 在那里不存在。
# 项目早先就定了排除这两题（baseline_fix_spec §C-3 / campaign_spec v2 §C-4：
# Rfam-Taneda 29 → 27）。这里再加一道硬闸：遇到 q > 1 直接报错，不静默计分。
# 另有一类良性 p == 1（Eterna 第 22 题全点靶标 + 全 A 序列），所以留 1e-6 容差。
Q_TOL = 1e-6


class QGreaterThanOne(Exception):
    pass


K_TOP = (1, 5, 10)
WEIGHTS = {1: 0.5, 5: 0.3, 10: 0.2}      # 协议 §5，固定，不得改
N_SLOTS = 10

BENCH_FILES = {
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "v1": "data/eterna100/eterna100_v1.jsonl",
    # ⚠️ taneda29 含 id 16 / 23 两道 q_i 无定义的题（见 Q_TOL 注释），
    #    本协议只能用 taneda27。留着 29 是为了能复现那两题的报错。
    "taneda29": "data/taneda/taneda29.jsonl",
    "taneda27": "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}

BENCH_DIRS = ("v2", "v1", "taneda29", "taneda27", "archiveii")

# 每个 (method, bench) 的 run 目录**列表**：
#   [0] campaign v2 的权威目录（seed 0..7 / 0..15 / 0）
#   [1] 本次为协议补齐 seed 的新目录（`_s89` 等）
# 为什么不往权威目录里添文件：51_campaign_v3.sbatch 的注释写明旧结果是证据，重跑换目录。
# 两个目录的配置逐项一致（见 slurm/launch_topk_seeds.sh 的表），差异只在代码版本，
# 由 `wave_consistency` 实测核对。
CANON_BASE = {
    "nemo":           {b: f"nemo_{b}_B10000" for b in BENCH_DIRS},
    "rnainverse":     {b: f"rnainverse_{b}_B10000" for b in BENCH_DIRS},
    "samfeo":         {b: f"samfeo_{b}_B10000_fix" for b in BENCH_DIRS},
    "desirna":        {b: f"desirna_{b}_B10000_fix12" for b in BENCH_DIRS},
    "samplingdesign": {b: f"samplingdesign_{b}_B10000_k50" for b in BENCH_DIRS},
}

# 补批目录由 launch_topk_seeds.sh 命名成 `<权威目录>_s<起><止>`（如 `_s89`、`_s19`）。
# 这里按模式找，而不是写死 —— 写死 `_s89` 时 ArchiveII 的 `_s19` 会被整批漏读，
# 症状是「每题 9 个空位」而不是报错，分数静默变低。
NEW_WAVE_RE = re.compile(r"_s\d+$")

CV = os.path.join(ROOT, "results", "campaignV2")

# RNA-Design-LM：产物不是 seed*_chunk* 布局，而是 lm_select 的一个 jsonl + 配套 verified。
# 协议 Case B：方法本身每次运行只交 1 条（内部 best-of-N 已经是它自己的选法），
# 所以 10 个位置 = 10 个 block。v2/v1/archiveii 的 block 数原本是 8/8/1，
# 这里把**同一批候选**重切成 10 份（总候选数不变，单次运行的 N 相应变小），
# taneda29 原本就有 16 份，直接取前 10 份。
LM_FILES = {
    # Case B 读法（每次运行交 1 条；把同一批候选重切成 10 份）。
    # ⚠️ 它改了方法的单次预算 N，ArchiveII 那档会变成基线的 1/100 —— 见 lm_topk_rank.py
    "v2":        [os.path.join(CV, "lm", "topk10_slrl_v2.jsonl")],
    "v1":        [os.path.join(CV, "lm", "topk10_slrl_v1.jsonl")],
    "taneda29":  [os.path.join(CV, "lm", "full_slrl_taneda29.jsonl")],
    "archiveii": [os.path.join(CV, "lm", "topk10_slrl_archiveii.jsonl")],
}

# Case C 读法（协议 §3C：按方法自身 ranking 取前 10），N 不变。这是更贴原文的那个。
LM_RANK_FILES = {b: [os.path.join(CV, "lm", f"caseC_slrl_{b}.jsonl")]
                 for b in ("v2", "v1", "taneda29", "archiveii")}


# --------------------------------------------------------------------------- #
def load_bench(bench: str) -> dict:
    path = os.path.join(ROOT, BENCH_FILES[bench])
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        st_ = r.get("target_structure") or r.get("structure")
        out[r["id"]] = {"id": r["id"], "target": st_, "length": len(st_),
                        "name": r.get("puzzle_name") or r.get("name") or str(r["id"])}
    return out


# 产物文件名的三种**变体后缀**，以及它们各自是什么：
#   （无）      一次单进程整块运行 —— 正常形态
#   _rerun     原块撞了时限、没留下 verified，后来重开一个 12 h 作业**整块**重跑的
#   _uniform   原块当初是**拆进程**跑的，后来补的单进程整块版（口径对齐用）
#   _pN        拆进程跑的那几段（7+3+7+3=20），**合起来**才是一个完整块
#
# 🚨 为什么必须显式选、不能靠 glob：旧实现用 glob 'seed*_chunk*.jsonl' 把这些
#    后缀文件一并读进来，而 read_runs 是「后读覆盖先读」+ 文件名排序 →
#    `seed8_chunk4.jsonl` 之后读到 `seed8_chunk4_rerun.jsonl` 就被 rerun 顶掉，
#    `_p0.._p3` 之后读到 `_uniform` 就被 uniform 顶掉。**结果碰巧是对的，
#    但那是排序的巧合，不是声明的策略** —— 换个后缀名（比如 _alt）就会反过来。
#    而我 2026-12-04 把 glob 收紧成严格正则之后，这些文件**全部被漏掉**，
#    那些格子会变成「没交答案」记 q=0，20 题 × 若干 seed 静默归零。
#    所以这里改成：按**声明的优先级**选一个变体，并把每个有多份的格子报出来。
VARIANT_RE = re.compile(
    r"^seed(\d+)_chunk(\d+)(?:_(p\d+|uniform|rerun))?(\.verified)?\.jsonl$")
# 默认优先级：用**该批实际产出的那一份**。拆进程的格子就用它的 _pN（那才是
# 权威批当时真正跑的东西）；原块撞时限没产物的，只能用 _rerun。
# 另一套口径（把 3 个拆进程格子换成单进程的 _uniform，使全库配方一致）用
# --variant-priority plain,rerun,uniform,parts 跑，作为敏感性分析，两份都报。
VARIANT_PRIORITY_DEFAULT = ("plain", "rerun", "parts", "uniform")


def _variant_key(suffix: str) -> str:
    if suffix is None:
        return "plain"
    if suffix.startswith("p"):
        return "parts"
    return suffix


def _expand(paths: list, priority=VARIANT_PRIORITY_DEFAULT, log=None) -> list:
    """把目录展开成要读的文件列表；文件原样返回（LM 的布局）。

    对每个 (seed, chunk)，在现存的变体里按 `priority` 选**一个**；
    parts 是复合变体（若干 _pN 一起算一份）。有多份的格子记进 `log`。
    """
    out = []
    for p in paths:
        if os.path.isfile(p):
            out.append(p)
            v = p[:-6] + ".verified.jsonl" if p.endswith(".jsonl") else ""
            if v and os.path.isfile(v):
                out.append(v)
            continue
        if not os.path.isdir(p):
            continue
        # cell -> variant -> [文件]
        cells: dict = {}
        for fn in sorted(os.listdir(p)):
            m = VARIANT_RE.match(fn)
            if not m:
                continue
            cell = (int(m.group(1)), int(m.group(2)))
            cells.setdefault(cell, {}).setdefault(
                _variant_key(m.group(3)), []).append(os.path.join(p, fn))
        for cell in sorted(cells):
            avail = cells[cell]
            # 🚨 只看「文件在不在」是不够的：撞了时限的原块只留下半截 .jsonl、
            #    **没有 .verified.jsonl**，而 _rerun 恰恰是为它准备的跑完版。
            #    2026-12-04 实测后果：v2 的 rnainverse s8/s9 chunk4 选了那个原块 →
            #    未验证 33 条、空位 7 个，Score 0.5298 是错的（好在新加的
            #    「未验证/仅raw」计数把它暴露了，没有静默通过）。
            #    所以「可用」的定义是：该变体至少有一个 .verified.jsonl。
            usable = {v: any(f.endswith(".verified.jsonl") for f in fs)
                      for v, fs in avail.items()}
            pick = next((v for v in priority if avail.get(v) and usable[v]), None)
            if pick is None:                      # 没有任何变体是可用的
                pick = next((v for v in priority if v in avail), None)
            if pick is None:                      # 只有没列进优先级的变体
                pick = sorted(avail)[0]
            out += sorted(avail[pick])
            if len(avail) > 1 and log is not None:
                log.append({
                    "run_dir": os.path.basename(p),
                    "seed": cell[0], "chunk": cell[1],
                    "available": sorted(avail), "used": pick,
                    "usable": {v: usable[v] for v in sorted(avail)},
                    "n_files_used": len(avail[pick]),
                })
    return out


def read_runs(run_dirs: list, priority=VARIANT_PRIORITY_DEFAULT):
    """读若干 run 目录。返回 ({(seed,id): rec}, dups, anomalies)。

    rec 合并 raw 与 verified 的字段：raw 里有 wall_sec / fold_counts / stop_reason /
    censored（verify.py 的白名单不带），verified 里有 p_target —— 两边都要。
    同一个 (seed,id) 在**不同**目录里出现也算重复：必须显式报，不能静默取一条。

    🚨 2026-12-04 踩的坑：原来 merged 只遍历 raw，于是「raw 没了但 verified 还在」
       的 (seed,id) 直接从 merged 里消失 → 上层按「该位没有序列」记 q=0。
       实测 desirna seed1/chunk22 的 44 条就是这样被记成 0 分的：修 bug 前的
       topk_lock_purge.sh 用标称块大小 50 去判末块（ArchiveII c22 实际只有 44 题）
       为半成品，删掉了 jsonl / genlog / provenance.json，只留下 verified
       （该脚本从不删 verified，所以序列和 p_target 都还在）。
       结果是「方法交了答案、答案也验过」却被算成 0 分，直接压低 DesiRNA 的分。
       现在改成遍历 raw ∪ verified，并把只有一边的情况计数上报，绝不静默。
    """
    raw, ver = {}, {}
    dups = []
    vlog: list = []
    files = _expand(run_dirs, priority, vlog)
    for f in files:
        is_ver = f.endswith(".verified.jsonl")
        tgt = ver if is_ver else raw
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            k = (int(r["seed"]), int(r["id"]))
            if k in tgt:
                dups.append((os.path.relpath(f, CV), list(k),
                             "verified" if is_ver else "raw"))
            r["_src_dir"] = (os.path.basename(os.path.dirname(f))
                             if os.path.basename(os.path.dirname(f)) != "lm"
                             else os.path.basename(f).replace(".verified", ""))
            tgt[k] = r
    raw_only = sorted(set(raw) - set(ver))
    ver_only = sorted(set(ver) - set(raw))
    merged = {}
    for k in sorted(set(raw) | set(ver)):
        r, v = raw.get(k), ver.get(k)
        if r:
            m = dict(r)
        else:
            # raw 丢了 → 用 verified 重建最小记录。两种产物的序列字段名**不一样**：
            #   *.jsonl（生成）  → designed_sequence
            #   *.verified.jsonl → sequence
            # 不显式搬过去的话，上层读 designed_sequence 会读到 None，又变成空位。
            m = {kk: vv for kk, vv in v.items() if kk != "sequence"}
            m["designed_sequence"] = v.get("sequence")
            m["_raw_missing"] = True
        if v:
            for fld in ("p_target", "log10_p_target", "mfe_hit", "umfe_hit", "ned",
                        "bp_distance", "valid_seq", "gc_content", "e_mfe", "e_ens"):
                if fld in v:
                    m[fld] = v[fld]
            m["_verified"] = True
            # 「字段缺失」与「概率真的是 0」必须分开：前者是我们的流水线漏算，
            # 后者是合法结果（长结构下 p 可以下溢到 0）。混在一起会把 bug 当成分数。
            m["_has_p"] = ("p_target" in v)
        else:
            m["_verified"] = False
            m["_has_p"] = False
        merged[k] = m
    anomalies = {
        "n_raw_only": len(raw_only),
        "raw_only": [list(k) for k in raw_only[:20]],
        "n_verified_only": len(ver_only),
        "verified_only": [list(k) for k in ver_only[:20]],
        "variant_priority": list(priority),
        "variant_choices": vlog,
    }
    return merged, dups, anomalies


def hamming_frac(a: str, b: str) -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    return sum(1 for x, y in zip(a, b) if x != y) / len(a)


def permutation_moments(q: list) -> dict:
    """候选顺序随机时 Score 的精确均值与标准差。

    Case B 的方法没有自身 ranking，第 1 位放哪一次运行是**任意**的。
    把顺序当作均匀随机置换 π，Score = Σ w_i q_{π(i)}，于是（标准结果）：

        E[Score]   = (Σw)(Σq)/n = mean(q) = Top-10      （因为 Σw = 1）
        Var[Score] = S_w · S_q / (n-1),  S_x = Σ(x_i - x̄)²

    第一条有个直接后果：**对任何没有 ranking 的方法，Score 的期望就等于 Top-10**，
    协议 §5 的三项加权在期望意义上不提供 Top-10 之外的信息；它多出来的那部分
    信息全部是"会不会把好的排前面"。第二条给出这个协议在 Case B 下的噪声底：
    w = (0.58, 0.08×4, 0.02×5) → S_w = 0.264，SD = 0.1713·sqrt(S_q)。
    """
    n = len(q)
    qb = sum(q) / n
    s_q = sum((x - qb) ** 2 for x in q)
    w = [0.58] + [0.08] * 4 + [0.02] * 5
    wb = sum(w) / n
    s_w = sum((x - wb) ** 2 for x in w)
    var = s_w * s_q / (n - 1) if n > 1 else 0.0
    return {"mean": qb, "sd": math.sqrt(max(0.0, var))}


def score_from_q(q: list) -> dict:
    """协议 §4 / §5。q 必须正好 N_SLOTS 个。"""
    assert len(q) == N_SLOTS, len(q)
    tops = {k: sum(q[:k]) / k for k in K_TOP}
    score = sum(WEIGHTS[k] * tops[k] for k in K_TOP)
    return {"top1": tops[1], "top5": tops[5], "top10": tops[10], "score": score}


# --------------------------------------------------------------------------- #
def eval_method(method: str, bench: str, bench_rows: dict, seed_order: list,
                variant_priority=VARIANT_PRIORITY_DEFAULT,
                run_dir_override: str = "") -> dict:
    if run_dir_override:
        rds = [run_dir_override]
    elif method == "lm":
        rds = LM_FILES[bench]
    elif method == "lm_rank":
        rds = LM_RANK_FILES[bench]
    else:
        base = os.path.join(CV, CANON_BASE[method][bench])
        rds = [base] + sorted(d for d in glob.glob(base + "_s*")
                              if os.path.isdir(d) and NEW_WAVE_RE.search(os.path.basename(d)))
    present = [d for d in rds if os.path.isdir(d) or os.path.isfile(d)]
    if not present:
        return {"method": method, "bench": bench, "status": "missing_run_dir",
                "run_dir": [os.path.basename(d) for d in rds]}
    runs, dups, anom = read_runs(present, variant_priority)

    per_target = []
    n_unverified = 0
    n_missing_p = 0
    n_wall_known = 0
    cnt_labels = set()
    budget_field = set()      # 这一批实际读的是哪个预算字段
    for tid, meta in sorted(bench_rows.items()):
        q, seqs, slots = [], [], []
        wall = 0.0
        folds = {"mfe": 0, "pf": 0, "subopt": 0, "eval": 0}
        budget_used = 0          # 权威口径：各方法自报的决策折叠数
        empty = 0
        for s in seed_order:
            r = runs.get((s, tid))
            if r is None:
                q.append(0.0); seqs.append(None)
                slots.append({"seed": s, "state": "no_run"}); empty += 1
                continue
            if r.get("wall_sec") is not None:
                wall += float(r["wall_sec"]); n_wall_known += 1
            for k in folds:
                folds[k] += (r.get("fold_counts") or {}).get(k, 0) or 0
            # 🚨 多进程方法必须优先读共享计数器。
            #    `fold_budget_used` 来自每进程 dump 的合并（merge_pid_dumps），
            #    而 DesiRNA 用 `-R 10` 开 10 个 replica worker，每个 worker 每轮
            #    只折 ~1.35 次、达不到 --flush-every 200 的落盘阈值 → **dump 文件
            #    根本没产生**，于是合并结果恒等于 80。
            #    实测（作业 54246221，3,208 条记录）：
            #        fold_budget_used  : 全部 **1 个取值**（80），r(长度)=0.000，
            #                            连「跑满步数没解出」的那些也还是 80；
            #        fold_budget_shared: 60–9,580，11–15 个取值；
            #                            未解出的**全部恰好 9,580**（撞预算闸），
            #                            解出的中位 60。
            #    reports/desirna_gate.md 早已写明「DesiRNA 的任何折叠成本数字必须读
            #    fold_budget_shared」，但这一行一直在读 used —— 于是交付出去的
            #    table_s7 把 DesiRNA 的预算低报了约 71 倍（V1：800 vs 真实 ~57,000）。
            #    方向上这个错误是**美化**了它的效率：它其实花了和 RNAinverse／SAMFEO
            #    同量级的折叠却只拿到 0.27。
            #    只有 DesiRNA 带这个字段（抽样核对：另外四个方法 0 条），
            #    所以这一改**只影响 DesiRNA**。
            _sh = r.get("fold_budget_shared")
            if _sh is not None:
                budget_used += _sh
                budget_field.add("fold_budget_shared")
            else:
                budget_used += r.get("fold_budget_used") or 0
                budget_field.add("fold_budget_used")
            cnt_labels.add(r.get("counting") or "unknown")
            seq = r.get("designed_sequence") or ""
            if not seq:
                q.append(0.0); seqs.append(None)
                slots.append({"seed": s, "state": "no_sequence",
                              "stop_reason": r.get("stop_reason")}); empty += 1
                continue
            if not r.get("_verified"):
                n_unverified += 1
                q.append(0.0); seqs.append(seq)
                slots.append({"seed": s, "state": "unverified",
                              "src": r.get("_src_dir")}); continue
            if not r.get("_has_p"):
                n_missing_p += 1
                q.append(0.0); seqs.append(seq)
                slots.append({"seed": s, "state": "p_target_missing",
                              "src": r.get("_src_dir")}); continue
            if len(seq) != meta["length"]:
                q.append(0.0); seqs.append(seq)
                slots.append({"seed": s, "state": "length_mismatch",
                              "len": len(seq), "want": meta["length"],
                              "src": r.get("_src_dir")}); continue
            p = r.get("p_target")
            p = 0.0 if p is None else float(p)
            if p > 1.0 + Q_TOL:
                raise QGreaterThanOne(
                    f"{method}/{bench} id={tid} seed={s}: p_target={p!r} > 1。"
                    f"靶标在 ViennaRNA 的配分函数模型里不可枚举（MAXLOOP=30），"
                    f"q_i 无定义 —— 这一题必须排除，不能计分。"
                    f"（Rfam-Taneda 请改用 taneda27）")
            q.append(p); seqs.append(seq)
            slots.append({"seed": s, "state": "ok", "q": p,
                          "mfe_hit": bool(r.get("mfe_hit")),
                          "src": r.get("_src_dir")})
        m = score_from_q(q)
        uniq = sorted({s for s in seqs if s})
        div = 0.0
        if len(uniq) > 1:
            ds = [hamming_frac(uniq[i], uniq[j])
                  for i in range(len(uniq)) for j in range(i + 1, len(uniq))]
            div = sum(ds) / len(ds)
        # 全 10 个位置的两两平均：重复的位置贡献 0，空位按"完全不同"算 1.0
        # （它确实没提交任何东西，不该被算成和别人一样）。
        d10 = [hamming_frac(seqs[i] or "", seqs[j] or "")
               for i in range(N_SLOTS) for j in range(i + 1, N_SLOTS)]
        div10 = sum(d10) / len(d10) if d10 else 0.0
        # 协议 §7 的 Number of Generated Candidates：只有 LM 把块内候选数写进了记录，
        # 5 个 CLI baseline 不对外报内部候选数（它们报的是折叠调用数）。
        n_cand = sum((runs.get((sd, tid)) or {}).get("n_candidates_in_block") or 0
                     for sd in seed_order)
        # 诊断（非协议分）：按 q 降序重排后的 Score 上界 —— 衡量"有 ranking 能多拿多少"
        m_oracle = score_from_q(sorted(q, reverse=True))
        m_worst = score_from_q(sorted(q))
        pm = permutation_moments(q)
        per_target.append({
            "id": tid, "name": meta["name"], "length": meta["length"],
            **m, "score_oracle_order": m_oracle["score"],
            "score_worst_order": m_worst["score"],
            "score_perm_mean": pm["mean"], "score_perm_sd": pm["sd"],
            "q": q, "n_unique": len(uniq), "diversity": div,
            "diversity_all10": div10, "n_candidates_generated": n_cand,
            "empty_slots": empty, "wall_sec": wall, "fold_counts": folds,
            "fold_budget_used": budget_used,
            "n_mfe_hit": sum(1 for s in slots if s.get("mfe_hit")),
            "slots": slots,
        })

    def agg(key):
        v = [t[key] for t in per_target]
        return {"mean": sum(v) / len(v) if v else 0.0,
                "sd": st.stdev(v) if len(v) > 1 else 0.0,
                "sem": (st.stdev(v) / math.sqrt(len(v))) if len(v) > 1 else 0.0}

    tot_folds = {k: sum(t["fold_counts"][k] for t in per_target) for k in ("mfe", "pf", "subopt", "eval")}
    out = {
        "method": method, "bench": bench,
        "run_dirs": [os.path.basename(d) for d in present],
        "status": "ok", "n_targets": len(per_target),
        "seed_order": seed_order, "n_slots": N_SLOTS,
        "case": ({"lm": "B (每次运行内部 best-of-N 自选 1 条 → 10 个位置 = 10 个候选块；"
                        "⚠️ 单次预算 N 被重切改小)",
                  "lm_rank": "C (大量候选 + 自身 ranking → 按方法原本的排序取前 10；N 不变)",
                  }.get(method,
                        "B (随机生成，无自身 ranking → 用预先规定的 seed 顺序)")),
        "top1": agg("top1"), "top5": agg("top5"), "top10": agg("top10"),
        "final_score": agg("score"),
        "score_oracle_order": agg("score_oracle_order"),
        "score_worst_order": agg("score_worst_order"),
        "score_perm_mean": agg("score_perm_mean"),
        "score_perm_sd_mean": (sum(t["score_perm_sd"] for t in per_target) / len(per_target)
                               if per_target else 0.0),
        "n_unique": agg("n_unique"), "diversity": agg("diversity"),
        "diversity_all10": agg("diversity_all10"),
        "n_candidates_generated_total": sum(t["n_candidates_generated"]
                                            for t in per_target),
        "n_candidates_note": ("只有 RNA-Design-LM 在记录里写了块内候选数；"
                              "5 个 CLI baseline 不对外报内部候选数，"
                              "它们的计算预算以折叠调用数为准（协议 §9.7）"),
        "empty_slots_total": sum(t["empty_slots"] for t in per_target),
        "runtime_core_sec_total": (sum(t["wall_sec"] for t in per_target)
                                   if n_wall_known else None),
        "runtime_slots_with_wall": n_wall_known,
        "runtime_note": (None if n_wall_known else
                         "该方法的记录不带 wall_sec（RNA-Design-LM 的 lm_select 不写）"
                         "—— 计算预算以折叠调用数为准；另有 GPU 解码时间不在这里"),
        "fold_calls_total": tot_folds,
        "fold_calls_median_per_target": {
            k: st.median([t["fold_counts"][k] for t in per_target]) for k in tot_folds},
        "fold_budget_used_median_per_target": st.median(
            [t["fold_budget_used"] for t in per_target]) if per_target else 0,
        "fold_budget_used_total": sum(t["fold_budget_used"] for t in per_target),
        # 这一列到底读的是哪个字段 —— 必须随数一起报，否则下一个人无法判断可信度
        "fold_budget_field": sorted(budget_field),
        "counting": sorted(cnt_labels),
        "fold_counts_note": ("fold_counts 只在 counting=exact_* 时可信；"
                             "rnainverse 是 lower_bound_c_internal_invisible"
                             "（折叠发生在 C 内部，Python 计数器看不到，fold_counts 会是 0），"
                             "desirna 的每进程计数器（fold_budget_used）只看到一小部分 ——"
                             "实测 3,208 条全是同一个值 80，连跑满步数没解出的也是，"
                             "所以**对多进程方法必须读 fold_budget_shared**"
                             "（本文件已改成优先读它，见 fold_budget_field 字段）。"
                             "其余方法没有 shared 字段，仍读 fold_budget_used。"),
        "n_unverified_rows": n_unverified,
        "n_missing_p_target": n_missing_p,
        "run_dirs_used": sorted({sl.get("src") for t in per_target
                                 for sl in t["slots"] if sl.get("src")}),
        "duplicate_rows": dups[:20], "n_duplicate_rows": len(dups),
        # raw 丢了但 verified 还在的位：**已按 verified 的 p_target 正常计分**，
        # 不再当空位记 0。n_verified_only > 0 说明产物被删过，必须在报告里交代。
        "n_verified_only": anom["n_verified_only"], "verified_only": anom["verified_only"],
        "n_raw_only": anom["n_raw_only"], "raw_only": anom["raw_only"],
        # 同一格有多份产物时选了哪一份：必须逐格可查，不能靠文件名排序的巧合
        "variant_priority": anom["variant_priority"],
        "variant_choices": anom["variant_choices"],
        "per_target": per_target,
    }
    return out


# --------------------------------------------------------------------------- #
def _is_new_wave(src: str) -> bool:
    """这条记录是不是为本协议补的那一批。

    判据用**目录名的模式** `_s<数字>$`，不用子串匹配：先前写成 `"_s" in src` 时，
    `full_slrl_taneda29` 里正好含 `_s`，于是权威批被整批误判成新批，
    老批样本数为 0 → 打印时 None 格式化崩掉。
    """
    return bool(src) and (bool(NEW_WAVE_RE.search(src)) or src.startswith("topk10_"))


def wave_consistency(res_method: dict) -> dict:
    """旧批次（campaign v2 权威目录）与新补 seed 的分布是否一致。

    为什么要这一步：两批 seed 的生成代码不是同一个 mtime 的版本
    （权威批 2026-11-26~28，补批用 2026-11-29 之后的 harness）。逐项核对过
    差异只在元数据字段与一个标签拼法上，但**"看过代码觉得没影响"不是证据**，
    所以这里用实测分布核一遍：q 的均值、解出率（mfe_hit）、空位率。
    不一致就不能把两批放进同一个候选列表。
    """
    old_q, new_q, old_h, new_h = [], [], 0, 0
    old_n = new_n = 0
    for t in res_method.get("per_target", []):
        for sl in t["slots"]:
            tgt_new = _is_new_wave(sl.get("src") or "")
            if sl["state"] != "ok":
                (new_q if tgt_new else old_q).append(0.0)
                if tgt_new: new_n += 1
                else: old_n += 1
                continue
            if tgt_new:
                new_q.append(sl["q"]); new_n += 1; new_h += bool(sl.get("mfe_hit"))
            else:
                old_q.append(sl["q"]); old_n += 1; old_h += bool(sl.get("mfe_hit"))
    def ms(v):
        return {"n": len(v), "mean": (sum(v)/len(v) if v else None),
                "sd": (st.stdev(v) if len(v) > 1 else None)}
    return {"old": {**ms(old_q), "mfe_hit_rate": (old_h/old_n if old_n else None)},
            "new": {**ms(new_q), "mfe_hit_rate": (new_h/new_n if new_n else None)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(BENCH_FILES))
    ap.add_argument("--methods",
                    default="nemo,rnainverse,samfeo,desirna,samplingdesign,lm,lm_rank")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9",
                    help="预先规定的采样顺序；必须正好 10 个")
    ap.add_argument("--exclude-ids", default="",
                    help="排除的题号（逗号分隔）。Rfam-Taneda 必须排 16,23："
                         "那两题的 q_i 在 ViennaRNA 的配分函数模型里无定义。"
                         "⚠️ 不要改用 data/taneda/taneda27.jsonl —— 那个文件把题号"
                         "重编成 1..27，拿它去索引 taneda29 的产物会从 id=16 起"
                         "整体错位配题。")
    ap.add_argument("--variant-priority", default=",".join(VARIANT_PRIORITY_DEFAULT),
                    help="同一个 (seed,chunk) 有多份产物时的选取优先级，逗号分隔。"
                         "plain=单进程整块正常产物；rerun=撞时限后整块重跑；"
                         "parts=当初拆进程跑的 _pN（合起来算一份）；"
                         "uniform=为拆进程格子补的单进程整块版。"
                         "默认 plain,rerun,parts,uniform=用该批实际产出的那一份；"
                         "敏感性分析用 plain,rerun,uniform,parts。")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    seed_order = [int(x) for x in a.seeds.split(",") if x != ""]
    if len(seed_order) != N_SLOTS:
        raise SystemExit(f"协议要求正好 {N_SLOTS} 个输出位置，给了 {len(seed_order)}")

    rows = load_bench(a.bench)
    excl = {int(x) for x in a.exclude_ids.split(",") if x.strip()}
    if excl:
        rows = {k: v for k, v in rows.items() if k not in excl}
        print(f"[topk] 排除题号 {sorted(excl)} → 剩 {len(rows)} 题")
    res = {"protocol": "unified_topk_v1 (UEP 2026-12-03)",
           "weights": {f"top{k}": WEIGHTS[k] for k in K_TOP},
           "q_definition": "p(y*|x) = exact Boltzmann probability via "
                           "RNA.fold_compound(x).pr_structure(y*), ViennaRNA 2.8.0 / "
                           "Turner2004 / 37C / dangles=2 / noLP=0",
           "bench": a.bench, "n_targets": len(rows), "seed_order": seed_order,
           "excluded_ids": sorted(excl),
           "excluded_reason": ("q_i = p(y*|x) 在这些靶标上无定义：内环超过 ViennaRNA "
                               "MAXLOOP=30，配分函数不枚举该结构而 eval_structure 照算 "
                               "→ p 可 >1（实测到 40.2）。baseline_fix_spec §C-3"
                               if excl else None),
           "methods": {}}
    for m in a.methods.split(","):
        m = m.strip()
        if not m:
            continue
        print(f"[topk] {m} × {a.bench} ...", flush=True)
        r = eval_method(m, a.bench, rows, seed_order,
                        tuple(a.variant_priority.split(",")))
        if r.get("status") == "ok":
            r["wave_consistency"] = wave_consistency(r)
        res["methods"][m] = r
        if r["status"] != "ok":
            print(f"  ⚠️ {r['status']}: {r.get('run_dir')}")
            continue
        print(f"  Top-1 {r['top1']['mean']:.4f}  Top-5 {r['top5']['mean']:.4f}  "
              f"Top-10 {r['top10']['mean']:.4f}  Score {r['final_score']['mean']:.4f}"
              f"  空位 {r['empty_slots_total']}  未验证 {r['n_unverified_rows']}"
              f"  缺p {r['n_missing_p_target']}  重复行 {r['n_duplicate_rows']}"
              f"  仅verified {r.get('n_verified_only', 0)}  仅raw {r.get('n_raw_only', 0)}")
        for vc in r.get("variant_choices", []):
            print(f"    变体选择 {vc['run_dir']} s{vc['seed']}/c{vc['chunk']}："
                  f"有 {vc['available']}（可用性 {vc.get('usable', {})}）→ 用 {vc['used']}"
                  f"（{vc['n_files_used']} 个文件）")
        wc = r["wave_consistency"]
        def _f(x, nd=4):
            return "—" if x is None else f"{x:.{nd}f}"
        if wc["new"]["n"] and wc["old"]["n"]:
            print(f"    批次一致性: 旧 n={wc['old']['n']} q̄={_f(wc['old']['mean'])} "
                  f"解出率={_f(wc['old']['mfe_hit_rate'], 3)}  |  "
                  f"新 n={wc['new']['n']} q̄={_f(wc['new']['mean'])} "
                  f"解出率={_f(wc['new']['mfe_hit_rate'], 3)}")
        else:
            print(f"    批次: 单一批次（旧 n={wc['old']['n']} 新 n={wc['new']['n']}）")
        print(f"    目录: {r['run_dirs_used']}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
