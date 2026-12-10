"""verl 的终局 reward：**折对了就按概率给分，没折对就是 0**。

## 全式

    R = p(target | final_seq)      如果 final_seq 的 MFE 折叠命中靶标
      = 0                          其余一切情况

「其余一切情况」包括：一条候选都没给、长度不对、含非 ACGU 字母、折出来不是靶标。
于是 **R ∈ [0, 1]**，没有量纲、没有可调权重、没有附加代价项 —— 工具花费 / 空转轮数 /
非法调用全都不进 R（它们仍逐条记在日志里）。

## 判据：mfe_hit 用能量相等，不是结构串相等

    solved = |eval_structure(final_seq, target) − mfe_energy(final_seq)| < 1e-6

共最优（co-optimal）时点括号串可以不同而能量完全相同。用串相等会把正确答案判成错，
仓库 verify.py 的 `mfe_hit` 就是这个口径，2026-12-05 的 subopt 测量也踩到过
（rank-1 的串与靶标不同但能量都是 −18.700）。

## p 的取法

    fc.pf(); p = fc.pr_structure(target)

这是靶标结构在该序列 Boltzmann 集合里的概率。MFE 命中时 p 一般在 0.01~0.9；
命中但 p 低说明设计不稳健（集合里还有很多竞争结构），所以 p 恰好是「有多好」的刻度。
⚠️ `pr_structure` 偶尔返回 > 1（poly-GC 长茎、共最优数量级爆炸，实测见过 8.62），
   那是数值病例，裁到 1.0 并在日志里标记 `p_pathological`。

## 稀疏性：这个 reward 在 step-0 很可能全是 0

实测（干净池 100 条抽样）：随机 ACGU 的 p 有 93% 下溢到 1e-20 以下、全 A 是 99%，
而 scaffold=none 的零样本 rollout（smoke2，512 条）**一条可用候选都没给出来**。
全 0 的组 `std == 0`，DAPO Dynamic Sampling 会把它们全部丢掉并重采 ——
这是设计如此，不是故障。要看的诊断是 verl 打印的「被丢组共享值 → 组数」计数：
如果 10 轮 gen 之后仍然全被丢掉，训练会明确报错停下，而不是空转。

## 环境侧折叠不计入 charged

算 p 要 pf()、判 solved 要 mfe()，这些是环境为了算 reward 自己做的，
不进 episode 的 mfe_equiv_charged。公布的「同等折叠预算」只算策略自己发起的调用。
"""

from __future__ import annotations

import os
import sys

HARNESS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness")
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import RNA                        # noqa: E402

import rna_tools as T             # noqa: E402
import rnaenv                     # noqa: E402

_PINNED = False
_MD = None


def _pin():
    global _PINNED, _MD
    if not _PINNED:
        rnaenv.pin_env()          # ViennaRNA 2.8.0 + Turner2004 + 37°C + dangles=2 + noLP=0
        _MD = rnaenv.model_details()
        _PINNED = True
    return _MD


def _assistant_turns(solution_str: str) -> list[str]:
    """把多轮轨迹切成 assistant 轮的文本。切不出来就整段当一轮。

    🚨 verl 的 solution_str = decode(response_ids)，起点在 prompt 的 generation prompt
       **之后**，所以**第一轮 assistant 的内容是裸的**，前面没有 `<|im_start|>assistant`。
       只按标记切会整轮丢掉第一轮 —— 工具调用和候选序列大多在第一轮，
       漏了它 charged / n_calls / n_malformed 全是 0（2026-12-05 单测抓到）。
    """
    parts = solution_str.split("<|im_start|>")
    turns = []
    if parts and parts[0].strip():
        turns.append(parts[0])                       # 裸的第一轮
    for p in parts[1:]:
        role, _, body = p.partition("\n")
        if role.strip() == "assistant":
            turns.append(body)
    return [t.replace("<|im_end|>", "") for t in turns] or [solution_str]


def _candidate(text: str, L: int) -> str | None:
    """从一轮里取出合法候选序列：先看工具调用的参数，再看 <seq>。长度必须正好 L。"""
    for call in T.parse_tool_calls(text):
        for key in ("sequence", "sequences"):
            v = call.get("arguments", {}).get(key)
            if not v:
                continue
            s = T.despace(str(v).splitlines()[0]).upper().replace("T", "U")
            if len(s) == L and set(s) <= T.ALPHABET:
                if call.get("name") == "mutate":     # 候选是改完之后的那条，不是传进去的那条
                    m, _ = T.apply_mutations(s, str(call.get("arguments", {}).get("changes", "")))
                    s = m or s
                return s
    s = T.parse_final_seq(text, L)
    return s if s and len(s) == L and set(s) <= T.ALPHABET else None


def compute_score(data_source=None, solution_str="", ground_truth="", extra_info=None, **kwargs):
    """verl 的 custom reward function 入口。ground_truth = 靶标 dot-bracket 串。

    返回 dict：`score` 进训练，其余键只进日志（rollout dump + DAPO 过滤可选指标）。
    """
    md = _pin()
    target = ground_truth if isinstance(ground_truth, str) else str(ground_truth)
    L = len(target)
    turns = _assistant_turns(solution_str)

    # --- 逐轮扫：取最后一条合法候选；其余计数只进日志
    charged, n_malformed, n_idle, n_calls = 0.0, 0, 0, 0
    final_seq = None
    for text in turns:
        cand = _candidate(text, L)
        if cand is None:
            n_idle += 1
        else:
            final_seq = cand
        for call in T.parse_tool_calls(text):
            name = call.get("name")
            if name not in T.COST:
                n_malformed += 1
                continue
            n_calls += 1
            units = 1
            if name == "energy_of":                  # 按条序列计费
                v = call.get("arguments", {}).get("sequences", "")
                units = max(1, len([x for x in str(v).splitlines() if x.strip()]))
            charged += T.COST[name] * units
            for key in ("sequence", "sequences"):
                v = call.get("arguments", {}).get(key)
                if v:
                    s = T.despace(str(v).splitlines()[0]).upper().replace("T", "U")
                    if len(s) != L or not set(s) <= T.ALPHABET:
                        n_malformed += 1
                    break

    # --- 没给出合法候选 → 0 分，连折叠都不用做
    if final_seq is None:
        return {
            "score": 0.0, "solved": 0.0, "gave_candidate": 0.0, "p_target": 0.0,
            "p_pathological": 0.0, "bp_distance": float(L), "dg_gap": 0.0,
            "charged": float(charged), "n_calls": float(n_calls),
            "n_idle": float(n_idle), "n_malformed": float(n_malformed),
            "target_len": float(L),
        }

    # --- 折一次：MFE 命中才给分
    fc = RNA.fold_compound(final_seq, md)
    mfe_struct, e_mfe = fc.mfe()
    e_target = fc.eval_structure(target)
    solved = abs(e_target - e_mfe) < 1e-6              # 能量相等，不是串相等

    p = 0.0
    patho = False
    if solved:
        fc2 = RNA.fold_compound(final_seq, md)
        fc2.pf()
        raw = fc2.pr_structure(target)
        if raw is None or raw < 0.0:
            p = 0.0
        elif raw > 1.0:                                # 数值病例，见 docstring
            p, patho = 1.0, True
        else:
            p = float(raw)

    return {
        "score": float(p),                             # ← 唯一进训练的量，∈ [0,1]
        "solved": float(solved),
        "gave_candidate": 1.0,
        "p_target": float(p),
        "p_pathological": float(patho),
        "bp_distance": float(RNA.bp_distance(mfe_struct, target)),
        "dg_gap": float(e_target - e_mfe),             # ≥0；0 = 命中
        "charged": float(charged),
        "n_calls": float(n_calls),
        "n_idle": float(n_idle),
        "n_malformed": float(n_malformed),
        "target_len": float(L),
    }
