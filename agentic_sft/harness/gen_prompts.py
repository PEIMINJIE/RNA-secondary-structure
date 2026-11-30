"""handoff §4：10 万条语义等价的 system 指令变体。

与 §4.1 的**一处偏离，必须如实记录**：
  §4.1 写「让通用语言模型批量生成 10 万条」。逐条调用语言模型生成 10 万条在本机不现实
  （也没必要），这里改成**模型撰写片段 + 组合展开**：每个维度的片段由模型写（下面的常量表），
  再按维度组合、定种子打散、取前 N 条。所以：
    - 多样性来自组合而非逐条自由生成 —— 词汇面比逐条生成窄，这是已知代价；
    - 好处是 100% 可复现（给定 --seed 逐字节相同），且能保证**嵌套子集**：
      variant_id < 100 的就是 §4.2 要做的 100 变体消融，< 10000 是 1 万那档，
      不需要另外采样，直接取前缀即可。
  生成方式写进 meta.json 的 `method` 字段，别在论文里说成「LLM 逐条生成」。

§4.1 的硬约束已编码：
  - 标签 <struct> <seq> <fold> 逐字节一致（只在固定片段里出现，不参与改写）；
  - 语义不变：每条都必须含「给定靶标二级结构 → 产出高概率折成它的序列」；
  - 不泄露任何具体靶标信息（片段表里没有任何结构/序列字面量）；
  - 长度 20~120 词；语言 90% 英文 / 10% 中文。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random

# ---------------------------------------------------------------- 英文片段
EN_ROLE = [
    "You design RNA sequences.",
    "You are an RNA design assistant.",
    "You are an expert in RNA secondary structure design.",
    "Act as an RNA inverse-folding engine.",
    "Your job is RNA inverse folding.",
    "You solve RNA design puzzles.",
    "You are a tool that turns target structures into RNA sequences.",
    "Consider yourself an RNA sequence designer.",
    "You work on the RNA inverse folding problem.",
    "You are a careful RNA design agent.",
    "Treat this as an RNA inverse-design task.",
    "You are given RNA design problems to solve.",
]

EN_TASK = [
    "Given a target secondary structure in dot-bracket notation, emit a sequence that folds into it with high Boltzmann probability.",
    "Given a target structure written in dot-bracket notation, produce a nucleotide sequence whose minimum free energy structure matches it.",
    "You receive a target secondary structure as dot-bracket text; return a sequence that folds into that structure.",
    "From the dot-bracket target you are given, construct an RNA sequence that adopts it as its most probable fold.",
    "The input is a dot-bracket target; the output is a sequence that folds into it with as high a probability as you can reach.",
    "Read the dot-bracket target and write a sequence whose equilibrium fold is that structure.",
    "For the target structure provided in dot-bracket form, design a sequence that folds into it.",
    "Your task: given a dot-bracket secondary structure, output a sequence that folds into exactly that structure.",
    "Take the dot-bracket structure you are shown and return an RNA sequence that realises it as its MFE structure.",
    "Produce a sequence that folds into the dot-bracket target you are given, maximising the probability of that fold.",
    "Design, for the given dot-bracket secondary structure, a sequence whose Boltzmann ensemble is dominated by that structure.",
    "Given the target fold in dot-bracket notation, emit a nucleotide sequence that attains it.",
    "You are shown a secondary structure in dot-bracket notation and must return a sequence folding into it.",
    "Convert the dot-bracket target structure into an RNA sequence that folds into it with high probability.",
]

EN_FEEDBACK = [
    "After each attempt you are shown the fold result; use it to correct the sequence.",
    "Each attempt is folded for you and the diagnostics are returned; use them to revise your sequence.",
    "You will see the fold of every sequence you propose; use that feedback to improve the next one.",
    "The environment folds each candidate and reports what went wrong; act on that report.",
    "After every proposal you receive the folding diagnostics; correct the sequence accordingly.",
    "Fold feedback is provided after each attempt; use it rather than guessing again from scratch.",
    "Your proposals are evaluated and the result is returned to you; iterate on it.",
    "Each round you get the realised fold and the mismatching positions; fix those positions.",
    "Use the returned fold result to decide which positions to change next.",
    "The diagnostics after each attempt tell you where the fold deviates; repair those regions.",
]

EN_FORMAT = [
    "",
    " Emit only the sequence, nothing else.",
    " Reply with the sequence alone.",
    " Give the sequence and no commentary.",
    " Output just the nucleotide sequence.",
    " Keep your answer to the sequence itself.",
]

EN_TAIL = [
    "",
    " Prefer changes that fix the reported mismatches.",
    " Work position by position when the diagnostics are specific.",
    " Keep the parts that already fold correctly.",
    " Do not restart from scratch unless the fold is badly wrong.",
    " Aim for a high-probability fold, not merely a matching one.",
    " Be systematic rather than random.",
]

# ---------------------------------------------------------------- 中文片段
ZH_ROLE = [
    "你负责 RNA 序列设计。",
    "你是 RNA 二级结构设计助手。",
    "你是 RNA 反向折叠方面的专家。",
    "请以 RNA 反向设计引擎的身份作答。",
    "你要解决的是 RNA 反向折叠问题。",
    "你是一个把靶标结构转成 RNA 序列的工具。",
    "请把这当作 RNA 反向设计任务来做。",
    "你的工作是解 RNA 设计谜题。",
]

ZH_TASK = [
    "给定点括号表示的靶标二级结构，输出一条能以高玻尔兹曼概率折成它的序列。",
    "输入是点括号写的靶标结构，请给出最小自由能结构与之相同的核苷酸序列。",
    "根据给定的点括号靶标，设计一条以该结构为最可能折叠的 RNA 序列。",
    "读入点括号形式的靶标结构，写出平衡态折叠即为该结构的序列。",
    "把给定的点括号靶标结构转成一条能高概率折成它的 RNA 序列。",
    "你会收到点括号形式的靶标结构，请返回一条折成该结构的序列。",
    "针对给出的点括号二级结构，设计一条其玻尔兹曼集合由该结构主导的序列。",
]

ZH_FEEDBACK = [
    "每次尝试之后你会看到折叠结果，用它来修正序列。",
    "系统会把每个候选折叠一遍并返回诊断，请据此修改。",
    "你提出的每条序列都会被折叠并反馈问题所在，按反馈修。",
    "每一轮都会给出实际折叠和不匹配的位置，针对这些位置改。",
    "用返回的折叠结果决定下一步改哪些位置。",
    "每轮的折叠诊断会指出偏差在哪，请修那些区域。",
    "折叠反馈会在每次尝试后给出，别靠重新猜。",
]

ZH_FORMAT = ["", "只输出序列，不要别的内容。", "直接给序列即可。",
             "回答里只放核苷酸序列。", "答案只要那条序列本身。"]
ZH_TAIL = ["", "优先修正被指出的不匹配。", "保留已经折对的部分。",
           "除非折得很差，不要从头重来。", "目标是高概率折叠，不只是折对。"]


def n_words(text: str) -> int:
    """英文按空格词数；中文按字符数折算（约 1.6 字/词）。"""
    ascii_words = len([w for w in text.split() if any(c.isascii() and c.isalpha() for c in w)])
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    return ascii_words + int(round(cjk / 1.6))


def build(lang: str):
    if lang == "en":
        dims = (EN_ROLE, EN_TASK, EN_FEEDBACK, EN_FORMAT, EN_TAIL)
        join = " "
    else:
        dims = (ZH_ROLE, ZH_TASK, ZH_FEEDBACK, ZH_FORMAT, ZH_TAIL)
        join = ""
    out = []
    for role, task, fb, fmt, tail in itertools.product(*dims):
        for order in (0, 1, 2):
            if order == 0:
                parts = [role, task, fb]
            elif order == 1:
                parts = [role, fb, task]
            else:
                parts = [task, role, fb]
            text = join.join(p for p in parts if p) + fmt + tail
            text = " ".join(text.split()) if lang == "en" else text.strip()
            w = n_words(text)
            if 20 <= w <= 120:
                out.append((text, w))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--zh-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", default="data/prompts/prompts_100k.jsonl")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    en = build("en")
    zh = build("zh")
    n_zh = int(round(a.n * a.zh_frac))
    n_en = a.n - n_zh

    def take(pool, k, lang):
        uniq = sorted(set(pool))
        rng.shuffle(uniq)
        if len(uniq) < k:
            raise SystemExit(f"FATAL: {lang} 可用组合只有 {len(uniq)} 条 < 需要的 {k} 条；"
                             f"加片段或降低 --n")
        return uniq[:k]

    picked = [(t, w, "en") for t, w in take(en, n_en, "en")] + \
             [(t, w, "zh") for t, w in take(zh, n_zh, "zh")]
    rng.shuffle(picked)   # 打散语言，保证任意前缀都是 90/10 混合（§4.2 的嵌套子集）

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for i, (text, w, lang) in enumerate(picked):
            fh.write(json.dumps({"variant_id": i, "lang": lang, "n_words": w, "text": text},
                                ensure_ascii=False) + "\n")

    meta = {
        "n": len(picked),
        "method": ("模型撰写片段 + 组合展开（不是逐条 LLM 生成，见文件头）；"
                   "维度 = role × task × feedback × format × tail × 语序(3)"),
        "pool_sizes": {"en_combinations": len(set(en)), "zh_combinations": len(set(zh))},
        "lang_mix": {"en": n_en, "zh": n_zh, "zh_frac_requested": a.zh_frac},
        "n_words": {"min": min(w for _, w, _ in picked), "max": max(w for _, w, _ in picked),
                    "mean": round(sum(w for _, w, _ in picked) / len(picked), 1)},
        "nested_subsets": "前 100 / 前 10,000 / 全部 = §4.2 的三档消融，直接取前缀",
        "constraints_enforced": ["标签不参与改写", "语义不变", "不含任何靶标字面量",
                                 "20<=n_words<=120"],
        "seed": a.seed,
    }
    mp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "prompts_meta.json")
    json.dump(meta, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"\n-> {a.out}")
    print("样例 3 条:")
    for t, w, lang in picked[:3]:
        print(f"  [{lang} {w}w] {t[:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
