"""Rfam seed 比对的解析与清洗。只做读取，不折叠、不过滤业务规则。

按规格《RNA 训练靶标池构建规格（Rfam 天然序列）》「造一条靶标」第 1、2 步：
  - Stockholm 会折行：同一条序列占多行，每行重复序列名，必须按序列名聚合拼接，
    不能按行数（按行数会把 6,966 条数成 14,787 条）。
  - 跳过 `#` 注释行和 `//` 结束行。`#=GC SS_cons` / `#=GC RF` 用不上：
    我们要的是单条序列的 MFE，不是共识结构。
  - 清洗一行搞定 gap、小写、T→U、IUPAC 简并符（简并符是删掉不是替换，所以序列会变短）。
  - 被删掉的字符数占原长 > 5% 的序列直接丢，计数进 provenance 的 too_many_ambiguous。
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field

CLEAN_RE = re.compile(r"[^ACGU]")
GAP_RE = re.compile(r"[.\-~_]")
AMBIG_MAX_FRAC = 0.05


def clean(raw: str) -> tuple[str, float]:
    """返回 (清洗后的序列, 简并符占该序列自身长度的比例)。

    ⚠️ 分母是**去 gap 之后**的长度，丢弃比例只算 IUPAC 简并符，不算 gap。
    seed 是多序列比对，每条序列都被 gap 垫到比对宽度，全库 gap 占 50.3% 的字符；
    把 gap 算进「被删掉的字符」会让 5% 这道门误伤掉 84% 的序列（109,390 → 17,593）。
    规格里这道门的理由写的是「简并符太多，说明测序质量差」—— gap 是比对产物，
    不是测序质量。全库真·简并符只占 0.00%（约 881 个字符），这道门本来就该几乎不拦。
    """
    up = raw.upper().replace("T", "U")
    ungapped = GAP_RE.sub("", up)
    seq = CLEAN_RE.sub("", ungapped)
    dropped = (len(ungapped) - len(seq)) / len(ungapped) if ungapped else 1.0
    return seq, dropped


@dataclass
class Family:
    acc: str = ""                                    # RF00001
    rid: str = ""                                    # 5S_rRNA
    desc: str = ""                                   # #=GF DE
    rna_type: str = ""                               # #=GF TP
    seqs: dict[str, str] = field(default_factory=dict)   # 序列名 -> 拼接后的原始串


def iter_families(path):
    """逐个 yield Family。Rfam.seed 是 latin-1，不是 utf-8。"""
    op = gzip.open if str(path).endswith(".gz") else open
    fam = Family()
    with op(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#=GF "):
                tag, _, val = line[5:].partition(" ")
                val = val.strip()
                if tag == "AC":
                    fam.acc = val
                elif tag == "ID":
                    fam.rid = val
                elif tag == "DE":
                    fam.desc = val
                elif tag == "TP":
                    fam.rna_type = val
            elif line.startswith("#") or not line.strip():
                continue                              # 其它注释行（含 #=GC/#=GR/#=GS）一律跳过
            elif line.startswith("//"):
                if fam.acc:
                    yield fam
                fam = Family()
            else:
                name, _, chunk = line.partition(" ")
                if chunk:
                    # 折行：同名的接在后面
                    fam.seqs[name] = fam.seqs.get(name, "") + chunk.strip()
    if fam.acc:
        yield fam


def clean_family(fam: Family, min_len: int, max_len: int):
    """清洗一个家族的全部序列，按窗口过滤，再按序列字符串去重。

    返回 (保留的 [(序列名, 序列)], 计数字典)。序列级去重是免费的，先做能省折叠；
    规格要求的「结构级去重在限额之前」由调用方在折叠后完成。
    """
    kept, seen = [], set()
    cnt = {"n_seqs": len(fam.seqs), "too_many_ambiguous": 0,
           "out_of_window": 0, "dup_seq_within_family": 0}
    for name, raw in fam.seqs.items():
        seq, dropped = clean(raw)
        if dropped > AMBIG_MAX_FRAC:
            cnt["too_many_ambiguous"] += 1
            continue
        if not (min_len <= len(seq) <= max_len):
            cnt["out_of_window"] += 1
            continue
        if seq in seen:
            cnt["dup_seq_within_family"] += 1
            continue
        seen.add(seq)
        kept.append((name, seq))
    return kept, cnt
