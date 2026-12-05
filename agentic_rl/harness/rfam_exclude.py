"""第一道门：按 family + clan 建排除表。

为什么不能只比结构字符串：ArchiveII 的结构本身就是从 Rfam 收来的（来源含 RNA STRAND v2.0、
5S ribosomal RNA database、Rfam 9.1、tmRDB），Rfam-Taneda 也取自 Rfam。训练用某物种的
5S rRNA、测试用另一物种的 5S rRNA，字符串不同而折叠相同，任何字符串比对都发现不了。

三路合并（规格要求，不能只用其中一路）：
  1. 种子 accession：ArchiveII 覆盖的十个家族的常见起点。
  2. clan 展开：对第 1 路每个 accession 取它的 clan，把该 clan 下全部家族拉进来。
  3. 文本兜底：扫全库每个家族的 rna_type 和 description，对关键词大小写无关匹配。

与规格的一处偏差：第 3 路用**词边界**正则而不是裸子串。裸子串会让 `SSU` 命中
"ti(ssu)e"、`LSU` 命中 "pu(lsu)s" 这类无关家族。关键词集合与规格一字不差，只是加了边界。

用法：python -I rfam_exclude.py <raw 目录> [--out 排除表.tsv]
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import sys

# 第 1 路：规格给的起点。规格明说「这几个只是起点，必须用下面两路补全」。
SEED_ACCS = {
    "RF00001": "5S rRNA", "RF00005": "tRNA",
    "RF00017": "SRP", "RF00169": "SRP",
    "RF00023": "tmRNA",
    "RF00010": "RNase P", "RF00011": "RNase P",
    "RF00029": "Group II intron",
    # 规格的起点清单里没给 Group I intron 的 accession，但 ArchiveII 有 98 条 Group I intron。
    # RF00028 是 RF00029 的同系列对应项，补上。
    "RF00028": "Group I intron",
}

# 第 3 路：规格列的关键词，原样照抄。
KEYWORDS = ["5S", "SRP", "signal recognition", "tRNA", "tmRNA", "RNase P",
            "ribonuclease P", "16S", "23S", "SSU", "LSU", "ribosomal", "telomerase"]
KW_RE = [(k, re.compile(rf"(?<![0-9A-Za-z]){re.escape(k)}(?![0-9A-Za-z])", re.I)) for k in KEYWORDS]

# 规格的 `group I intron` / `group II intron` 两个词条在 Rfam 15.1 上一个都匹配不到：
# 库里的写法是 "Group I catalytic intron"（RF00028）和 "Group II catalytic intron D1-D4-N"
# （RF01998/1999/2001/2003/2004/2005/2012，家族名还带连字符 group-II-D1D4-N）。
# 照字面匹配会漏掉全部 8 个内含子家族 —— 而 ArchiveII 有 98 条 Group I + 11 条 Group II。
# 这里放宽成「group + 罗马数字」与「intron」同时出现，分隔符不限。
KW_RE += [
    ("group I intron", re.compile(r"group[\s_-]*I(?![IVX0-9A-Za-z]).*intron|intron.*group[\s_-]*I(?![IVX0-9A-Za-z])", re.I | re.S)),
    ("group II intron", re.compile(r"group[\s_-]*II(?![IVX0-9A-Za-z]).*intron|intron.*group[\s_-]*II(?![IVX0-9A-Za-z])", re.I | re.S)),
]

FAM_ACC, FAM_ID, FAM_DESC, FAM_TYPE = 0, 1, 3, 18     # family.txt 的列号（0 起）


def _rows(path):
    with gzip.open(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            yield line.rstrip("\n").split("\t")


def build(raw_dir):
    """返回 (排除表 {acc: 记录}, 全库家族表 {acc: (id, desc, rna_type)}, clan 索引)。"""
    fams = {}
    for c in _rows(os.path.join(raw_dir, "family.txt.gz")):
        if len(c) > FAM_TYPE:
            fams[c[FAM_ACC]] = (c[FAM_ID], c[FAM_DESC], c[FAM_TYPE])

    acc2clan, clan2accs = {}, {}
    for c in _rows(os.path.join(raw_dir, "clan_membership.txt.gz")):
        if len(c) >= 2:
            acc2clan[c[1]] = c[0]
            clan2accs.setdefault(c[0], []).append(c[1])
    clan_name = {c[0]: c[1] for c in _rows(os.path.join(raw_dir, "clan.txt.gz")) if len(c) >= 2}

    excl = {}

    def mark(acc, route, why):
        if acc not in fams:
            return
        rid, desc, typ = fams[acc]
        rec = excl.setdefault(acc, {"rfam_acc": acc, "rfam_id": rid, "rna_type": typ,
                                    "description": desc, "routes": [], "why": []})
        if route not in rec["routes"]:
            rec["routes"].append(route)
            rec["why"].append(why)

    # 第 1 路
    for acc, label in SEED_ACCS.items():
        mark(acc, "seed_acc", f"规格起点：{label}")
    # 第 2 路
    for acc in list(SEED_ACCS):
        cl = acc2clan.get(acc)
        if not cl:
            continue
        for m in clan2accs.get(cl, []):
            mark(m, "clan", f"与 {acc} 同属 clan {cl}（{clan_name.get(cl, '?')}）")
    # 第 3 路
    for acc, (rid, desc, typ) in fams.items():
        hay = f"{typ} {desc} {rid}"
        hits = [k for k, rx in KW_RE if rx.search(hay)]
        if hits:
            mark(acc, "text", "关键词 " + ", ".join(hits))

    return excl, fams, (acc2clan, clan2accs, clan_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out", default=None, help="排除表 TSV 落盘路径")
    a = ap.parse_args()

    excl, fams, _ = build(a.raw_dir)
    by_route = {}
    for r in excl.values():
        by_route[tuple(sorted(r["routes"]))] = by_route.get(tuple(sorted(r["routes"])), 0) + 1
    print(f"全库 {len(fams)} 个家族，排除表 {len(excl)} 个（{100*len(excl)/len(fams):.1f}%）")
    for k, v in sorted(by_route.items(), key=lambda t: -t[1]):
        print(f"  命中路数 {'+'.join(k):22s} {v:4d}")
    if a.out:
        with open(a.out, "w") as fh:
            fh.write("rfam_acc\trfam_id\trna_type\troutes\twhy\tdescription\n")
            for acc in sorted(excl):
                r = excl[acc]
                fh.write(f"{acc}\t{r['rfam_id']}\t{r['rna_type']}\t{'+'.join(r['routes'])}"
                         f"\t{'; '.join(r['why'])}\t{r['description']}\n")
        print(f"排除表已写入 {a.out}（{len(excl)} 行，必须人工过目后再建池）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
