"""把 DesiRNA 复制到构建目录并打补丁（原仓库保持原样 —— 它是下载来的不可信数据）。

两个补丁，都对应 baseline_fix_spec §A-2，可独立选择：

  p11    DesiRNA.py:  if stats.global_step % 10 == 0:   ->   % 1 == 0
  p9out  主循环体包一层 try/except，接住折叠预算闸并 **break**，让收尾输出照常执行

p11：为什么这是预算正确性而不是调参
-------------------------------------------------------------------------------
那个 `% 10` 控制的是「隔多久检查一次是否已解出」。在它为 10 的情况下，任何运行
至少要跑满 10 个外层 RE 步才可能提前退出，而一个 RE 步 ≈ 10 replica × 100 内层步
× ~1.35 次折叠 ≈ 1,348 次 —— 也就是说**最短运行就是约 13,480 次折叠，
B=10,000 在结构上不可达**。实测印证：800 次运行的 `fold_budget_used` 最小值
恰好 13,480，低于 10,000 的运行数 = 0。所以在 `% 10` 下「B=10,000 的 DesiRNA」
这句话没有对象，表里那一行不是同预算的数。

⚠️ 它确实会让 DesiRNA 更容易早停，所以**必须同时留一组原配置的参考列**
（不打这个补丁、`-e` 用上游默认），并验证解出题数没掉。§A-3 #18 就是这个要求。

p9out：为什么非打不可（2026-11-29 加）
-------------------------------------------------------------------------------
#9 的跨进程预算闸在预算轴上是对的 —— `results/campaignV2/desirna_*_gate` 的
`fold_budget_shared` 恰好落在 10,001–10,006，B=10,000 一次不差。
**但那 29/29 条记录的 `designed_sequence` 全是 None、`rc=7`**：闸抛出的异常
从 DesiRNA 的主循环里一路冒到顶，`sio.parse_and_output_results()` 根本没机会跑，
设计全丢了。

而 spec §A-2 #9 要的是 NEMO 那种行为：到上限后**走正常输出路径**
（NEMO 的 C++ 原版就在退出前打印 closest_seq，所以它天然满足 §5.1）。

后果不是「少一列数」而是「唯一的单变量参考列不存在」：要回答 spec 在 DesiRNA
那节留的那个问题 ——「#10/#11 有没有把方法改坏」—— 必须拿「只加闸、其余原配置」
去比「闸 + e1 + %1」。`_gate` 不产出设计，这个比较就做不出来。

配套改动在 `harness/foldcount.py`：闸现在**只响一次**（首次触发写进共享内存，
之后所有进程都不再抛）。不然即使这里 break 出来，收尾输出只要再折一次就又被打断。
触发点记成 `budget_fired_at`，触发之后的折叠数记成 `post_gate_folds` ——
后者很大就说明有人吞了异常还在搜，一眼看得出来。

用法：
    python -I env/patch_desirna.py --patches p9out       -> build/desirna_p9out
    python -I env/patch_desirna.py --patches p9out,p11   -> build/desirna_p9out_p11
    python -I env/patch_desirna.py --patches p11 --dst build/desirna_patched   # 旧默认
    python -I env/patch_desirna.py --check                # 只检查锚点还在不在
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DEFAULT = os.path.join(ROOT, "third_party", "desirna")

# 锚点写全行并带缩进：子串匹配会在别处误命中，而缩进变化意味着上游重构过，
# 那时候宁可失败也不要盲改。每个补丁还带一个 verify 串，打完必须能找到。
P11_ANCHOR = "        if stats.global_step % 10 == 0:"
P11_REPLACE = (
    "        # [RNA harness #11] % 10 -> % 1：原值使最短运行 = 10 个 RE 步\n"
    "        # ≈ 13,480 次折叠，B=10,000 结构上不可达。见 env/patch_desirna.py\n"
    "        if stats.global_step % 1 == 0:")

P9_ANCHOR = (
    "        seqence_score_list, stats = remc.mutate_sequence_re("
    "seqence_score_list, nt_list, stats, sim_options, input_file)\n"
    "        seqence_score_list, stats = remc.replica_exchange("
    "seqence_score_list, stats, sim_options)")
P9_REPLACE = (
    "        # [RNA harness #9] 折叠预算闸要走正常输出路径，不能把进程打断。\n"
    "        # 原状：异常从这里冒到顶 -> parse_and_output_results() 不执行 ->\n"
    "        #       designed_sequence 全为 None（实测 29/29）。见 env/patch_desirna.py\n"
    "        try:\n"
    "            seqence_score_list, stats = remc.mutate_sequence_re("
    "seqence_score_list, nt_list, stats, sim_options, input_file)\n"
    "            seqence_score_list, stats = remc.replica_exchange("
    "seqence_score_list, stats, sim_options)\n"
    "        except BaseException as _rna_budget_exc:\n"
    "            # 按**类名**判，这样这棵树不需要 import harness 的任何模块。\n"
    "            if type(_rna_budget_exc).__name__ != 'FoldBudgetExceeded':\n"
    "                raise\n"
    "            print('[RNA harness #9] 折叠预算用尽，跳出主循环，走正常输出路径',\n"
    "                  flush=True)\n"
    "            break")

PATCHES = {
    "p11": {"file": "DesiRNA.py", "anchor": P11_ANCHOR, "replace": P11_REPLACE,
            "verify": "% 1 == 0", "desc": "解出判定每轮都查（% 10 -> % 1）"},
    "p9out": {"file": "DesiRNA.py", "anchor": P9_ANCHOR, "replace": P9_REPLACE,
              "verify": "[RNA harness #9]",
              "desc": "预算闸 break 出主循环，保留收尾输出"},
}


def check(src: str, names: list[str]) -> int:
    rc = 0
    for name in names:
        p = PATCHES[name]
        f = os.path.join(src, p["file"])
        if not os.path.isfile(f):
            print(f"❌ 找不到 {f}")
            return 2
        txt = open(f, encoding="utf-8").read()
        n = txt.count(p["anchor"])
        first = p["anchor"].splitlines()[0].strip()
        print(f"{name:<6} 锚点 {first!r}... 出现 {n} 次", end="  ")
        if n == 1:
            print("✅")
        else:
            print("❌ 不是恰好一次 —— 上游可能改过，不要盲改")
            rc = 1
    return rc


def apply(src: str, dst: str, names: list[str]) -> int:
    if check(src, names) != 0:
        return 1
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    # 整树复制，保留 utils/ 与参数文件；__pycache__ 不要（可能是另一套源码编出来的）
    shutil.copytree(src, dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    for name in names:
        p = PATCHES[name]
        f = os.path.join(dst, p["file"])
        old = open(f, encoding="utf-8").read()
        new = old.replace(p["anchor"], p["replace"], 1)
        if new == old:
            print(f"❌ {name}: 替换后内容没变")
            return 1
        open(f, "w", encoding="utf-8").write(new)
        print(f"\n--- {name}: {p['desc']} ---")
        for ln in difflib.unified_diff(old.splitlines(), new.splitlines(),
                                       f"原文/{p['file']}", f"补丁/{p['file']}",
                                       lineterm="", n=2):
            if ln.startswith(("+++", "---", "@@", "+", "-")):
                print("  " + ln)
        after = open(f, encoding="utf-8").read()
        if p["anchor"] in after:
            print(f"❌ {name}: 补丁后原锚点仍在")
            return 1
        if p["verify"] not in after:
            print(f"❌ {name}: 补丁后找不到 {p['verify']!r}")
            return 1
    # 语法必须过 —— 这两个补丁都动了缩进结构，编译一遍比事后 debug 便宜
    import py_compile
    for name in {PATCHES[n]["file"] for n in names}:
        try:
            py_compile.compile(os.path.join(dst, name), doraise=True)
        except Exception as e:
            print(f"❌ {name} 语法检查失败: {e}")
            return 1
    # --- 补丁清单落盘 ---------------------------------------------------------
    # 为什么必须有这个文件：run_campaign_v2.py 先前的 `desirna_config` 标签是
    # 「只要给了 --desirna-dir 就加后缀 _p11」，于是 build/desirna_p9out 跑出来的
    # 记录被标成 `budget_resolved_e100_p11` —— 那棵树里**根本没有 p11**。
    # 这种标签错了比没有标签更糟：它会原样进复现附录。所以让补丁树自己带清单，
    # 由 campaign 去读，而不是从「目录是否给了」反推。
    import hashlib
    manifest = {
        "patches": list(names),
        "src": os.path.relpath(os.path.abspath(src), ROOT),
        "files": {},
    }
    for name in names:
        rel = PATCHES[name]["file"]
        h = hashlib.sha256(open(os.path.join(dst, rel), "rb").read()).hexdigest()
        manifest["files"][rel] = h[:16]
    with open(os.path.join(dst, ".rna_patches.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print()
    print(f"✅ 已打补丁 {names} -> {os.path.relpath(dst, ROOT)}（语法检查通过）")
    print(f"   清单: {os.path.relpath(dst, ROOT)}/.rna_patches.json  {manifest['files']}")
    return 0


def manifest_only(dst: str) -> int:
    """给一棵**已经打好**的树补写清单，补丁是否在位靠实测而不是靠参数。

    为什么要这个口子：2026-11-29 之前打的 build/desirna_* 没有清单，而重跑
    patcher 会 rmtree 整棵树 —— 对已经产出 1,000+ 条结果的树做这个动作，
    一旦有作业还在读它就是在制造一个查不清的不一致。所以这里只加文件、不改代码。
    """
    import hashlib
    if not os.path.isdir(dst):
        print(f"❌ 不是目录: {dst}")
        return 2
    present, files = [], {}
    for name, p in PATCHES.items():
        f = os.path.join(dst, p["file"])
        if not os.path.isfile(f):
            print(f"❌ 树里没有 {p['file']}")
            return 2
        txt = open(f, encoding="utf-8").read()
        has_v = p["verify"] in txt
        has_a = p["anchor"] in txt           # 锚点还在 = 这个补丁没打
        print(f"  {name:<6} verify={p['verify']!r:<22} 在位={has_v}  锚点仍在={has_a}")
        if has_v and has_a:
            print(f"  ⚠️ {name}: verify 和锚点同时存在 —— 判不了，手工看一眼")
            return 1
        if has_v:
            present.append(name)
            files[p["file"]] = hashlib.sha256(
                open(f, "rb").read()).hexdigest()[:16]
    with open(os.path.join(dst, ".rna_patches.json"), "w") as fh:
        json.dump({"patches": present, "src": "（事后补写，未记录 src）",
                   "files": files, "detected_by": "verify 串实测"},
                  fh, ensure_ascii=False, indent=2)
    print(f"✅ {os.path.relpath(dst, ROOT)} 实测在位的补丁 = {present}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--dst", default="", help="默认 build/desirna_<补丁名拼接>")
    ap.add_argument("--patches", default="p9out,p11",
                    help="逗号分隔，可选: " + ", ".join(PATCHES))
    ap.add_argument("--check", action="store_true", help="只检查锚点，不复制不改写")
    ap.add_argument("--manifest-only", action="store_true",
                    help="不动代码，只给 --dst 那棵**已有**补丁树补写 .rna_patches.json；"
                         "补丁是否在位由 verify 串**实测**，不听命令行")
    a = ap.parse_args()
    names = [n.strip() for n in a.patches.split(",") if n.strip()]
    unknown = [n for n in names if n not in PATCHES]
    if unknown:
        print(f"未知补丁 {unknown}；可选: {list(PATCHES)}")
        return 2
    if a.check:
        return check(a.src, names)
    dst = a.dst or os.path.join(ROOT, "build", "desirna_" + "_".join(names))
    if a.manifest_only:
        return manifest_only(dst)
    return apply(a.src, dst, names)


if __name__ == "__main__":
    sys.exit(main())
