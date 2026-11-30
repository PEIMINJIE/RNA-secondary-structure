"""handoff §8 ① + §2.2：验证空格分隔方案在目标 tokenizer 下成立。

这一条是**全部数据格式的闸**：如果空格分隔下每个位置不是独立一个 token，
序列位置 i ↔ 结构位置 i 的平凡对齐就没了，约束解码也没法做，
退路是 §2.2 说的用 `|` 当分隔符。所以必须在生成 1000 万条之前定下来。

⚠️ 不打印 tokenizer 真实类名（会进 slurm 日志）。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_qw35 import load_tokenizer  # noqa: E402

NUC = "ACGU"
DB = "()."


def one_token_per_symbol(tok, symbols: str, sep: str, n: int = 40):
    """把 n 个符号用 sep 连起来 encode，检查 token 数是否正好 n。"""
    import random
    rng = random.Random(0)
    s = sep.join(rng.choice(symbols) for _ in range(n))
    ids = tok(s, add_special_tokens=False)["input_ids"]
    pieces = [tok.decode([i]) for i in ids]
    return len(ids), n, s, pieces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="models/QW3.5-2B")
    ap.add_argument("--entry", default="QW35_2B")
    a = ap.parse_args()

    tok = load_tokenizer(a.path, a.entry)
    print(f"tokenizer 就绪（类名已掩码，{len(type(tok).__name__)} 字符），vocab={len(tok)}")
    print()

    verdict = {}

    # ---- 1. 单符号是否各占一个 token（带前导空格）----
    print("=== 1. 每个符号是否正好一个 token ===")
    for name, symbols in (("核苷酸 ACGU", NUC), ("点括号 ().", DB)):
        for sep_name, sep in (("空格", " "), ("竖线", "|"), ("无分隔", "")):
            got, want, s, pieces = one_token_per_symbol(tok, symbols, sep)
            ok = (got == want)
            # 无分隔那一行本来就会合并，是对照组
            mark = "✅" if ok else ("（对照组，预期会合并）" if sep == "" else "❌")
            print(f"   {name:10s} {sep_name:6s}: {got:3d} token / {want} 个符号  {mark}")
            verdict[f"{name}|{sep_name}"] = (got, want)
            if not ok and sep == " ":
                print(f"      前 12 个 piece: {pieces[:12]!r}")

    # ---- 2. 单个带前导空格的符号，id 是否稳定且互不相同 ----
    print()
    print("=== 2. 约束解码需要的：' A' ' C' ' G' ' U' 各自是单 token 且 id 互异 ===")
    ids = {}
    for c in NUC:
        t = tok(" " + c, add_special_tokens=False)["input_ids"]
        ids[c] = t
        print(f"   ' {c}' -> {len(t)} token, id={t}")
    uniq = len({tuple(v) for v in ids.values()})
    single = all(len(v) == 1 for v in ids.values())
    print(f"   全部单 token: {single}    4 个 id 互异: {uniq == 4}")
    verdict["constrained_decoding_ok"] = bool(single and uniq == 4)

    print()
    print("=== 2b. 点括号同样检查（结构侧） ===")
    for c in DB:
        t = tok(" " + c, add_special_tokens=False)["input_ids"]
        print(f"   ' {c!r}' -> {len(t)} token, id={t}")

    # ---- 3. 往返一致 ----
    print()
    print("=== 3. 往返一致（decode(encode(x)) == x） ===")
    import random
    rng = random.Random(1)
    seq = " ".join(rng.choice(NUC) for _ in range(60))
    st = " ".join(rng.choice(DB) for _ in range(60))
    for name, s in (("序列", seq), ("结构", st)):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        back = tok.decode(ids)
        print(f"   {name}: {len(ids)} token, 往返{'一致 ✅' if back == s else '不一致 ❌'}")
        if back != s:
            print(f"      原: {s[:60]!r}")
            print(f"      回: {back[:60]!r}")

    # ---- 4. §2.4 的 token 账（L=60、4 轮）----
    print()
    print("=== 4. §2.4 的 token 账核对（L=60，4 轮）===")
    L = 60
    struct = " ".join(rng.choice(DB) for _ in range(L))
    sq = " ".join(rng.choice(NUC) for _ in range(L))
    fold_block = (f"<fold> bpd=12 p=2.69e-06 ned=0.319 gap=3.10\n got {struct}\n"
                  f" bad_pairs 4,5,6,7,8,20,22,23,24,25 </fold>")
    n_struct = len(tok(f"<struct> {struct} </struct>", add_special_tokens=False)["input_ids"])
    n_seq = len(tok(f"<seq> {sq} </seq>", add_special_tokens=False)["input_ids"])
    n_fold = len(tok(fold_block, add_special_tokens=False)["input_ids"])
    total = n_struct + 4 * n_seq + 4 * n_fold
    print(f"   <struct> 块 {n_struct:5d}（handoff 估 60）")
    print(f"   <seq>   块 {n_seq:5d} × 4 = {4*n_seq:5d}（handoff 估 240，这部分算 loss）")
    print(f"   <fold>  块 {n_fold:5d} × 4 = {4*n_fold:5d}（handoff 估 360）")
    print(f"   合计      {total:5d}（handoff 估 660）  loss 占比 {100*4*n_seq/total:.0f}%"
          f"（handoff 说 36%）")

    # L=400、6 轮的上限
    L4 = 400
    s4 = " ".join(rng.choice(DB) for _ in range(L4))
    q4 = " ".join(rng.choice(NUC) for _ in range(L4))
    f4 = f"<fold> bpd=12 p=2.69e-06 ned=0.319 gap=3.10\n got {s4}\n bad_pairs " + \
         ",".join(str(i) for i in range(1, 60)) + " </fold>"
    n4 = (len(tok(f"<struct> {s4} </struct>", add_special_tokens=False)["input_ids"])
          + 6 * len(tok(f"<seq> {q4} </seq>", add_special_tokens=False)["input_ids"])
          + 6 * len(tok(f4, add_special_tokens=False)["input_ids"]))
    print(f"   L=400、6 轮最长样本: {n4} token（handoff 估 L=400/4 轮 ≈ 5,300；"
          f"§6.5 ② 估 6 轮 ≈ 5,400）")

    # ---- 5. 标签是否被拆散（<struct> 这类必须逐字节一致）----
    print()
    print("=== 5. 标签 token 化（§4 要求逐字节一致，不扩词表）===")
    for tag in ("<struct>", "</struct>", "<seq>", "</seq>", "<fold>", "</fold>", "<pred_g>"):
        t = tok(tag, add_special_tokens=False)["input_ids"]
        back = tok.decode(t)
        print(f"   {tag:11s} -> {len(t)} token, 往返{'一致' if back == tag else '不一致 ❌'}")

    # ---- 6. chat template ----
    print()
    print("=== 6. chat template ===")
    has = getattr(tok, "chat_template", None) is not None
    print(f"   有 chat_template: {has}")
    if has:
        msgs = [{"role": "system", "content": "SYS"},
                {"role": "user", "content": "<struct> . . ( ) </struct>"},
                {"role": "assistant", "content": "<seq> G C G C </seq>"}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False)
            print(f"   渲染长度 {len(txt)} 字符；前 200 字符:")
            print("   " + repr(txt[:200]))
            # assistant 段能不能定位（loss mask 要用）
            print(f"   能定位 assistant 段: {'<seq> G C G C </seq>' in txt}")
        except Exception as e:
            print(f"   ❌ 渲染失败: {type(e).__name__}: {e}")

    # ---- 结论 ----
    print()
    print("=" * 70)
    sp_nuc = verdict.get("核苷酸 ACGU|空格")
    sp_db = verdict.get("点括号 ().|空格")
    ok = sp_nuc and sp_db and sp_nuc[0] == sp_nuc[1] and sp_db[0] == sp_db[1]
    print(f"结论：空格分隔方案 {'成立 ✅ —— 按 §2.2 走，不改词表' if ok else '不成立 ❌ —— 退路用 | 分隔（§2.2）'}")
    print(f"      约束解码前提（4 个核苷酸各单 token 且 id 互异）: "
          f"{'成立 ✅' if verdict['constrained_decoding_ok'] else '不成立 ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
