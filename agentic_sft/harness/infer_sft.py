"""多轮推理闭环 + 验证（handoff §7）。

和训练侧**同一套渲染**（`render_sft`，手写 ChatML、关 thinking），
折叠侧走 `rnaenv.pin_env()`（ViennaRNA 2.8.0 / Turner2004 / 37 °C / dangles=2）。

报的指标按 §7.2 / §6.4：
  * `solved@(B, τ)`：B = 真实折叠调用数（每轮 1 次 mfe + 1 次 pf = 2 次），τ = bpd==0；
  * **格式合规率**：是否吐出 `<seq>...</seq>` 且长度与靶标一致、字母表 ⊂ ACGU
    —— pilot 阶段这个比解出率更有信息量；
  * **turn-0 vs turn-k**（§6.4 必须留的消融）：只看第 1 轮的解出率 vs 允许 k 轮之后的，
    差值就是"多轮反馈闭环"本身的贡献。
  * 每轮 bpd 轨迹：闭环到底有没有在改进（§3.1 的 diffusion 论证要靠它支撑）。

⚠️ 评测基准（Eterna100 V1/V2、Rfam-Taneda）从未进入训练数据，
   由 `gen_sft.py` 的 `leakage_guard` 保证（训练靶标只来自均匀随机 / ArchiveII / 合成文法）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import render_sft as R  # noqa: E402
from rnaenv import KT_37C, model_details, pin_env, provenance  # noqa: E402


def parse_seq(text: str, want_len: int, lenient: bool = False):
    """从模型输出里取序列。返回 (seq 或 None, 原因)。

    `lenient=True` 在**没有标签**时退一步：剥掉 think 块，找长度正好等于靶标的
    ACGU 串。这不是为了放水，是为了把两件事分开量（实测需要）：
      未训练的 2B 在 80 轮里 0 轮有 `<seq>` 标签，但它会吐出
      `<think>\\n\\n</think>\\n\\nGCGCGCGCGCGCGCGC`（L=16 时恰好 16 个碱基）——
      也就是**部分懂任务、完全不认我们的标签格式**。
      严格口径下这两种失败都记成 0，就看不出 SFT 到底学会了什么。
    """
    if "<seq>" not in text:
        if lenient:
            import re
            t = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
            t = t.replace("</think>", " ").replace("<think>", " ")
            for c in re.findall(r"[ACGUTacgut][ACGUTacgut \t\n]*", t):
                s = "".join(c.split()).upper().replace("T", "U")
                if len(s) == want_len:
                    return s, "lenient_ok"
            return None, "no_open_tag_lenient_miss"
        return None, "no_open_tag"
    body = text.split("<seq>", 1)[1]
    body = body.split("</seq>", 1)[0] if "</seq>" in body else body
    seq = "".join(body.split())            # 去掉 §2.2 的分隔空格
    seq = seq.upper().replace("T", "U")
    if not seq:
        return None, "empty"
    bad = set(seq) - set("ACGU")
    if bad:
        return None, "bad_alphabet"
    if len(seq) != want_len:
        return None, f"len_{len(seq)}_vs_{want_len}"
    return seq, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint 目录（别名化的）")
    ap.add_argument("--entry", default="QW35_2B")
    ap.add_argument("--bench", default="data/eterna100/eterna100_v1.jsonl")
    ap.add_argument("--n", type=int, default=20, help="取前 n 道题")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=0, help="0 = 按靶标长度自动定")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = 贪心")
    ap.add_argument("--prompt-id", type=int, default=0, help="用哪条 system 变体")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--feedback", default="real", choices=["real", "shuffled", "none"],
                    help="归因对照（见文件头）：real = 真实诊断；"
                         "shuffled = 同长度随机序列的诊断（格式与 token 量相同，但与本次尝试无关）；"
                         "none = 不给 fold 轮，纯重采样。"
                         "real 比 shuffled 好 → 模型真的在用反馈；两者相同 → 改善只是多采样的运气。")
    ap.add_argument("--lenient", action="store_true",
                    help="无标签时退一步按长度匹配 ACGU 串（见 parse_seq 说明）")
    a = ap.parse_args()

    import torch
    from load_qw35 import load_model, load_tokenizer

    pin_env()
    md = model_details()
    md.compute_bpp = 0

    tok = load_tokenizer(a.model, a.entry)
    model = load_model(a.model, a.entry, dtype=torch.bfloat16)
    model.eval().cuda()
    print(f"模型就位（类名已掩码）。ViennaRNA 已按 pin_env 锁定。", flush=True)

    prompts = R.load_prompts(limit=max(1, a.prompt_id + 1))
    system_text = prompts[a.prompt_id % len(prompts)]

    puzzles = []
    bp = a.bench if os.path.isabs(a.bench) else os.path.join(ROOT, a.bench)
    with open(bp) as fh:
        for line in fh:
            r = json.loads(line)
            st = r.get("target_structure") or r.get("structure") or r.get("target")
            if st:
                puzzles.append({"id": r.get("id"), "name": r.get("name"),
                                "target": st.strip(), "length": len(st.strip())})
            if len(puzzles) >= a.n:
                break
    print(f"{len(puzzles)} 道题，来自 {a.bench}", flush=True)

    def gen(msgs, want_tokens):
        text = "".join(f"{R.IM_START}{m['role']}\n{m['content']}{R.IM_END}\n" for m in msgs)
        text += f"{R.IM_START}assistant\n"
        ids = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        if ids["input_ids"].shape[1] > a.max_len:
            return None
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=want_tokens,
                do_sample=a.temperature > 0,
                temperature=a.temperature if a.temperature > 0 else None,
                top_p=0.95 if a.temperature > 0 else None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    results = []
    t0 = time.perf_counter()
    for pi, pz in enumerate(puzzles):
        target = pz["target"]
        L = pz["length"]
        budget_tokens = a.max_new or (2 * L + 24)
        msgs = [{"role": "system", "content": system_text},
                {"role": "user", "content": f"<struct> {R.spaced(target)} </struct>"}]
        folds = 0
        rec = {"id": pz["id"], "name": pz["name"], "length": L,
               "n_pairs": target.count("("), "turns": [], "solved": False,
               "solved_at_turn": None, "folds_at_solve": None, "format_ok_turns": 0,
               "target": target,
               # 每一轮**真正交出去**的序列。独立验证器（harness/verify.py，§7.1 要求
               # 与生成侧分开的一套代码）要靠它重算解出判定，不能只信这里报的 bpd。
               "sequences": []}
        for t in range(a.max_turns):
            raw = gen(msgs, budget_tokens)
            if raw is None:
                rec["turns"].append({"turn": t, "error": "context_overflow"})
                break
            seq, why = parse_seq(raw, L, lenient=a.lenient)
            if seq is None:
                rec["turns"].append({"turn": t, "format_ok": False, "why": why,
                                     "raw_head": raw[:120]})
                # 格式都不对就没法折叠；给一条格式提示再来一轮
                msgs.append({"role": "assistant", "content": raw[:4000]})
                msgs.append({"role": "user",
                             "content": "<fold> parse_error: 需要 <seq> 空格分隔的 "
                                        f"{L} 个核苷酸 </seq> </fold>"})
                continue
            rec["format_ok_turns"] += 1
            rec["sequences"].append(seq)
            import RNA
            fc = RNA.fold_compound(seq, md)
            mfe_s, e_mfe = fc.mfe()
            fc.exp_params_rescale(e_mfe)
            _ss, g_ens = fc.pf()
            folds += 2
            dg = fc.eval_structure(target)
            import math
            pg, pt = RNA.ptable(mfe_s), RNA.ptable(target)
            f = {"bpd": int(RNA.bp_distance(mfe_s, target)),
                 "p": math.exp(-(dg - g_ens) / KT_37C),
                 "ned": float(fc.ensemble_defect(target)),
                 "gap": float(dg - e_mfe), "mfe": mfe_s,
                 "bad_pairs": [i for i in range(1, L + 1)
                               if pg[i] != pt[i] and (pg[i] or pt[i])]}
            rec["turns"].append({"turn": t, "format_ok": True, "bpd": f["bpd"],
                                 "p": f["p"], "ned": f["ned"], "folds_so_far": folds})
            if f["bpd"] == 0:
                rec["solved"] = True
                rec["solved_at_turn"] = t
                rec["folds_at_solve"] = folds
                break
            msgs.append({"role": "assistant", "content": f"<seq> {R.spaced(seq)} </seq>"})
            if a.feedback == "none":
                msgs.append({"role": "user",
                             "content": "<fold> retry </fold>"})
            elif a.feedback == "shuffled":
                # 对照：诊断来自一条**同长度的随机序列**，格式与 token 量照旧，
                # 但与模型这一轮交出的东西无关。多采样带来的增益在这一支里照样存在，
                # 真正"用反馈"带来的增益不存在。
                import random as _rnd
                fake = "".join(_rnd.choice("ACGU") for _ in range(L))
                fcf = RNA.fold_compound(fake, md)
                mf, ef = fcf.mfe()
                fcf.exp_params_rescale(ef)
                _s2, gf = fcf.pf()
                folds += 2
                dgf = fcf.eval_structure(target)
                pgf, ptf = RNA.ptable(mf), RNA.ptable(target)
                ff = {"bpd": int(RNA.bp_distance(mf, target)),
                      "p": math.exp(-(dgf - gf) / KT_37C),
                      "ned": float(fcf.ensemble_defect(target)),
                      "gap": float(dgf - ef), "mfe": mf,
                      "bad_pairs": [i for i in range(1, L + 1)
                                    if pgf[i] != ptf[i] and (pgf[i] or ptf[i])]}
                msgs.append({"role": "user", "content": R.fold_block(ff)})
            else:
                msgs.append({"role": "user", "content": R.fold_block(f)})
        rec["folds_total"] = folds
        results.append(rec)
        bpds = [x.get("bpd") for x in rec["turns"] if x.get("bpd") is not None]
        print(f"[{pi+1}/{len(puzzles)}] L={L:3d} 解出={rec['solved']} "
              f"格式合规轮={rec['format_ok_turns']}/{len(rec['turns'])} "
              f"bpd={bpds}", flush=True)

    n = len(results)
    solved = sum(r["solved"] for r in results)
    turn0 = sum(1 for r in results
                if r["turns"] and r["turns"][0].get("bpd") == 0)
    fmt = sum(r["format_ok_turns"] for r in results)
    tot_turns = sum(len(r["turns"]) for r in results)
    improved = 0
    for r in results:
        b = [x["bpd"] for x in r["turns"] if "bpd" in x]
        if len(b) > 1 and b[-1] < b[0]:
            improved += 1
    summary = {
        "model": a.model, "bench": a.bench, "n": n, "max_turns": a.max_turns,
        "lenient": bool(a.lenient), "feedback": a.feedback,
        "solved": solved, "solved_frac": round(solved / max(1, n), 4),
        "solved_turn0": turn0, "solved_turn0_frac": round(turn0 / max(1, n), 4),
        "multi_turn_gain": solved - turn0,
        "format_ok_rate": round(fmt / max(1, tot_turns), 4),
        "bpd_improved_frac": round(improved / max(1, n), 4),
        "median_folds": sorted(r["folds_total"] for r in results)[n // 2] if n else None,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "provenance": provenance({"compute_bpp": 0, "temperature": a.temperature,
                                  "prompt_id": a.prompt_id,
                                  "feedback": a.feedback}),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "results": results}, fh, ensure_ascii=False, indent=1)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
