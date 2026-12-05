#!/usr/bin/env python3
"""跑一条真实轨迹，把完整对话历史打出来（含 special token）。

不是构造的例子 —— 真的让 Qwen3.5-2B 在工具环境里解一道题，把它说的每个字
（包括 <|im_start|> / <think> / <tool_call> 这些 special token）原样打印。

用法:
  python show_dialog.py                         # 干净池里随便一条，scaffold=none
  python show_dialog.py --scaffold pairs        # 换脚手架档位
  python show_dialog.py --target-id 2299 --max-turns 4
  python show_dialog.py --n 3                   # 同一靶标采 3 条，看方差

⚠️ 要独占 GPU（HF transformers 全量加载，约 5 GiB）。训练在跑的时候别跑这个。
"""

from __future__ import annotations

import argparse
import json
import os
import pprint
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rna_tools as T          # noqa: E402
import rnaenv                  # noqa: E402

BAR = "=" * 108


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(HERE, "../data/rl_pool_rfam_hard/train.jsonl"))
    ap.add_argument("--model", default="/root/models/Qwen3.5-2B")
    ap.add_argument("--target-id", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=120, help="挑一条不超过这个长度的靶标，便于阅读")
    ap.add_argument("--scaffold", default="none", choices=["none", "pairs", "seed"])
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=1, help="同一靶标采几条")
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()

    rnaenv.pin_env()
    rows = [json.loads(line) for line in open(a.pool) if line.strip()]
    if a.target_id is not None:
        rec = next(r for r in rows if r["id"] == a.target_id)
    else:
        rec = next(r for r in rows if r["length"] <= a.max_len)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import agent_loop as AL

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    print(BAR)
    print(f"靶标 id={rec['id']}  {rec['rfam_acc']} {rec['rfam_id']}  "
          f"{rec['length']} nt  {rec['n_pairs']} 对   scaffold={a.scaffold}")
    print(BAR)
    print(f"靶标结构:\n{rec['target_structure']}")
    print(f"\n天然序列（答案之一，模型看不到）:\n{rec['oracle_seq']}")
    print(f"脚手架序列（scaffold=none 时模型也看不到）:\n{T.seed_sequence(rec['target_structure'])}")

    eps = AL.rollout(model, tok, [rec["target_structure"]], n_per_target=a.n,
                     max_turns=a.max_turns, budget=a.budget,
                     max_new_tokens=a.max_new_tokens, temperature=a.temperature,
                     do_sample=not a.greedy, batch_size=a.n, scaffold=a.scaffold,
                     metas=[{"id": rec["id"]}], log=lambda *x: None)

    for k, e in enumerate(eps):
        print("\n\n" + "#" * 108)
        print(f"# 轨迹 {k+1}/{len(eps)}   停止原因={e.stop}   轮数={len(e.turns)}   "
              f"策略花掉的折叠={e.sess.charged:.3f}/{a.budget}")
        print("#" * 108)

        print("\n--- (1) messages 列表（pprint，role/content 结构）" + "-" * 50)
        pprint.pprint(e.messages, width=104, sort_dicts=False)

        print("\n--- (2) 逐轮统计 " + "-" * 72)
        pprint.pprint(e.turns, width=104, sort_dicts=False)

        print("\n--- (3) 完整对话，含 special token（模型逐 token 看到/写出的全部内容）" + "-" * 20)
        print("    这是把 e.ids 直接 decode 回来的，不是重新渲染 —— 与训练时喂的 token 完全一致")
        print("-" * 108)
        ids = e.input_ids(tok)
        print(tok.decode(ids, skip_special_tokens=False))
        print("-" * 108)
        n_loss = sum(e.mask)
        print(f"    总 token {len(ids)} | 模型生成的（算 loss 的）{n_loss} | "
              f"prompt + 工具返回 {len(ids) - n_loss}")
        print(f"    模板逐 token 比对（每轮）: {e.tmpl_ok}")

        print("\n--- (4) 结果 " + "-" * 76)
        import RNA
        md = rnaenv.model_details()
        final = e.first_seq
        for m in reversed(e.messages):
            if m["role"] == "assistant":
                s = T.parse_final_seq(m["content"], len(e.target))
                if s:
                    final = s
                    break
        if final:
            fc = RNA.fold_compound(final, md)
            st, emfe = fc.mfe()
            hit = abs(fc.eval_structure(e.target) - emfe) < 1e-6
            fc2 = RNA.fold_compound(final, md)
            fc2.pf()
            p = fc2.pr_structure(e.target)
            print(f"    最终候选: {final}")
            print(f"    它折出来: {st}")
            print(f"    靶标    : {e.target}")
            print(f"    bpd={RNA.bp_distance(st, e.target)}  MFE={emfe:+.2f}  "
                  f"命中靶标={'是 ✅' if hit else '否'}  p(靶标|序列)={p:.4g}")
            leg = T.legality(e.target, final)
            print(f"    合法性: {leg}")
        else:
            print("    ❌ 整条轨迹没有给出任何长度正确的候选序列（n_idle = 全部轮次）")
        print(f"    turn-0 候选: {e.first_seq or '无'}")
        print(f"    第一次命中的轮号: {e.solved_at if e.solved_at is not None else '未命中'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
