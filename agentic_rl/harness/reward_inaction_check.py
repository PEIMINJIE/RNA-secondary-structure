"""reward 的**第二个**退化最优：不作为。

142（scaffold=pairs）实测：charged=0.00、malformed→0、R 贴着 0、给出候选 4/24。
怀疑策略学会了「什么都不交」。这里把四种形态的 R 算死，不靠推断：

  A 一轮都不给候选（也不调工具）
  B 给一条**长度不对**的序列并喂给工具（失败的尝试）
  C 给一条合法但很差的序列（p≈1e-19）
  D 给一条合法且较好的序列

若 A ≥ B 且 A ≥ 0，则「不作为」是局部最优，策略必然收敛到它。
"""
import math, sys, types
sys.path.insert(0, "harness")
import rnaenv, rna_tools as T, rl_drgrpo as R
rnaenv.pin_env()
md = rnaenv.model_details(); md.compute_bpp = 1

target = "(((((.....))..((.........)))))"
bad_len = "ACGU"                                    # 长度不对
poor    = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"          # 合法字符、长度对、p 极低
good    = "GGCGCUAAAUGCAACGGAAAAAAAACGGCC"          # 能折成靶标

class E:
    def __init__(self, turns, charged=0.0, malformed=0, solved_at=None):
        self.target = target; self.seed = None       # pairs 条件：没有脚手架序列
        self.turns = turns; self.solved_at = solved_at; self.truncated = False
        self.sess = types.SimpleNamespace(charged=charged, n_malformed=malformed)

def mk(idle):
    return types.SimpleNamespace(baseline_potential="seed", logp_weight=1.0,
                                 ned_scale=10.0, alpha_mfe=2.0, lam=0.02,
                                 beta=0.5, overlong_pen=1.0, idle_cost=idle)
args = mk(0.0)          # 先复现塌缩时的口径

cases = [
  ("A 一轮都不给候选、不调工具",
   E([{"_calls": [], "final_seq": None}], charged=0.0, malformed=0)),
  ("B 长度不对的序列喂给工具（失败尝试）",
   E([{"_calls": [("fold", {"sequence": bad_len})], "final_seq": None}],
     charged=0.0, malformed=1)),
  ("C 合法但很差的序列（poly-A）",
   E([{"_calls": [], "final_seq": poor}], charged=0.0, malformed=0)),
  ("D 合法且能解的序列",
   E([{"_calls": [], "final_seq": good}], charged=1.0, malformed=0, solved_at=0)),
]
print(f"{'形态':<40}{'R':>10}")
vals = {}
for name, e in cases:
    R._SEED_POT.clear()
    r = R.episode_reward(e, args, md, {"reward_folds": 0})
    vals[name[0]] = r["R"]
    print(f"{name:<40}{r['R']:>+10.3f}")
print()
print(f"A（不作为）= {vals['A']:+.3f}   B（失败尝试）= {vals['B']:+.3f}   "
      f"C（很差但合法）= {vals['C']:+.3f}")
bad = []
if vals['A'] < vals['B']:
    print("→ 不作为**劣于**失败尝试，不是退化最优")
else:
    bad.append(f"不作为（{vals['A']:+.3f}）≥ 失败尝试（{vals['B']:+.3f}）→ **不作为是局部最优**")
if vals['C'] <= vals['A']:
    bad.append(f"合法但很差（{vals['C']:+.3f}）≤ 不作为（{vals['A']:+.3f}）→ 连「写出合法序列」都不被奖励")
for b in bad: print("🚨", b)
print()
print("=" * 52)
print("加上 --idle-cost 0.25 之后（修法）：")
print(f"{'形态':<40}{'R':>10}")
v2 = {}
for name, e in cases:
    R._SEED_POT.clear()
    r = R.episode_reward(e, mk(0.25), md, {"reward_folds": 0})
    v2[name[0]] = r["R"]
    print(f"{name:<40}{r['R']:>+10.3f}")
print()
ok = []
ok.append(("不作为严格劣于「写对但很差」", v2['A'] < v2['C']))
ok.append(("不作为劣于或等于失败尝试仍可接受（失败尝试本身也该被罚）", True))
ok.append(("能解的那条仍是最高分", v2['D'] == max(v2.values())))
for n_, okk in ok:
    print(("  ✅ " if okk else "  ❌ ") + n_)
print("\n读法：idle_cost 要小于单次非法惩罚 β=0.5，否则「宁可写错也不空转」"
      "会反过来鼓励乱写。0.25 落在 (0, 0.5) 内。")
