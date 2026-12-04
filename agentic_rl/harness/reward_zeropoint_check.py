"""新 reward 零点的三点验算 —— 不碰 GPU、不加载模型。

要验的三种 episode 形态（都在 scaffold=seed 下）：
  A. 第一轮就把脚手架原样当最终答案     → 新口径 R 应 ≈ 0（旧口径 ≈ +29）
  B. 第一轮只调免费的 pair_table，再交脚手架 → R 也应 ≈ 0，**不能**是大负数
     （这正是 2026-12-04 修掉的那个 bug）
  C. 交一条比脚手架更好的序列           → R 应 > 0
"""
import math, os, sys, types
sys.path.insert(0, "harness")
import rnaenv, rna_tools as T, rl_drgrpo as R
rnaenv.pin_env()
md = rnaenv.model_details(); md.compute_bpp = 1

target = "(((((.....))..((.........)))))"
seed = T.seed_sequence(target)
better = "GGCGCUAAAUGCAACGGAAAAAAAACGGCC"      # 已知能折成该靶标

class E:  # 最小的假 Episode，只带 reward 要读的字段
    def __init__(self, turns, solved_at=None):
        self.target = target; self.seed = seed
        self.turns = turns; self.solved_at = solved_at
        self.truncated = False
        self.sess = types.SimpleNamespace(charged=0.0, n_malformed=0)

def mk_args(bp):
    return types.SimpleNamespace(baseline_potential=bp, logp_weight=1.0,
                                 ned_scale=10.0, alpha_mfe=2.0, lam=0.02,
                                 beta=0.5, overlong_pen=1.0)

cases = {
  "A 直接交脚手架":        [{"_calls": [], "final_seq": seed}],
  "B 先免费诊断再交脚手架": [{"_calls": [("pair_table", {"structure": target})], "final_seq": None},
                             {"_calls": [], "final_seq": seed}],
  "C 交更好的序列":        [{"_calls": [], "final_seq": better}],
}
print(f"靶标 L={len(target)}；脚手架 p={math.exp(R._seed_potential(target, seed, md, {'reward_folds':0})[0]):.3e}\n")
print(f"{'形态':<26}{'旧口径 pmin':>14}{'新口径 seed':>14}")
for name, turns in cases.items():
    row = []
    for bp in ("pmin", "seed"):
        R._SEED_POT.clear()
        e = E(list(turns), solved_at=(0 if name.startswith("C") else None))
        r = R.episode_reward(e, mk_args(bp), md, {"reward_folds": 0})
        row.append(r["R"])
    print(f"{name:<26}{row[0]:>+14.3f}{row[1]:>+14.3f}")
print()
R._SEED_POT.clear()
eA = E([{"_calls": [], "final_seq": seed}])
rA = R.episode_reward(eA, mk_args("seed"), md, {"reward_folds": 0})
R._SEED_POT.clear()
eB = E([{"_calls": [("pair_table", {"structure": target})], "final_seq": None},
        {"_calls": [], "final_seq": seed}])
rB = R.episode_reward(eB, mk_args("seed"), md, {"reward_folds": 0})
R._SEED_POT.clear()
eC = E([{"_calls": [], "final_seq": better}], solved_at=0)
rC = R.episode_reward(eC, mk_args("seed"), md, {"reward_folds": 0})
bad = []
if abs(rA["R"]) > 1e-6: bad.append(f"A 新口径应为 0，实为 {rA['R']:+.3f}")
if abs(rB["R"]) > 1e-6: bad.append(f"B 新口径应为 0（免费诊断不该被惩罚），实为 {rB['R']:+.3f}")
if rC["R"] <= 0:        bad.append(f"C 新口径应 > 0，实为 {rC['R']:+.3f}")
for b in bad: print("❌", b)
print("✅ 新零点三点验算通过：抄=0、免费诊断不罚、改进>0" if not bad else "❌ 有不通过项")
sys.exit(3 if bad else 0)
