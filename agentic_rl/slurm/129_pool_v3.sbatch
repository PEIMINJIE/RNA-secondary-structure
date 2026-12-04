#!/bin/bash
# 重建 RL 靶标池（v2）—— 两处改动都由实测逼出来（作业 54162926）：
#
#   1. **丢掉平凡构造就能解的靶标。** seed 在 uniform_random 上命中 55.8%、
#      在 synthetic_grammar 上只有 6.8%，而在 Eterna100 V1/V2 上是 13%。
#      不过滤的话训练池里大半题是白送的 —— RL 学不到东西（组内全对，
#      DAPO 的 Dynamic Sampling 照样把它们丢掉，只是方向反了），
#      而且在这个池上报的分数会高估真实能力。
#
#   2. **把来源配比倒过来**：grammar 从 0.3 提到 0.65。
#      handoff §3.2 给的是 70% uniform_random（理由是「实测最接近真实靶标」），
#      但按「能不能被平凡构造解掉」这个和训练直接相关的指标，
#      uniform_random 是最容易的那一类，synthetic_grammar 反而比 Eterna100 还难。
#      两个指标指向相反方向，这里按后者配，并在报告里写明与 §3.2 的分歧。
#
# 过滤要花折叠（每条候选 1 次 mfe），所以给 16 核、1 小时。
#SBATCH --job-name=rna_pool3
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/129_pool3_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
EVAL=/path/to/.conda/envs/rnad_eval/bin/python

"$EVAL" -I harness/make_rl_pool.py --n 3000 --n-dev 192 --seed 20261204 \
        --grammar-frac 0.65 --drop-seed-solvable --out-dir data/rl_pool_v3
rc1=$?
echo "rc_pool=$rc1"

echo
echo "########## 新池子上 seed 的命中率（应该接近 0）##########"
"$EVAL" -I - <<'PY'
import sys, json
sys.path.insert(0, "harness")
import rna_tools as T, rnaenv, verify
rnaenv.pin_env()
for split in ("train", "dev"):
    rows = [json.loads(l) for l in open(f"data/rl_pool_v3/{split}.jsonl")][:400]
    hit = 0; pg = 0
    by = {}
    for r in rows:
        t = r["target_structure"]
        try:
            v = verify.verify_one(t, T.seed_sequence(t), want_umfe=False)
        except verify.PGreaterThanOne:
            pg += 1; continue
        hit += bool(v["mfe_hit"])
        d = by.setdefault(r["source"], [0, 0]); d[0] += bool(v["mfe_hit"]); d[1] += 1
    print(f"  {split:>5}（前 {len(rows)} 条）: seed 命中 {hit}/{len(rows)}"
          f"  p>1 {pg} 道  按来源 " +
          "，".join(f"{k} {a}/{b}" for k, (a, b) in sorted(by.items())))
PY
echo "rc_check=$?"
echo "DONE_MARKER_128 end=$(date)"
