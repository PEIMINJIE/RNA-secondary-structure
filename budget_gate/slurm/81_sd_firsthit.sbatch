#!/bin/bash
#SBATCH --job-name=rna_sdfh
#SBATCH --output=/path/to/RNA/logs/81_sd_firsthit_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --exclude=c0706a-s23

# baseline_fix_spec #8 的验证跑：用插桩版（#6）跑两道短题，保留每步候选，
# 再用 harness/sd_firsthit.py 按 ViennaRNA 判据定位首次命中步、算折叠成本。
#
# 这里同时验证一个设计决定：**#7 的预算闸不做了。** 实测（53307873）每步固定折
# 2,501 次，闸放步边界时 B=10,000 超额 25%；塞进采样循环会污染该步梯度。
# 改成和 LM #17 一样的事后读表：保留轨迹，对任意 B 取「总折叠 ≤ B 的最后一步」。
# 这个作业要证明这条路真的能跑通，并给出 best_k 的成本/收益。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
SD=$ROOT/third_party/samplingdesign
cd "$SD" || exit 1

STEPS=${STEPS:-30}
SEED=${SEED:-1}
BEST_K=${BEST_K:-10}

echo "host=$(hostname)  steps=$STEPS  seed=$SEED  best_k=$BEST_K"
[ -x bin/main_cnt ] || { echo "❌ 没有 bin/main_cnt，先跑 slurm/80_sd_foldcount.sbatch"; exit 1; }
echo

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval >/dev/null 2>&1 || exit 2

mapfile -t TARGETS < <(python3 -I - <<'PY'
import json, os, sys
os.chdir("/path/to/RNA")
sys.path.insert(0, "/path/to/RNA/harness")
from run_campaign_v2 import BENCHES
rows = [json.loads(l) for l in open(BENCHES["taneda29"]) if l.strip()]
rows.sort(key=lambda r: r["length"])
for r in rows[:2]:
    print(f"{r['id']}\t{r['length']}\t{r['target_structure']}")
PY
)
[ ${#TARGETS[@]} -eq 2 ] || { echo "❌ 没取到题"; exit 3; }

mkdir -p "$ROOT/results/sd_firsthit"

for t in "${TARGETS[@]}"; do
    PID=$(echo "$t" | cut -f1); L=$(echo "$t" | cut -f2); TGT=$(echo "$t" | cut -f3)
    echo "=============================================================="
    echo "题 $PID  L=$L  （$STEPS 步，best_k=$BEST_K）"
    echo "=============================================================="
    OUT="$ROOT/results/sd_firsthit/sd_p${PID}_s${SEED}_k${BEST_K}.stdout"
    T0=$(date +%s)
    SD_EXE=bin/main_cnt python3 -u ./main --step "$STEPS" --num_threads 1 \
        --seed "$SEED" --best_k "$BEST_K" <<<"$TGT" > "$OUT" 2>&1
    W=$(( $(date +%s) - T0 ))
    echo "[timing] 搜索 ${W}s  ($(awk "BEGIN{printf \"%.2f\", $W/$STEPS}") s/步)"
    echo "  最终: $(command grep -m1 'Best Design:' "$OUT" | sed 's/^ *//')"
    echo "  末步计数: $(command grep '^CNT: step=' "$OUT" | tail -1)"
    echo

    T0=$(date +%s)
    python -u -I "$ROOT/harness/sd_firsthit.py" --stdout "$OUT" --target "$TGT" \
        --budgets 2501,10000,25010,100000 \
        --out "$ROOT/results/sd_firsthit/sd_p${PID}_s${SEED}_k${BEST_K}.json"
    rc=$?
    echo "[timing] 首次命中分析 $(( $(date +%s) - T0 ))s  rc=$rc"
    echo
done

echo "end=$(date)"
