#!/bin/bash
# 把「加一行 RNA.init_rand(seed) 让 RNAinverse 逐字节可复现」在**权威批的真实
# 代码路径 + 真实预算**上坐实。此前只有一个 24 nt 玩具靶标的证据，而这条建议
# 已经写进交付 README §2.2。
#
# 🚨 作业 54126606（上一版）全崩，两个坑都记在这里：
#   1. env 用了 rnad_lm（ViennaRNA 2.7.0），而 rnaenv.pin_env() 钉 2.8.0。
#      权威批用的是 **rnad_eval**，且把 RNA_ALLOW_VERSION 设成该 env 自己报的
#      版本（生成侧放开版本，见 slurm/topk_worker.sh:51）。
#   2. 入口用了 harness/run_rnainverse.py 的 main()。权威批走的是
#      run_campaign_v2.py --method rnainverse，它直接调 solve_one_bounded()，
#      main() 不跑 → --init-rand 这个开关是空操作。改用环境变量
#      RNAINV_INIT_RAND 触发，两条路径都认。
#
# 四个 arm，串行跑在**同一个 allocation** 里：
#   A1, A2  RNAINV_INIT_RAND=20261204  两次独立启动 → 期望逐字节相同
#   B1, B2  不设（权威批口径）          两次独立启动 → 期望大多不同（阴性对照）
# 没有 B 组这个对照，A 组相同也可能只是「这些题答案唯一」。
#
#SBATCH --job-name=rna_initrand2
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/96_initrand2_%j.out

set -uo pipefail
cd /path/to/RNA
export TMPDIR=/tmp
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || { echo "❌ rnad_eval 激活失败"; exit 2; }

python -I -m py_compile harness/run_rnainverse.py || { echo "❌ 语法错"; exit 2; }

GEN_V=$(python -c "import RNA;print(RNA.__version__)" 2>/dev/null)
echo "rnad_eval 的 ViennaRNA = $GEN_V"
export RNA_ALLOW_VERSION="$GEN_V"      # 与权威批同口径：生成侧放开版本

D=results/initrand_probe2
mkdir -p "$D"
# 取 V1 里长度 30–80 的最短 10 题。
# 为什么不取"最短的"：V1 最短那几题只有 12–17 nt，答案可能唯一 ——
# 那样 A/B 两组都会全同，实验就什么也证明不了（见下面那个 ⚠️ 分支）。
IDS=$(python -c "
import json, sys
rs=[json.loads(l) for l in open('data/eterna100/eterna100_v1.jsonl') if l.strip()]
rs=[r for r in rs if 30 <= len(r['target_structure']) <= 80]
rs.sort(key=lambda r: len(r['target_structure']))
rs=rs[:10]
print(','.join(str(r['id']) for r in rs))
print('长度: ' + ' '.join(str(len(r['target_structure'])) for r in rs), file=sys.stderr)
")
echo "题号: $IDS"

run_arm () {   # $1=arm 名  $2=种子（空 = 不播）
  echo "=== arm $1 ${2:+（RNAINV_INIT_RAND=$2）}${2:-（不播种，权威批口径）} ==="
  if [ -n "$2" ]; then export RNAINV_INIT_RAND="$2"; else unset RNAINV_INIT_RAND; fi
  python -u -I harness/run_campaign_v2.py --method rnainverse \
      --bench v1 --seed 0 \
      --fold-budget 10000 --fuse-sec 600 --ids "$IDS" \
      --out "$D/$1.jsonl" 2>&1 | tail -3
  n=0; [ -f "$D/$1.jsonl" ] && n=$(wc -l < "$D/$1.jsonl"); echo "  -> $n 行"
}

run_arm A1 20261204
run_arm A2 20261204
run_arm B1 ""
run_arm B2 ""

echo
echo "=== 逐字节比较 ==="
python -I - <<'PY'
import json, os, sys
D = "results/initrand_probe2"
def load(p):
    out = {}
    if not os.path.exists(p):
        return out
    for ln in open(p):
        ln = ln.strip()
        if ln:
            r = json.loads(ln)
            out[r.get("id")] = r.get("designed_sequence") or r.get("sequence")
    return out
arms = {a: load(f"{D}/{a}.jsonl") for a in ("A1", "A2", "B1", "B2")}
print("题数：" + "  ".join(f"{a}={len(v)}" for a, v in arms.items()))

def cmp(x, y, name):
    ids = sorted(set(x) & set(y))
    same = sum(1 for i in ids if x[i] == y[i] and x[i] is not None)
    print(f"  {name}: {same}/{len(ids)} 逐字节相同")
    return same, len(ids)

sa, na = cmp(arms["A1"], arms["A2"], "A1 vs A2（播种）  ")
sb, nb = cmp(arms["B1"], arms["B2"], "B1 vs B2（不播种）")
cmp(arms["A1"], arms["B1"], "A1 vs B1（跨 arm）")
print()
# 🚨 比较不到东西时必须拒绝下结论。上一版把 0/0 判成了 ❌「修法不成立」——
#    那是假阴性（四个 arm 其实全崩了，一条都没产出）。同类坑见
#    harness/sd_thread_check.py 顶部那段注释：比一个不存在的字段会「全判相同」。
if na == 0 or nb == 0:
    print(f"⚠️ 无法下结论：可比的题数 A={na} B={nb}，至少有一组是 0。")
    print("   先查 arm 的 stdout —— 大概率是环境或入口不对，一条都没产出。")
    sys.exit(3)
if sa == na and sb < nb:
    print(f"✅ 结论成立：播种后 {sa}/{na} 全同，不播种 {sb}/{nb} 不同 —— "
          f"RNA.init_rand(seed) 在权威批代码路径 + 真实预算下确实把 RNAinverse "
          f"钉成逐字节可复现。")
elif sa == na and sb == nb:
    print(f"⚠️ 两组都全同（{sa}/{na} 与 {sb}/{nb}）→ 这批题可能答案唯一/太简单，"
          f"**不能**用它支撑结论；需要换更长更难的靶标重做。")
else:
    print(f"❌ 播种组没有全同（{sa}/{na}，对照 {sb}/{nb}）→ 修法在真实规模下"
          f"不成立，README §2.2 那条建议要撤。")
PY
echo "DONE_MARKER_96"
