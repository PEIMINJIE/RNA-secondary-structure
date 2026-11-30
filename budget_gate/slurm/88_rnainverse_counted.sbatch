#!/bin/bash
#SBATCH --job-name=rna_rinvc
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
#SBATCH --output=/path/to/RNA/logs/88_rnainverse_counted_%j.out
#
# baseline_fix_spec #13：RNAinverse 的 C 层折叠真计数。
#
# 问题：RNA.inverse_pf_fold 是 C 实现，内部折叠 Python 看不见，
#       所以 run_campaign_v2.py 里那一格的 counting 一直是
#       `lower_bound_c_internal_invisible`。
#
# spec 给的办法（Python 重写 adaptive walk，估 ~30 行）不可行：
#       读 ViennaRNA lib/inverse.c 可知 inverse_fold 做层次化分解 +
#       切换 backtrack_type 折叠子串，而 Python API 不暴露 backtrack_type。
#
# 这里走的是 LD_PRELOAD 计数垫片（harness/foldshim.c）：在动态链接层把
# fold/pf_fold 换成计数转发。零重编译、零上游改动、纯测量
# （作业 53322966 三关全过：抢占成立、数到 inverse_fold 内部、结果逐字节相同）。
#
# 关键：LD_PRELOAD 必须在 python 起来**之前**设好，进程内设无效。

set -euo pipefail
export TMPDIR=/tmp

ROOT=/path/to/RNA
cd "$ROOT"
module load conda
conda activate rnad_eval

BENCH=${BENCH:-taneda29}
SEED=${SEED:-0}
BUDGET=${BUDGET:-10000}
IDS=${IDS:-}

mkdir -p build results/campaignV2/rnainverse_counted

# 垫片：编译 + 定位 libRNA
LIB=$(python3 -c "import RNA,os,glob;print(glob.glob(os.path.join(os.path.dirname(RNA.__file__),'_RNA*.so'))[0])")
gcc -shared -fPIC -O2 -o build/foldshim.so harness/foldshim.c -ldl
echo "垫片编译 ✅   libRNA = $LIB"

# 共享内存文件要在 TMPDIR 下（本地盘）—— GPFS 上 mmap MAP_SHARED 的一致性
# 不该依赖，而且这个文件每次折叠都写，放网络盘是在给自己找麻烦。
SHM=$TMPDIR/foldshim.$SLURM_JOB_ID.shm
: > "$SHM"
export FOLDSHIM_SHM="$SHM"
export FOLDSHIM_LIB="$LIB"
export FOLDSHIM_OUT="$TMPDIR/foldshim.$SLURM_JOB_ID.out"
export LD_PRELOAD="$ROOT/build/foldshim.so"

OUT=results/campaignV2/rnainverse_counted/${BENCH}_B${BUDGET}_seed${SEED}.jsonl
ARGS=(--method rnainverse --bench "$BENCH" --seed "$SEED" --fold-budget "$BUDGET" --out "$OUT")
if [ -n "$IDS" ]; then ARGS+=(--ids "$IDS"); fi

echo "bench=$BENCH seed=$SEED B=$BUDGET ids=${IDS:-全部}"
# `python3 -I` 会忽略 PYTHON* 环境变量但**不影响** LD_PRELOAD（那是动态链接器的事）
python3 -I harness/run_campaign_v2.py "${ARGS[@]}"

unset LD_PRELOAD      # 后面的判定不该再被计数，也不需要垫片
echo
echo "=============== 两个口径对照 ==============="
python3 -u harness/rnainverse_counting_table.py "$OUT"
echo "end=$(date)"
