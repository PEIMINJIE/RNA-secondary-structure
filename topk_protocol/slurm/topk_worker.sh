#!/usr/bin/env bash
# 跑一个工作项：METHOD BENCH SEED CHUNK NCHUNKS CHUNKSZ CORES
# 逐项对齐权威批配置；只对生成那一步放开 ViennaRNA 版本钉死（见 52_campaign_topk.sbatch）。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
METHOD=$1; BENCH=$2; SEED=$3; CI=$4; NCHUNKS=$5; CHUNKSZ=$6; CORES=$7
SLO=${8:-1}; SHI=${9:-9}

case "$METHOD" in
  nemo|rnainverse) SUF=""; SO=0; EXTRA=() ;;
  samfeo)          SUF="_fix"; SO=0; EXTRA=() ;;
  desirna)         SUF="_fix12"; SO=477
                   EXTRA=(--desirna-exchange 1 --desirna-dir "$ROOT/build/desirna_patched") ;;
  samplingdesign)  SUF="_k50"; SO=0; EXTRA=(--sd-sample-size 50) ;;
  *) echo "未知 METHOD=$METHOD"; exit 3 ;;
esac

# SUFFIX_OVERRIDE：探路/对照跑用，避免写进正式产物目录
OUT=$ROOT/results/campaignV2/${METHOD}_${BENCH}_B10000${SUF}_${SUFFIX_OVERRIDE:-s${SLO}${SHI}}
mkdir -p "$OUT"
STEM=$OUT/seed${SEED}_chunk${CI}
# 已完成就跳过（让整个池可以安全重跑/续跑）
if [ -s "${STEM}.verified.jsonl" ]; then
  echo "[skip] $METHOD/$BENCH/s$SEED/c$CI 已有 verified"; exit 0
fi

IDS=$(python3 -c "
import json, sys
sys.path.insert(0,'$ROOT/harness')
from run_campaign_v2 import BENCHES
rows=[json.loads(l) for l in open('$ROOT/'+BENCHES['$BENCH']) if l.strip()]
ids=sorted(r['id'] for r in rows)
print(','.join(str(i) for i in ids[$CI*$CHUNKSZ:($CI+1)*$CHUNKSZ]))")
[ -n "$IDS" ] || { echo "[skip] 空题号块 c$CI"; exit 0; }

# samplingdesign 用 SLURM_CPUS_PER_TASK 决定 --num_threads；在池里必须按项覆盖
export SLURM_CPUS_PER_TASK=$CORES

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
case "$METHOD" in
  nemo|rnainverse|desirna) conda activate rnad_eval   || exit 2 ;;
  samfeo)                  conda activate rnad_samfeo || exit 2 ;;
  samplingdesign)          conda activate rnad_sd     || exit 2 ;;
esac

SOA=(); [ "$SO" -gt 0 ] && SOA=(--steps-override "$SO")
GEN_V=$(python -c "import RNA;print(RNA.__version__)" 2>/dev/null)
t0=$SECONDS
RNA_ALLOW_VERSION="$GEN_V" \
python -u -I harness/run_campaign_v2.py --method "$METHOD" --bench "$BENCH" \
    --seed "$SEED" --fold-budget 10000 --fuse-sec 7200 \
    "${SOA[@]}" "${EXTRA[@]}" --ids "$IDS" --out "${STEM}.jsonl" >"${STEM}.genlog" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "[FAIL-gen] $METHOD/$BENCH/s$SEED/c$CI rc=$rc  见 ${STEM}.genlog"; exit $rc
fi

conda deactivate 2>/dev/null
conda activate rnad_eval || exit 2
python -u -I harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
    --provenance "${STEM}.provenance.json" >>"${STEM}.genlog" 2>&1
vrc=$?
echo "[done] $METHOD/$BENCH/s$SEED/c$CI  ViennaRNA_gen=$GEN_V  $((SECONDS-t0))s  gen=$rc verify=$vrc"
exit $vrc
