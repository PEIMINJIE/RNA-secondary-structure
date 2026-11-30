set -u
module load conda >/dev/null 2>&1
conda activate rnad_eval
cd /path/to/RNA
export TMPDIR=/tmp
echo "##### V1 B=10000 裁决表（含符号检验）#####"
RNA_BUDGET=10000 python3 -I harness/desirna_variants.py 2>&1 | sed -n '/benchmark = v1/,/benchmark = v2/p'
echo
echo "##### V1 成本画像 #####"
for e in _e100 _e10 _e1; do RNA_BUDGET=10000 python3 -I harness/desirna_cost_profile.py $e v1; done
echo
echo "##### V1 首次命中 #####"
RNA_BUDGET=10000 python3 -I harness/desirna_first_hit.py v1
echo
echo "##### 未判分检查 #####"
python3 -I harness/find_unverified.py results/campaignV2
