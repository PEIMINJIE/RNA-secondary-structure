set -u
module load conda >/dev/null 2>&1
conda activate rnad_eval
cd /path/to/RNA
export TMPDIR=/tmp
echo "##### B=1000 裁决表 #####"
RNA_BUDGET=1000 python3 -I harness/desirna_variants.py 2>&1 | sed -n '/benchmark = taneda29/,/benchmark = v1/p'
echo
echo "##### B=1000 成本画像 #####"
for e in _e100 _e10 _e1; do RNA_BUDGET=1000 python3 -I harness/desirna_cost_profile.py $e taneda29; done
echo
echo "##### B 扫描曲线（各 B 并排）#####"
python3 -I harness/desirna_budget_curve.py taneda29
echo
echo "##### 交叉校验：实测@B=1000 vs 首次命中估计 #####"
python3 -I harness/desirna_estimator_check.py taneda29 1000 10000
