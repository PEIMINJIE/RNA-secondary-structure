#!/bin/bash
#SBATCH --job-name=rna_models9b
#SBATCH --output=/path/to/RNA/logs/06_models9b_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23

# 9B 单独串行下载。
#
# 为什么要这个脚本：04 用的默认并行 worker 在 GPFS 上活锁了 —— 4 个 shard 互相抢
# .cache/huggingface/.gitignore.lock，31 分钟只落下 0.01 GB（2B 单文件 82 秒就完事）。
# 这里 --max-workers 1，并绕开 download_models.sh 的「目录非空就 SKIP」（要续传）。
#
# 真实 id 只从私有映射读，本文件不含厂商全称。下载完立刻别名化 + 硬检查。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
MAP=$ROOT/models/vendor_map_private.json
cd "$ROOT" || exit 1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} start=$(date)"

module load conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 1

export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=${HF_HOME:-$ROOT/models/.hf_home}

read -r HFID DST < <(python -c "
import json
e=json.load(open('$MAP'))['entries']['QW35_9B']
print(e.get('hf_id') or ''.join(e['hf_id_parts']), e['local_dir'])
")
[ -z "${HFID:-}" ] && { echo "FATAL: 映射里没读到 id"; exit 2; }

find "$ROOT/$DST" -name "*.lock" -delete 2>/dev/null

CLI=hf; command -v hf >/dev/null 2>&1 || CLI=huggingface-cli
echo "下载器=$CLI  目标=$DST  worker=1"
"$CLI" download "$HFID" --local-dir "$ROOT/$DST" --max-workers 1 \
    >> "$ROOT/logs/download_9b_${SLURM_JOB_ID:-manual}.log" 2>&1
rc=$?
echo "download rc=$rc"
command find "$ROOT/$DST" -type f -printf '%s\n' | awk '{t+=$1} END{printf "落盘 %.2f GB\n", t/1073741824}'

echo "--- 别名化（厂商名一律改掉）---"
# [发布时移除：我们这边的别名化步骤，与本工作无关] python -I "$ROOT/env/devendor.py" --apply --paths models logs \
# [发布时移除：我们这边的别名化步骤，与本工作无关]     --report "$ROOT/reports/devendor_9b_${SLURM_JOB_ID:-manual}.json" 2>&1 | tail -6
echo "--- 硬检查 ---"
# [发布时移除：我们这边的别名化步骤，与本工作无关] bash "$ROOT/env/check_no_vendor.sh" models logs 2>&1 | tail -6
echo "end=$(date)"
exit $rc
