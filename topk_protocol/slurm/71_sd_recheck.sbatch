#!/bin/bash
# 重做 SamplingDesign「8 线程 == 32 线程」的判定，这次用**正确的字段**。
#
# 🚨 为什么要重做：原判定（2026-12-03 下午）用 sd_thread_check.py 的默认
#    --field designed_sequence 去比 *.verified.jsonl，而 **verified 产物里没有
#    designed_sequence 字段**（它叫 sequence）。脚本当时不检查字段存在性，
#    于是每条都是 None == None → 报"150/150 全部相同"。
#    那个假阳性被用来把 SD 的核需求从 32 降到 8，并且 ArchiveII 的 207 个 SD 项
#    已经全部按 8 核跑完了。必须查清这个结论到底成不成立。
#
# 这次比两遍，互为交叉验证：
#   A) 生成产物 *.jsonl          --field designed_sequence
#   B) 验证产物 *.verified.jsonl --field sequence
# 脚本已加字段存在性硬检查，缺字段直接 rc=2，不再静默通过。
#
# 对照对象：t8probe 的 seed0 chunk0-2（8 线程，n=150）
#           vs 权威批 samplingdesign_archiveii_B10000_k50 的同 seed 同块（32 线程）
#SBATCH --job-name=rna_sdrc
#SBATCH --output=/path/to/RNA/logs/rna_sdrc_%j.out
#SBATCH --partition=hpg-default --qos=YOUR_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=20:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA
module load conda >/dev/null 2>&1
conda activate rnad_eval
P=results/campaignV2/samplingdesign_archiveii_B10000_k50_t8probe
C=results/campaignV2/samplingdesign_archiveii_B10000_k50

echo "######## A) 生成产物：designed_sequence ########"
python harness/sd_thread_check.py --probe "$P" --canon "$C" \
  --glob '*.jsonl' --field designed_sequence; echo "rc=$?"

echo
echo "######## B) 验证产物：sequence ########"
python harness/sd_thread_check.py --probe "$P" --canon "$C" \
  --glob '*.verified.jsonl' --field sequence; echo "rc=$?"

echo
echo "######## C) 故意比一个不存在的字段，确认硬检查会拦住 ########"
python harness/sd_thread_check.py --probe "$P" --canon "$C" \
  --glob '*.verified.jsonl' --field designed_sequence; echo "rc=$?（应为 2）"

echo
echo "######## D) 顺带：desirna 2 核探路也用正确字段复核 ########"
python harness/sd_thread_check.py \
  --probe results/campaignV2/desirna_archiveii_B10000_fix12_dr2probe \
  --canon results/campaignV2/desirna_archiveii_B10000_fix12_s19 \
  --glob '*.jsonl' --field designed_sequence; echo "rc=$?"
