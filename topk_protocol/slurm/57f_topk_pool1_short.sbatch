#!/bin/bash
#SBATCH --job-name=topk_pool
#SBATCH --output=/path/to/RNA/logs/57_pool_%A_%a.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=4:00:00
#SBATCH --exclude=c0706a-s23
#
# 1 核 / 4 小时的「最易回填」池。
#
# 为什么要这种形状（2026-12-03 实测）：
#   ArchiveII 收尾只剩 64 项，**全是单核方法**（nemo 21 / rnainverse 38 / samfeo 5），
#   所以 8 核池的 8 核里只有 1 核在算、其余 7 核是浪费（池一次派一项）。
#   更要紧的是**排队**：burst-qos 还剩 518 核、分区有 2239 核空闲、101 个节点
#   有 >=8 核空位，但 8 核 + --time=24:00:00 的作业**排不进去**（REASON=None、
#   无预计开始时间）—— 24 小时的窗口回填不到高优先级作业的预留之前，
#   而我当天 RawUsage 已把 fairshare 压到 0.296、优先级只有 8740。
#   1 核 + 4 小时几乎总能立刻回填。
#
# 时限 4 小时的依据：剩余单项实测中位 —— samfeo 4529s(1.26h) 最长、
#   nemo 586s、rnainverse 270s。4 小时对最长项有 3 倍余量。
#   ⚠️ 别照搬到有 samplingdesign(8 核) 或 desirna(10 核) 的队列上：
#      POOL=1 装不下它们，池会判定装不下而退出。
#
# 用池脚本 v3（修了「8 核池把已完成的 10 核项算成剩余 → 立刻干净退出」的 bug）。
set -uo pipefail
export TMPDIR=/tmp
export QUEUE=${QUEUE:?要 QUEUE}
export CLAIM=${CLAIM:?要 CLAIM}
export POOL=${SLURM_CPUS_PER_TASK:-1}
export TAG="s${SLURM_ARRAY_TASK_ID:-0}"
exec bash /path/to/RNA/slurm/topk_pool_v3.sh
