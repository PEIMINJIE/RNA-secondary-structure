# 末块题数的正确算法（被多个脚本 source）。
#
# 🚨 2026-12-03 踩过的坑：ArchiveII 有 1144 题，23 块 × 50 = 1150 个位，
#    所以 **chunk 22 只有 44 题**。队列第 6 列的 50 是**标称**块大小。
#    用「verified 行数 >= 标称块大小」判完成，会把末块永远判成未完成：
#      · 进度被低估（45 个 c22 项全算没跑）
#      · topk_lock_purge.sh 会把**已完成**的末块产物当半成品删掉（数据损失）
#    正确判据：expected_n = min(标称块大小, 总题数 - 块号 × 标称块大小)
#
# 用法：expected_n <bench> <chunk> <nominal_chunk_size>
BENCH_N_archiveii=1144
BENCH_N_v1=100
BENCH_N_v2=100
BENCH_N_taneda29=29
BENCH_N_taneda27=27

expected_n() {
  local b=$1 c=$2 cs=$3
  local var="BENCH_N_${b}" tot
  tot=${!var:-0}
  if [ "$tot" -le 0 ]; then echo "$cs"; return; fi
  local rest=$(( tot - c * cs ))
  if [ "$rest" -lt "$cs" ]; then echo "$rest"; else echo "$cs"; fi
}
