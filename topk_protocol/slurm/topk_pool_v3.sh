#!/usr/bin/env bash
# 工作池 v2。与 v1 的差别只有一处但很要紧：**任何一项失败都退回认领**。
#
# v1 只在"第一项同步试跑"失败时 rmdir 认领目录；异步发出去的项失败时
# 只打一行 [FAIL-gen]，认领目录留着 → 那一项**再也没有池会去领**，
# 成了静默孤儿。1,035 项的队列里这种洞不会自己暴露，只会在最后汇总时
# 变成"某些 (seed,chunk) 缺产物"，而那时已经没有池在跑了。
#
# 为什么是新文件而不是改 v1：**bash 是增量读脚本的**。改一个正在被几十个
# 进程执行的 .sh，会让它们在下一次读取时从错位的字节偏移继续，读出半行垃圾
# （实测症状：`line 56: 00: command not found` —— 那个 00 来自 `--fuse-sec 7200`
# 被截断）。所以运行中的脚本一律不原地改，要改就新开文件、让旧池自然退干。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
QUEUE=${QUEUE:?要 QUEUE}
CLAIM=${CLAIM:?要 CLAIM}
POOL=${POOL:?要 POOL}
TAG=${TAG:-pool$$}
mkdir -p "$CLAIM"

mapfile -t ITEMS < "$QUEUE"
N=${#ITEMS[@]}
# 🚨 必须带 =()：`declare -A PC` 不赋值时变量仍是 **unset**，于是 set -u 下
#    `${#PC[@]}` 直接报 "PC: unbound variable"（bash 5.1.8 实测）。
#    v2 一直有这个潜伏 bug，只在**一项都没派出**的池上触发 —— 平时池总能派出
#    至少一项所以没暴露；2026-12-03 队列只剩已认领项时，64 个池全部在
#    收尾那行 `${#PC[@]}` 崩掉，日志只有一行 unbound variable。
declare -A PC=()                 # pid -> 核数
declare -A PI=()                 # pid -> 队列下标（失败时用来退回认领）
declare -A SEEN_CLAIMED=()
declare -A TOO_BIG=()
used=0; nfail=0

# 🚨 被 scancel / 撞时限打死时，必须把**在飞**的认领退回，否则那些项成为孤儿，
#    之后所有池都看不见它们（SEEN_CLAIMED 是池本地缓存）。
#    2026-12-03 实测：54087223 在 21:12:10 开跑、认领了 64 项，21:12:43 被我
#    scancel，认领全部留在原地 → 后投的 64 个池扫到"全被认领"后 1 秒退出。
#    只退 PI 里还在飞的项；已完成的项不在 PI 里，不会被动到。
release_inflight() {
  local pid i
  for pid in "${!PI[@]}"; do
    i=${PI[$pid]}
    rmdir "${CLAIM:?}/${i:?}" 2>/dev/null && echo "[$TAG] ⤺ 收到终止信号，退回项$i 的认领"
  done
}
trap 'release_inflight' TERM INT HUP
reap() {
  local pid
  for pid in "${!PC[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null; local rc=$?
      used=$(( used - PC[$pid] ))
      if [ "$rc" -ne 0 ]; then
        local i=${PI[$pid]}
        rmdir "$CLAIM/$i" 2>/dev/null && unset "SEEN_CLAIMED[$i]"
        nfail=$(( nfail + 1 ))
        echo "[$TAG] ⤺ 项$i 失败(rc=$rc) → 认领已退回，可被重领"
      fi
      unset "PC[$pid]" "PI[$pid]"
    fi
  done
}
echo "[$TAG] host=$(hostname) POOL=$POOL 核　队列 $N 项　$(date +%H:%M:%S)"
t0=$SECONDS; nrun=0; idle=0; first_done=0
while :; do
  progressed=0
  for (( i=0; i<N; i++ )); do
    [ -n "${SEEN_CLAIMED[$i]:-}" ] && continue
    [ -n "${TOO_BIG[$i]:-}" ] && continue
    read -r m b s c nc cs co <<< "${ITEMS[$i]}"
    if (( co > POOL )); then TOO_BIG[$i]=1; continue; fi
    if [ -d "$CLAIM/$i" ]; then SEEN_CLAIMED[$i]=1; continue; fi
    reap
    (( used + co > POOL )) && continue
    if ! mkdir "$CLAIM/$i" 2>/dev/null; then SEEN_CLAIMED[$i]=1; continue; fi
    SEEN_CLAIMED[$i]=1
    if (( first_done == 0 )); then
      echo "[$TAG] 第一项同步试跑：$m/$b/s$s/c$c（需 $co 核）"
      if ! bash "$ROOT/slurm/topk_worker.sh" "$m" "$b" "$s" "$c" "$nc" "$cs" "$co"; then
        echo "[$TAG] ❌ 第一项失败 → 整池退出。认领已退回。"
        rmdir "$CLAIM/$i" 2>/dev/null; exit 1
      fi
      first_done=1; nrun=$(( nrun + 1 )); progressed=1
      echo "[$TAG] ✅ 第一项通过，开始并发铺开"
      continue
    fi
    bash "$ROOT/slurm/topk_worker.sh" "$m" "$b" "$s" "$c" "$nc" "$cs" "$co" &
    PC[$!]=$co; PI[$!]=$i; used=$(( used + co )); nrun=$(( nrun + 1 )); progressed=1
    (( nrun % 10 == 0 )) && echo "[$TAG] 已发 $nrun 项　在跑 ${#PC[@]} 个／占 $used/$POOL 核　失败 $nfail　$(date +%H:%M:%S)"
  done
  reap
  minneed=9999; left=0
  for (( i=0; i<N; i++ )); do
    [ -n "${SEEN_CLAIMED[$i]:-}" ] && continue
    # 🚨 v3 修的 bug（2026-12-03）：原来对 TOO_BIG（核需求 > 本池）的项**跳过认领
    #    检查**，于是 8 核池把 desirna 那 207 个（10 核、**早已 100% 完成**）全算进
    #    left，算出 minneed=10 > 8 → 池立刻"干净退出"（实测 401/402/403 都是 3 秒）。
    #    12 核池因为 12 >= 10 没暴露这个 bug，所以一直没被发现。
    #    「认领目录存在 ⟺ 已完成或正在做」是本项目的不变量，所以不论 TOO_BIG
    #    都不该计入 left。但 TOO_BIG 的项仍**不进** SEEN_CLAIMED 缓存，
    #    这样外部放开认领后本池还能重新看到它。
    if [ -d "$CLAIM/$i" ]; then
      [ -z "${TOO_BIG[$i]:-}" ] && SEEN_CLAIMED[$i]=1
      continue
    fi
    left=$(( left + 1 ))
    read -r _ _ _ _ _ _ co2 <<< "${ITEMS[$i]}"
    (( co2 < minneed )) && minneed=$co2
  done
  (( left == 0 )) && break
  if (( minneed > POOL )); then
    echo "[$TAG] 真实剩余 $left 项，最小核需求 $minneed > 本池 $POOL → 干净退出"
    break
  fi
  if (( progressed == 0 )); then
    idle=$(( idle + 1 ))
    (( idle % 20 == 1 )) && echo "[$TAG] 真实剩余 $left 项但当前装不下（占 $used/$POOL），等核　$(date +%H:%M:%S)"
    (( idle > 1440 )) && { echo "[$TAG] 等了 6 小时没进展，退出"; break; }
    sleep 15
  else
    idle=0
  fi
done
echo "[$TAG] 队列扫完，等在跑的 ${#PC[@]} 个收尾"
wait
reap
echo "[$TAG] 结束：发出 $nrun 项，失败退回 $nfail 项，用时 $(( (SECONDS-t0)/60 )) 分钟　$(date +%H:%M:%S)"
