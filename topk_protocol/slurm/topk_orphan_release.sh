#!/usr/bin/env bash
# 放开**孤儿项**：认领目录还占着，但派它出去的池早已退出。
#
# 为什么需要它（和 topk_lock_purge.sh 的分工）：
#   · topk_claim_repair.sh 只**补**认领，从不放开。
#   · topk_lock_purge.sh 只放开带 QUARANTINE.txt 的项（那波 rc=127 的遗留）。
#   · 池正常跑完 / 撞时限退出后留下的**普通**认领目录，上面两个都不管 →
#     项永远不会被重领，新池扫一圈发现"全被认领"后 3 秒就退出（实测 401-403）。
#
# 🚨 上一次教训（2026-12-03 下午）：我曾用"池日志里有 rc=127"判死，那是**池级**
#    记录，结果放开了 11 个还在跑或已完成的项，触发项目自带的防撕裂锁保护 →
#    rc=9 出现 150 次、打死 5 个池。所以这里的判据必须是**项级**且保守：
#
# 三条全部满足才动：
#   1. verified.jsonl 行数 < expected_n          —— 活确实没干完
#      （expected_n 而非标称块大小：ArchiveII 末块 c22 只有 44 题，
#        用 50 判会把已完成的末块误判成未完成 → 见 harness/chunk_size.sh）
#   2. 该项**所有**产物 + 认领目录本身，max(mtime) 都超过 STALE 秒
#      （不能只看 genlog：验证阶段不写 genlog，刚派出的项还没有 genlog）
#   3. 认领目录里除了 QUARANTINE.txt 没有别的东西
#
# 只删 .jsonl.lock（0 字节的锁标记）。半成品 .jsonl **不删**：
# run_campaign_v2.py 是 open(out,"w") 覆盖写，重跑自然会盖掉。
#
#   bash slurm/topk_orphan_release.sh              # 预演（只打印）
#   APPLY=1 bash slurm/topk_orphan_release.sh      # 真的放开
set -uo pipefail
ROOT=/path/to/RNA
QUEUE=${QUEUE:-$ROOT/results/topk/queue_archiveii_s19_sd8.txt}
CLAIM=${CLAIM:-$ROOT/results/topk/claim_archiveii_s19}
APPLY=${APPLY:-0}
STALE=${STALE:-1800}

# shellcheck source=../harness/chunk_size.sh
source "$ROOT/harness/chunk_size.sh"

declare -A SUF=( [nemo]="" [rnainverse]="" [samfeo]="_fix" \
                 [desirna]="_fix12" [samplingdesign]="_k50" )
now=$(date +%s)
mapfile -t ITEMS < "$QUEUE"

nrel=0; nlock=0; nkeep=0; nlive=0; nskip=0
for i in "${!ITEMS[@]}"; do
  read -r m b s c _ cs _ <<< "${ITEMS[$i]}"
  [ -d "$CLAIM/$i" ] || continue

  exp=$(expected_n "$b" "$c" "$cs")
  stem="$ROOT/results/campaignV2/${m}_${b}_B10000${SUF[$m]}_s19/seed${s}_chunk${c}"

  n=0; [ -s "${stem}.verified.jsonl" ] && n=$(wc -l < "${stem}.verified.jsonl")
  if [ "$n" -ge "$exp" ]; then nkeep=$((nkeep+1)); continue; fi   # 已完整，绝不碰

  # 判据 2：所有产物 + 认领目录的最新改动时间
  mx=$(stat -c %Y "$CLAIM/$i")
  for e in jsonl genlog verified.jsonl provenance.json; do
    [ -e "${stem}.${e}" ] || continue
    t=$(stat -c %Y "${stem}.${e}")
    [ "$t" -gt "$mx" ] && mx=$t
  done
  age=$(( now - mx ))
  if [ "$age" -le "$STALE" ]; then
    nlive=$((nlive+1))
    echo "  [活着] 项$i $m/s$s/c$c  ${age}s 前还有写入，跳过"
    continue
  fi

  # 判据 3：认领目录里不能有预期之外的东西
  extra=$(find "$CLAIM/$i" -mindepth 1 ! -name QUARANTINE.txt -print -quit 2>/dev/null)
  if [ -n "$extra" ]; then
    nskip=$((nskip+1))
    echo "  [跳过] 项$i $m/s$s/c$c  认领目录里有意外内容：$extra"
    continue
  fi

  echo "  项$i $m/s$s/c$c  verified=$n/$exp  静默=$(( age/60 ))min"
  lock="${stem}.jsonl.lock"
  if [ -e "$lock" ]; then
    echo "      删锁 $(basename "$lock") ($(stat -c %s "$lock") B)"
    [ "$APPLY" = 1 ] && rm -f -- "${lock:?}"
    nlock=$((nlock+1))
  fi
  if [ "$APPLY" = 1 ]; then
    rm -f -- "${CLAIM:?}/${i:?}/QUARANTINE.txt"
    rmdir "${CLAIM:?}/${i:?}" 2>/dev/null && nrel=$((nrel+1))
  else
    nrel=$((nrel+1))
  fi
done

echo
echo "放开认领：$nrel　删锁：$nlock　已完整不碰：$nkeep　还活着：$nlive　有意外内容跳过：$nskip"
[ "$APPLY" = 1 ] || echo "（预演；加 APPLY=1 才真的放开）"

if [ "$APPLY" = 1 ] && [ "$nrel" -gt 0 ]; then
  cat <<'NOTE'

🚨 放开之后**必须另投新池**。
   topk_pool_v2.sh 的 SEEN_CLAIMED 是池本地缓存，只在该池自己派出的项失败时
   （reap 里）才 unset。一个项一旦被某个池观察到"认领目录存在"，那个池就永久
   不再看它 —— 从外部放开的认领，所有在跑的池都是瞎的。
   （这个缓存是为压 GPFS 元数据操作加的，代价就是看不见外部变更。）

     export QUEUE=... CLAIM=...
     sbatch --array=500-507 --export=ALL slurm/57d_topk_pool8.sbatch
NOTE
fi
