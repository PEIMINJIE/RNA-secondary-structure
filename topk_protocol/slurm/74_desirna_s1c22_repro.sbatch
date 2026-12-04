#!/bin/bash
# 重跑 desirna seed1 / chunk22（ArchiveII 末块 44 题），把被 purge 删掉的
# jsonl / genlog / provenance.json 补回来，顺带当一次**复现性检验**。
#
# 背景：修 bug 前的 topk_lock_purge.sh 用标称块大小 50 判末块（实际 44 题）为
# 半成品，删了那三件，只留下 verified（该脚本从不删 verified）。序列和 p_target
# 都还在，所以这一格的**分数是可信的**；丢掉的是 wall_sec / fold_counts / stop_reason。
#
# 安全设计：重跑写进独立的 probe 目录（SUFFIX_OVERRIDE），**绝不碰**权威目录里
# 现存的 verified —— 那是原始运行的唯一证据，覆盖掉就没法比了。
# 只有在 44/44 序列逐字节相同的前提下，才把 raw/genlog/provenance 复制回权威目录，
# 并在每条记录上打 _restored_from_repro_run 标记（wall_sec 来自重跑，必须可追溯）。
#
# 核数钉成 10（与权威批一致）。注意：原先写的理由是「DesiRNA 对核数敏感（cpus=2 与 10
# 有 13/50 条不同）」—— 本作业的结果**推翻了那个归因**：同样 10 核、同样配置重跑，
# 44 题里仍有 15 条不同（34%），比跨核数那次的 26% 还高。所以 13/50 并不构成核数
# 影响的证据，DesiRNA 本身就是不确定的。钉 10 核仍然是对的（对齐权威批），但理由
# 只是「配置对齐」，不是「核数会改变结果」。
#SBATCH --job-name=dr_repro
#SBATCH --output=/path/to/RNA/logs/74_drrepro_%j.out
#SBATCH --partition=hpg-default --qos=YOUR_BURST_QOS
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=10 --mem=16G --time=4:00:00
#SBATCH --exclude=c0706a-s23
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA

AUTH=results/campaignV2/desirna_archiveii_B10000_fix12_s19
PROBE=results/campaignV2/desirna_archiveii_B10000_fix12_repro_s1c22
export SUFFIX_OVERRIDE=repro_s1c22

echo "=== 重跑前：权威目录现存 ==="
ls -la "$AUTH"/seed1_chunk22* 2>/dev/null

echo
echo "=== 跑 probe（10 核，与权威批一致）==="
t0=$SECONDS
bash slurm/topk_worker.sh desirna archiveii 1 22 23 50 10
rc=$?
echo "worker rc=$rc　用时 $((SECONDS-t0))s"
[ "$rc" -eq 0 ] || { echo "❌ 重跑失败，权威目录未改动"; exit "$rc"; }

echo
echo "=== 逐字节比对（probe 的 designed_sequence vs 权威 verified 的 sequence）==="
module load conda >/dev/null 2>&1
conda activate rnad_eval
python -u -I - "$AUTH" "$PROBE" <<'PY'
import json, os, sys
auth, probe = sys.argv[1], sys.argv[2]
def load(p, fld):
    d = {}
    for ln in open(p):
        ln = ln.strip()
        if ln:
            r = json.loads(ln)
            d[r["id"]] = r.get(fld)
    return d
A = load(os.path.join(auth,  "seed1_chunk22.verified.jsonl"), "sequence")
B = load(os.path.join(probe, "seed1_chunk22.jsonl"),          "designed_sequence")
common = sorted(set(A) & set(B))
same = [i for i in common if A[i] == B[i]]
print(f"题号交集 {len(common)}（权威 {len(A)} / 重跑 {len(B)}）")
print(f"序列逐字节相同 {len(same)}/{len(common)}")
diff = [i for i in common if A[i] != B[i]]
if diff:
    print(f"❌ 不同的题号 {diff[:20]}")
ok = (len(common) == len(A) == len(B) == 44 and not diff)
print("VERDICT=" + ("IDENTICAL" if ok else "DIFFERENT"))
sys.exit(0 if ok else 9)
PY
vrc=$?
if [ "$vrc" -ne 0 ]; then
  echo "❌ 重跑与原始运行不一致（rc=$vrc）→ **不**回填权威目录。"
  echo "   这本身是一条披露项：DesiRNA 在同核数下也不是逐字节可复现的。"
  echo "   原始 verified 完好无损，这一格的分数仍按它计。"
  exit 0
fi

echo
echo "=== 一致 → 回填 raw/genlog/provenance 到权威目录（不覆盖任何现存文件）==="
python -u -I - "$PROBE" "$AUTH" <<'PY'
import json, os, sys
probe, auth = sys.argv[1], sys.argv[2]
src = os.path.join(probe, "seed1_chunk22.jsonl")
dst = os.path.join(auth,  "seed1_chunk22.jsonl")
if os.path.exists(dst):
    print(f"目标已存在，不覆盖：{dst}"); sys.exit(0)
n = 0
with open(dst, "w") as out:
    for ln in open(src):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        # wall_sec 来自 2026-12-04 的重跑，不是原始运行 → 必须机器可见地标出来
        r["_restored_from_repro_run"] = "2026-12-04 repro_s1c22; sequences byte-identical; wall_sec is from the re-run"
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
print(f"已回填 {dst}（{n} 行）")
PY
cp -n "$PROBE/seed1_chunk22.genlog"         "$AUTH/seed1_chunk22.genlog"         2>/dev/null
cp -n "$PROBE/seed1_chunk22.provenance.json" "$AUTH/seed1_chunk22.provenance.json" 2>/dev/null
cat > "$AUTH/seed1_chunk22.RESTORED.txt" <<'TXT'
本 (seed=1, chunk=22) 的 jsonl / genlog / provenance.json 是 2026-12-04 重跑补回的。
原因：修 bug 前的 topk_lock_purge.sh 用标称块大小 50 判末块（实际 44 题）为半成品，
删掉了这三件；verified.jsonl 未被删，是原始运行的产物，分数一直按它计。
重跑用同样的 10 核、同样的整块题号、同样的配置，44/44 条 designed_sequence 与
原始 verified 的 sequence 逐字节相同（见 logs/74_drrepro_*.out）。
每条记录带 _restored_from_repro_run 标记；wall_sec 来自重跑，不是原始运行。
TXT
echo "=== 回填后 ==="
ls -la "$AUTH"/seed1_chunk22*
echo "✅ 完成"
