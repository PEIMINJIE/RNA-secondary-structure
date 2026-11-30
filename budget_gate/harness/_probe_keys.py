import glob, json, os
from collections import Counter
CV2 = "/path/to/RNA/results/campaignV2"
def raw(d):
    out=[]
    for f in sorted(glob.glob(os.path.join(CV2,d,"*chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"): continue
        for ln in open(f):
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
    return out
for d in ("desirna_taneda29_B1000_e100","desirna_taneda29_B10000_e100"):
    rs = raw(d)
    print("="*70); print(d, len(rs), "条")
    tk = sorted(k for k in rs[0] if k.startswith("traj") or "re_step" in k or "hit" in k)
    print("  轨迹相关字段:", tk)
    hit = [r for r in rs if r.get("traj_hit")]
    print(f"  traj_hit=True: {len(hit)}")
    print("  re_step_at_hit 取值分布:", Counter(r.get("re_step_at_hit") for r in hit).most_common(8))
    for k in ("traj_sim_step_max","traj_sim_steps_per_re_step","traj_rows","traj_step_at_hit","traj_sim_step_at_hit"):
        v = Counter(r.get(k) for r in hit).most_common(6)
        print(f"  {k:30s}:", v)
    print("  样例（traj_hit 且 re_step_at_hit is None）:")
    for r in hit:
        if r.get("re_step_at_hit") is None:
            print("   ", {k:r.get(k) for k in tk}, "| fired:", r.get("budget_fired_at"))
            break
