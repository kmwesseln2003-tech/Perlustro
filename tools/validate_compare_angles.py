import sys, json, numpy as np
rows = json.load(open(sys.argv[1]))
def ang(a,b,c):
    a,b,c=map(np.array,(a,b,c)); ba=a-b; bc=c-b
    return float(np.degrees(np.arccos(np.clip(ba@bc/np.linalg.norm(ba)/np.linalg.norm(bc),-1,1))))
ANG = {"knee":("hip","knee","ankle"),"hip_closed":("shoulder","hip","knee"),"elbow":("shoulder","elbow","wrist"),"shoulder":("hip","shoulder","elbow")}
# visible side per clip of 24 frames: fewer occluded
clips = {}
for r in rows: clips.setdefault(r["frame"]//24, []).append(r)
err = {k: [] for k in ANG}; ext = []
per_clip = {}
for cid, rs in clips.items():
    occ = {s: sum(v[2] for r in rs for k,v in r["gt"].items() if k.startswith(s+"_")) for s in ("left","right")}
    side = "left" if occ["left"] <= occ["right"] else "right"
    per_clip[cid] = {k: [] for k in ANG}
    for r in rs:
        if not r["pred"]: continue
        g = r["gt"]; p = r["pred"][side]
        for k,(a,b,c) in ANG.items():
            keys=[f"{side}_{x}" for x in (a,b,c)]
            if any(kk not in g or g[kk][2] for kk in keys): continue
            ga = ang(*[g[kk][:2] for kk in keys]); pa = ang(*[p[x][:2] for x in (a,b,c)])
            err[k].append((ga, pa - ga)); per_clip[cid][k].append(pa-ga)
for k, v in err.items():
    v = np.array(v)
    if not len(v): continue
    d = v[:,1]
    print(f"{k:11s} n={len(d):3d} bias(pred-gt)={d.mean():+5.1f} MAE={np.abs(d).mean():4.1f} RMSE={np.sqrt((d**2).mean()):4.1f}  median={np.median(d):+5.1f}")
    if k=="knee":
        for lo,hi in ((0,100),(100,130),(130,180)):
            m=(v[:,0]>=lo)&(v[:,0]<hi)
            if m.sum(): print(f"   gt knee {lo}-{hi}: n={m.sum():3d} bias={d[m].mean():+5.1f} median={np.median(d[m]):+5.1f}")
print("per-clip median knee bias:", [round(float(np.median(v["knee"])),1) for v in per_clip.values() if v["knee"]])
print("per-clip median hip bias:", [round(float(np.median(v["hip_closed"])),1) for v in per_clip.values() if v["hip_closed"]])
