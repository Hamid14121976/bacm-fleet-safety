import json, sys, numpy as np
from bacm import *
out={}
for J in [60,120,240]:
    rec={p:[] for p in ETA_TRUE}
    for r in range(200):
        rng=np.random.default_rng(7000+1000*J+r)
        d=simulate_plans(J,rng); y,s2=eb_stage1(d); Z,pairs=interaction_design(d["X"])
        dr=gibbs(y,s2,d["X"],Z,rng,n_iter=3000,burn=1000)
        for p,v in ETA_TRUE.items():
            if p in pairs:
                e=dr[:,1+K+pairs.index(p)]
                rec[p].append(float((np.sign(e)==np.sign(v)).mean()))
            else: rec[p].append(np.nan)
    out[J]={f"{COMP[a]} x {COMP[b]}":dict(prob_sign_gt90=float(np.nanmean(np.array(v)>0.9)),
            mean_prob_correct_sign=float(np.nanmean(v)), share_estimable=float(np.mean(~np.isnan(v)))) for (a,b),v in rec.items()}
json.dump(out,open("power.json","w"),indent=1); print(json.dumps(out,indent=1))
