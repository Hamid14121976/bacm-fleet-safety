import json, numpy as np
from bacm import *
res={}
for J in [120,240,480]:
  for lab,cand,kw in [("all-hs",None,dict()),("mech-hs",MECH_PAIRS,dict()),("mech-hs0.3",MECH_PAIRS,dict(xi0=0.3)),("mech-vague",MECH_PAIRS,dict(interactions="vague",hier=False))]:
    rec={p:[] for p in ETA_TRUE}; fp=[]; berr=[]
    for r in range(60):
        rng=np.random.default_rng(99000+J*10+r)
        d=simulate_plans(J,rng); y,s2=eb_stage1(d); Z,pairs=interaction_design(d["X"],candidates=cand)
        dr=gibbs(y,s2,d["X"],Z,np.random.default_rng(r),n_iter=3000,burn=1000,**kw)
        b=dr[:,1:1+K].mean(0); berr.append(b-BETA_TRUE)
        for i,p in enumerate(pairs):
            e=dr[:,1+K+i]; v=ETA_TRUE.get(p,0)
            if v: rec[p].append(((np.sign(e)==np.sign(v)).mean()>0.9, e.mean()))
            else: fp.append(((e>0).mean()>0.9) or ((e<0).mean()>0.9))
    res[f"{J}-{lab}"]=dict(power={f"{COMP[a]}x{COMP[b]}":(round(float(np.mean([x[0] for x in v])),2),round(float(np.mean([x[1] for x in v])),3)) for (a,b),v in rec.items()},
        fp=round(float(np.mean(fp)),3), beta_rmse=round(float(np.sqrt(np.mean(np.square(berr)))),4))
    print(J,lab,res[f"{J}-{lab}"],flush=True)
json.dump(res,open("power3.json","w"),indent=1)
