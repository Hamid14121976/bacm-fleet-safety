"""
Empirical application of BACM: London Bus Safety Standard (BSS) technologies.
Inputs (public TfL data):
  inj.csv          TfL bus safety data, injury details 2014-2026 Q3 (route-level)
  bss_routes.csv   routes with CMS / ISA / AVAS buses (TRL XPR149, Appendix D, Table 37)
Design (mirrors TRL XPR149 three-year comparison):
  before = FY2016/17-2018/19, after = FY2021/22-2023/24
  stage 1: comparison-group before-after log ratio per route (Hauer), control routes give the trend
  stage 2: BACM component regression (CMS, ISA, AVAS/new-BSS-bus), +/- CMSxISA interaction
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from bacm import gibbs, freq_additive, rhat

INJ, ROUTES = sys.argv[1], sys.argv[2]
KM = sys.argv[3] if len(sys.argv) > 3 else None     # optional: route_km.csv from tfl_km.py
COMP = ["CMS", "ISA", "AVAS"]
d = pd.read_csv(INJ, dtype=str)
d["dt"] = pd.to_datetime(d["Date"], format="%d/%m/%Y")
d["fy"] = d.dt.dt.year - (d.dt.dt.month < 4)
d["Route"] = d["Route"].str.strip().str.upper()
col = d[d["Incident type"] == "Collision"].copy()
VRU = {"Pedestrian", "Cyclist", "Motorcyclist"}
BEFORE, AFTER = [2016, 2017, 2018], [2021, 2022, 2023]

bss = pd.read_csv(ROUTES, dtype={"route": str})
bss["route"] = bss.route.str.strip().str.upper()

# routes operating in both periods: any IRIS record (any incident type) in each period
op_b = set(d[d.fy.isin(BEFORE)].Route); op_a = set(d[d.fy.isin(AFTER)].Route)
routes = sorted(op_b & op_a)


km_tab = None
if KM:
    k = pd.read_csv(KM, dtype={"route": str})
    kb_km = k[k.fy.isin(BEFORE)].groupby("route").km.sum()
    ka_km = k[k.fy.isin(AFTER)].groupby("route").km.sum()
    km_tab = pd.DataFrame({"km_b": kb_km, "km_a": ka_km}).dropna()


def build(outcome, use_km=False):
    sub = col if outcome == "all" else col[col["Victim category"].isin(VRU)]
    kb = sub[sub.fy.isin(BEFORE)].groupby("Route").size()
    oa = sub[sub.fy.isin(AFTER)].groupby("Route").size()
    t = pd.DataFrame({"route": routes})
    t["kb"] = t.route.map(kb).fillna(0).astype(int)
    t["oa"] = t.route.map(oa).fillna(0).astype(int)
    t = t.merge(bss, on="route", how="left").fillna({c: 0 for c in COMP})
    for c in COMP:
        t[c] = t[c].astype(int)
    t["treated"] = (t[COMP].sum(1) > 0).astype(int)
    t = t[t.kb > 0].reset_index(drop=True)          # need a before count for a ratio
    if use_km:
        t = t.merge(km_tab, left_on="route", right_index=True, how="inner")
        t["e"] = t.km_a / t.km_b                       # exposure change per route
        t = t[(t.e > 0.5) & (t.e < 2.0)].reset_index(drop=True)   # drop restructured routes
    else:
        t["e"] = 1.0
    ctl = t[t.treated == 0]
    if use_km:
        r = (ctl.oa.sum() / ctl.km_a.sum()) / (ctl.kb.sum() / ctl.km_b.sum())  # control rate trend
    else:
        r = (ctl.oa.sum() + 0.5) / (ctl.kb.sum() + 0.5)  # comparison-group trend
    var_r = r ** 2 * (1 / ctl.oa.sum() + 1 / ctl.kb.sum())
    pi = r * t.e * t.kb
    var_pi = (r * t.e) ** 2 * t.kb + (t.e * t.kb) ** 2 * var_r
    t["y"] = np.log((t.oa + 0.5) / pi) - 0.5 * var_pi / pi ** 2
    t["s2"] = 1 / (t.oa + 0.5) + var_pi / pi ** 2
    return t, r


def fit(t, seed=1):
    X = t[COMP].values.astype(float)
    y, s2 = t.y.values, t.s2.values
    Z = (X[:, [0]] * X[:, [1]])                     # CMS x ISA (the only co-deployed pair not collinear with AVAS)
    fam = np.zeros(3, dtype=int)
    out = {}
    for lab, kw, ZZ in [("additive", dict(interactions="none"), Z),
                        ("bacm_horseshoe", dict(), Z)]:
        ch = np.array([gibbs(y, s2, X, ZZ, np.random.default_rng(seed + c), n_iter=8000, burn=2000,
                             family=fam, **kw) for c in range(4)])
        dr = ch.reshape(-1, ch.shape[-1])
        res = {"max_rhat": float(rhat(ch).max())}
        for k, c in enumerate(COMP):
            b = dr[:, 1 + k]
            res[c] = dict(cmf=float(np.exp(b.mean())), lo=float(np.exp(np.percentile(b, 2.5))),
                          hi=float(np.exp(np.percentile(b, 97.5))), p_benefit=float((b < 0).mean()))
        if lab != "additive":
            e = dr[:, 4]
            res["CMSxISA"] = dict(mean=float(e.mean()), lo=float(np.percentile(e, 2.5)),
                                  hi=float(np.percentile(e, 97.5)), p_neg=float((e < 0).mean()))
        # bundles actually deployed
        pr = [] if lab == "additive" else [(0, 1)]
        for name, idx in [("CMS+AVAS", [0, 2]), ("CMS+ISA+AVAS", [0, 1, 2]), ("ISA+AVAS", [1, 2])]:
            v = dr[:, [1 + i for i in idx]].sum(1)
            if pr and 0 in idx and 1 in idx:
                v = v + dr[:, 4]
            res[name] = dict(cmf=float(np.exp(v.mean())), lo=float(np.exp(np.percentile(v, 2.5))),
                             hi=float(np.exp(np.percentile(v, 97.5))), p_benefit=float((v < 0).mean()))
        res["tau"] = float(dr[:, -1].mean())
        out[lab] = res
    b, se, tau = freq_additive(y, s2, X)
    out["freq_additive"] = {c: dict(cmf=float(np.exp(b[k])), lo=float(np.exp(b[k] - 1.96 * se[k])),
                                    hi=float(np.exp(b[k] + 1.96 * se[k]))) for k, c in enumerate(COMP)}
    # naive one-technology-at-a-time contrasts (TRL style): routes with tech vs control routes
    naive = {}
    w = 1 / t.s2
    for c in COMP:
        m = t[c] == 1; ctl = t.treated == 0
        diff = np.average(t.y[m], weights=w[m]) - np.average(t.y[ctl], weights=w[ctl])
        se_ = np.sqrt(1 / w[m].sum() + 1 / w[ctl].sum())
        naive[c] = dict(cmf=float(np.exp(diff)), lo=float(np.exp(diff - 1.96 * se_)), hi=float(np.exp(diff + 1.96 * se_)))
    out["naive_single_tech"] = naive
    return out


results = {}
for outcome, use_km in [("all", False), ("vru", False)] + ([("all_km", True), ("vru_km", True)] if KM else []):
    t, r = build(outcome.replace("_km", ""), use_km)
    desc = dict(n_routes=int(len(t)), n_treated=int(t.treated.sum()),
                cells={"CMS+ISA+AVAS": int(((t.CMS == 1) & (t.ISA == 1)).sum()),
                       "CMS+AVAS": int(((t.CMS == 1) & (t.ISA == 0)).sum()),
                       "ISA+AVAS": int(((t.CMS == 0) & (t.ISA == 1)).sum()),
                       "control": int((t.treated == 0).sum())},
                before_treated=int(t.kb[t.treated == 1].sum()), after_treated=int(t.oa[t.treated == 1].sum()),
                before_control=int(t.kb[t.treated == 0].sum()), after_control=int(t.oa[t.treated == 0].sum()),
                trend_r=float(r), median_s=float(np.sqrt(t.s2).median()),
                mean_kb_treated=float(t.kb[t.treated == 1].mean()), mean_kb_control=float(t.kb[t.treated == 0].mean()))
    t.to_csv(f"tfl_routes_{outcome}.csv", index=False)
    results[outcome] = dict(desc=desc, fits=fit(t))
json.dump(results, open("tfl_results.json", "w"), indent=1)
print(json.dumps(results, indent=1))
