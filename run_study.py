import json, time, sys
import numpy as np
from bacm import *

BUNDLES = {
    "Speed pair (AEB+ISA)": [0, 1],
    "Telematics + coaching": [4, 6],
    "VRU package (side guard+direct vision+route mgmt)": [2, 3, 7],
    "Technology-only (AEB+ISA+side guard+direct vision)": [0, 1, 2, 3],
    "Operations-only (telematics+training+coaching+route mgmt)": [4, 5, 6, 7],
    "Full safe-fleet (all eight)": list(range(8)),
}


def bundle_true(idx):
    v = BETA_TRUE[idx].sum()
    for (a, b), e in ETA_TRUE.items():
        if a in idx and b in idx:
            v += e
    return v


def bundle_draws(draws, idx, pairs):
    beta = draws[:, 1:1 + K]
    v = beta[:, idx].sum(1)
    for p, (a, b) in enumerate(pairs):
        if a in idx and b in idx:
            v = v + draws[:, 1 + K + p]
    return v


def summarize(x):
    return float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def case_study(seed=2026, J=120):
    rng = np.random.default_rng(seed)
    d = simulate_plans(J, rng)
    y, s2 = eb_stage1(d)
    Z, pairs = interaction_design(d["X"])
    chains = np.array([gibbs(y, s2, d["X"], Z, np.random.default_rng(seed + c), n_iter=6000, burn=2000)
                       for c in range(4)])
    R = rhat(chains)
    draws = chains.reshape(-1, chains.shape[-1])
    out = {"J": J, "n_none": int((d["X"].sum(1) == 0).sum()),
           "adopt_counts": {COMP[k]: int((d["X"][:, k] > 0).sum()) for k in range(K)},
           "mean_components": float((d["X"] > 0).sum(1)[d["X"].sum(1) > 0].mean()),
           "obs_after_total": int(d["oa"].sum()), "before_total": int(d["kb"].sum()),
           "pairs": [f"{COMP[a]} x {COMP[b]}" for a, b in pairs],
           "max_rhat": float(R.max()), "n_draws": int(draws.shape[0])}
    comp = []
    for k in range(K):
        b = draws[:, 1 + k]
        m, lo, hi = summarize(b)
        comp.append(dict(name=COMP[k], true_cmf=float(np.exp(BETA_TRUE[k])), cmf=float(np.exp(m)),
                         lo=float(np.exp(lo)), hi=float(np.exp(hi)), p_benefit=float((b < 0).mean())))
    # rank probabilities
    beta = draws[:, 1:1 + K]
    ranks = beta.argsort(1).argsort(1) + 1  # 1 = most negative (best)
    for k in range(K):
        comp[k]["p_best"] = float((ranks[:, k] == 1).mean())
        comp[k]["sucra"] = float(((K - ranks[:, k]) / (K - 1)).mean())
        comp[k]["mean_rank"] = float(ranks[:, k].mean())
    out["components"] = comp
    inter = []
    for p, (a, b) in enumerate(pairs):
        e = draws[:, 1 + K + p]
        m, lo, hi = summarize(e)
        inter.append(dict(pair=f"{COMP[a]} x {COMP[b]}", true=ETA_TRUE.get((a, b), 0.0), mean=m, lo=lo, hi=hi,
                          p_neg=float((e < 0).mean()), n_co=int(((d['X'][:, a] > 0) & (d['X'][:, b] > 0)).sum())))
    out["interactions"] = inter
    out["tau"] = summarize(draws[:, -1])
    # additive bayes for contrast on bundles
    add = gibbs(y, s2, d["X"], Z, np.random.default_rng(seed + 99), n_iter=6000, burn=2000, interactions="none")
    bund = []
    for name, idx in BUNDLES.items():
        v = bundle_draws(draws, idx, pairs)
        va = bundle_draws(add, idx, [])
        m, lo, hi = summarize(v)
        ma, loa, hia = summarize(va)
        bund.append(dict(name=name, true_cmf=float(np.exp(bundle_true(idx))), cmf=float(np.exp(m)),
                         lo=float(np.exp(lo)), hi=float(np.exp(hi)),
                         p30=float((v < np.log(0.7)).mean()),
                         add_cmf=float(np.exp(ma)), add_lo=float(np.exp(loa)), add_hi=float(np.exp(hia))))
    out["bundles"] = bund
    return out


def sim_study(J, R, seed0=1000):
    names = ["Freq additive CNMA", "Bayes additive", "Bayes interactions (vague)", "BACM (proposed)"]
    err = {n: [] for n in names}; cov = {n: [] for n in names}; wid = {n: [] for n in names}
    berr = {n: [] for n in names}; bcov = {n: [] for n in names}
    best_ok = {n: [] for n in names}
    eta_err_hs, eta_err_vg = [], []
    fp_hs, fp_vg = [], []
    true_bund = np.array([bundle_true(i) for i in BUNDLES.values()])
    for r in range(R):
        rng = np.random.default_rng(seed0 + r)
        d = simulate_plans(J, rng)
        y, s2 = eb_stage1(d)
        Z, pairs = interaction_design(d["X"])
        # frequentist
        b, se, _ = freq_additive(y, s2, d["X"])
        n = names[0]
        err[n].append(b - BETA_TRUE); cov[n].append(np.abs(b - BETA_TRUE) < 1.96 * se); wid[n].append(2 * 1.96 * se)
        best_ok[n].append(np.argmin(b) == 0)
        # bundles: additive sums, var via cov approx -> use se sum ignoring cov (report point only)
        bb = np.array([b[i].sum() for i in BUNDLES.values()])
        berr[n].append(bb - true_bund)
        fits = {
            names[1]: gibbs(y, s2, d["X"], Z, rng, n_iter=3000, burn=1000, interactions="none"),
            names[2]: gibbs(y, s2, d["X"], Z, rng, n_iter=3000, burn=1000, interactions="vague", hier=False),
            names[3]: gibbs(y, s2, d["X"], Z, rng, n_iter=3000, burn=1000, interactions="horseshoe"),
        }
        for n, dr in fits.items():
            beta = dr[:, 1:1 + K]
            m = beta.mean(0); lo = np.percentile(beta, 2.5, 0); hi = np.percentile(beta, 97.5, 0)
            err[n].append(m - BETA_TRUE); cov[n].append((lo < BETA_TRUE) & (BETA_TRUE < hi)); wid[n].append(hi - lo)
            best_ok[n].append(np.argmin(m) == 0)
            pr = [] if n == names[1] else pairs
            bv = np.array([bundle_draws(dr, idx, pr) for idx in BUNDLES.values()])  # B x S
            bm = bv.mean(1); blo = np.percentile(bv, 2.5, 1); bhi = np.percentile(bv, 97.5, 1)
            berr[n].append(bm - true_bund); bcov[n].append((blo < true_bund) & (true_bund < bhi))
            if n != names[1] and pairs:
                eta = dr[:, 1 + K:-1]
                tr = np.array([ETA_TRUE.get(p, 0.0) for p in pairs])
                em = eta.mean(0)
                lo_e, hi_e = np.percentile(eta, 2.5, 0), np.percentile(eta, 97.5, 0)
                nulls = tr == 0
                excl0 = (lo_e > 0) | (hi_e < 0)
                if n == names[3]:
                    eta_err_hs.extend((em - tr).tolist()); fp_hs.extend(excl0[nulls].tolist())
                else:
                    eta_err_vg.extend((em - tr).tolist()); fp_vg.extend(excl0[nulls].tolist())
    res = {}
    for n in names:
        E = np.array(err[n]); C = np.array(cov[n]); Wd = np.array(wid[n]); BE = np.array(berr[n])
        res[n] = dict(bias=float(np.abs(E.mean(0)).mean()), rmse=float(np.sqrt((E ** 2).mean())),
                      coverage=float(C.mean()), width=float(Wd.mean()),
                      bundle_rmse=float(np.sqrt((BE ** 2).mean())),
                      bundle_cov=float(np.array(bcov[n]).mean()) if bcov[n] else None,
                      best_correct=float(np.mean(best_ok[n])),
                      rmse_by_comp=np.sqrt((E ** 2).mean(0)).round(4).tolist())
    res["eta_rmse_horseshoe"] = float(np.sqrt(np.mean(np.square(eta_err_hs))))
    res["eta_rmse_vague"] = float(np.sqrt(np.mean(np.square(eta_err_vg))))
    res["null_interaction_false_pos_horseshoe"] = float(np.mean(fp_hs))
    res["null_interaction_false_pos_vague"] = float(np.mean(fp_vg))
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    t = time.time()
    if mode == "case":
        out = case_study()
        json.dump(out, open("case.json", "w"), indent=1)
    else:
        J, R = int(sys.argv[2]), int(sys.argv[3])
        out = sim_study(J, R, seed0=1000 * J)
        json.dump(out, open(f"sim_J{J}.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])
    print("secs", time.time() - t)
