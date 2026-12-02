"""
Bayesian Action-Component Modeling (BACM) of municipal road safety plans.
Stage 1: Empirical Bayes before-after estimate per plan (Hauer).
Stage 2: Bayesian component meta-regression with
  - hierarchical (family-pooled) component effects,
  - horseshoe-shrunk pairwise interactions,
  - plan-level heterogeneity tau.
Pure numpy/scipy Gibbs sampler (MH step for tau only).
"""
import numpy as np
from itertools import combinations
from scipy.optimize import minimize_scalar

COMP = ["AEB", "ISA", "SideGuard", "DirectVision/BSD", "Telematics",
        "DriverTraining", "Coaching", "RouteMgmt"]
FAMILY = np.array([0, 0, 0, 0, 0, 1, 1, 1])  # 0 = vehicle technology, 1 = fleet operation
K = len(COMP)
BETA_TRUE = np.array([-0.22, -0.18, -0.08, -0.12, -0.04, -0.05, -0.14, -0.07])
PAIRS = list(combinations(range(K), 2))
ETA_TRUE = {(4, 6): -0.10, (0, 1): +0.09, (5, 6): +0.05}  # synergy, redundancy, overlap
TAU_TRUE = 0.06
PHI = 0.15          # SPF over-dispersion (NB k)
YEARS = 3
TREND = 0.97        # comparison-group trend factor (known)


# ------------------------------------------------------------------ data
def simulate_plans(J, rng, p_none=0.2):
    """Generate J municipal plans with component coverage, crashes, RTM selection."""
    # SPF-predicted annual fleet crashes (fleet size heterogeneity)
    mu = np.exp(rng.normal(np.log(30), 0.6, size=J))
    lam = rng.gamma(1 / PHI, mu * PHI)                 # true site-level expected
    kb = rng.poisson(YEARS * lam)                      # before counts
    # RTM selection: cities with bad before-records adopt more components
    excess = np.log((kb + 1) / (YEARS * mu))
    X = np.zeros((J, K))
    none = rng.random(J) < p_none
    base_p = np.array([.45, .35, .40, .35, .50, .55, .35, .30])
    for j in range(J):
        if none[j]:
            continue
        pj = 1 / (1 + np.exp(-(np.log(base_p / (1 - base_p)) + 0.8 * excess[j])))
        adopt = rng.random(K) < pj
        if adopt[6]:          # coaching usually rides on telematics hardware
            adopt[4] = adopt[4] or rng.random() < 0.8
        if adopt[0] and rng.random() < 0.5:   # tech bundles (AEB with ISA)
            adopt[1] = True
        if not adopt.any():
            adopt[rng.integers(K)] = True
        X[j, adopt] = rng.uniform(0.3, 1.0, adopt.sum())   # fleet coverage share
    u = rng.normal(0, TAU_TRUE, J)
    lin = X @ BETA_TRUE + u
    for (a, b), v in ETA_TRUE.items():
        lin += v * X[:, a] * X[:, b]
    oa = rng.poisson(YEARS * lam * TREND * np.exp(lin))
    return dict(mu=mu, kb=kb, oa=oa, X=X, true_lin=lin - u)


def eb_stage1(d):
    """Hauer EB before-after: log effect and its variance per plan."""
    m = YEARS * d["mu"]
    w = 1 / (1 + PHI * m)
    eb = w * m + (1 - w) * d["kb"]
    var_eb = (1 - w) * eb
    pi = TREND * eb
    var_pi = TREND ** 2 * var_eb
    oa = d["oa"] + 0.5
    y = np.log(oa / pi) - 0.5 * var_pi / pi ** 2      # first-order bias correction
    s2 = 1 / oa + var_pi / pi ** 2
    return y, s2


# Mechanism-screened candidate interactions (shared target crash type or enabling dependency)
MECH_PAIRS = [(0, 1),  # AEB x ISA: both act on speed / front-to-rear conflicts (redundancy)
              (0, 3),  # AEB x direct vision/BSD: overlapping VRU detection
              (2, 3),  # side guard x direct vision: both target VRU side/turning crashes
              (3, 7),  # direct vision x route mgmt: both act on VRU exposure/turning conflicts
              (1, 6),  # ISA x coaching: both act on speeding behaviour
              (4, 6),  # telematics x coaching: enabling dependency (synergy)
              (5, 6)]  # training x coaching: overlapping behavioural channel


def interaction_design(X, min_co=8, candidates=None):
    """Keep candidate pairs co-deployed in >= min_co plans (identifiability rule)."""
    keep, cols = [], []
    for (a, b) in (PAIRS if candidates is None else candidates):
        if ((X[:, a] > 0) & (X[:, b] > 0)).sum() >= min_co:
            keep.append((a, b))
            cols.append(X[:, a] * X[:, b])
    Z = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return Z, keep


# ------------------------------------------------------------------ sampler
def inv_gamma(rng, shape, scale):
    return scale / rng.gamma(shape, 1.0, size=np.shape(scale))


def gibbs(y, s2, X, Z, rng, n_iter=4000, burn=1000, interactions="horseshoe",
          hier=True, A_omega=0.2, xi0=0.1, tau_sd=0.2, eta_sd=1.0):
    J, K_ = X.shape
    P = Z.shape[1] if interactions != "none" else 0
    W = np.column_stack([np.ones(J), X] + ([Z] if P else []))
    D = 1 + K_ + P
    theta = np.zeros(D)
    tau = 0.1
    mu_g = np.zeros(2)
    omega2, a_om = 0.04, 1.0
    lam2, nu = np.ones(P), np.ones(P)
    xi2, zeta = xi0 ** 2, 1.0
    keep = []
    for it in range(n_iter):
        # --- theta | rest (conjugate normal)
        prior_m = np.zeros(D)
        prior_v = np.empty(D)
        prior_v[0] = 1.0
        if hier:
            prior_m[1:1 + K_] = mu_g[FAMILY]
            prior_v[1:1 + K_] = omega2
        else:
            prior_v[1:1 + K_] = 1.0
        if P:
            prior_v[1 + K_:] = lam2 * xi2 if interactions == "horseshoe" else eta_sd ** 2
        wts = 1 / (s2 + tau ** 2)
        Q = (W.T * wts) @ W + np.diag(1 / prior_v)
        b = (W.T * wts) @ y + prior_m / prior_v
        L = np.linalg.cholesky(Q)
        mean = np.linalg.solve(Q, b)
        theta = mean + np.linalg.solve(L.T, rng.standard_normal(D))
        beta = theta[1:1 + K_]
        # --- family means and pooling scale (half-Cauchy via IG mixture)
        if hier:
            for g in (0, 1):
                bg = beta[FAMILY == g]
                v = 1 / (len(bg) / omega2 + 1 / 0.25)
                mu_g[g] = rng.normal(v * bg.sum() / omega2, np.sqrt(v))
            ss = ((beta - mu_g[FAMILY]) ** 2).sum()
            omega2 = inv_gamma(rng, (K_ + 1) / 2, 1 / a_om + ss / 2)
            a_om = inv_gamma(rng, 1.0, 1 / A_omega ** 2 + 1 / omega2)
        # --- horseshoe (Makalic & Schmidt 2016)
        if P and interactions == "horseshoe":
            eta = theta[1 + K_:]
            lam2 = inv_gamma(rng, 1.0, 1 / nu + eta ** 2 / (2 * xi2))
            nu = inv_gamma(rng, 1.0, 1 + 1 / lam2)
            xi2 = inv_gamma(rng, (P + 1) / 2, 1 / zeta + (eta ** 2 / lam2).sum() / 2)
            zeta = inv_gamma(rng, 1.0, 1 / xi0 ** 2 + 1 / xi2)
        # --- tau | rest : RW-MH on log tau, half-normal prior
        r = y - W @ theta

        def logp(t):
            v = s2 + t ** 2
            return -0.5 * (np.log(v) + r ** 2 / v).sum() - 0.5 * (t / tau_sd) ** 2 + np.log(t)
        prop = tau * np.exp(0.3 * rng.standard_normal())
        if np.log(rng.random()) < logp(prop) - logp(tau):
            tau = prop
        if it >= burn:
            keep.append(np.concatenate([theta, [tau]]))
    return np.array(keep)


def freq_additive(y, s2, X):
    """Frequentist random-effects additive CNMA (REML tau^2, WLS)."""
    W = np.column_stack([np.ones(len(y)), X])

    def neg_reml(t2):
        v = s2 + t2
        Wt = W.T / v
        A = Wt @ W
        b = np.linalg.solve(A, Wt @ y)
        r = y - W @ b
        return 0.5 * (np.log(v).sum() + np.linalg.slogdet(A)[1] + (r ** 2 / v).sum())
    t2 = minimize_scalar(neg_reml, bounds=(0, 1), method="bounded").x
    v = s2 + t2
    A = (W.T / v) @ W
    cov = np.linalg.inv(A)
    b = cov @ ((W.T / v) @ y)
    return b[1:], np.sqrt(np.diag(cov))[1:], np.sqrt(t2)


def rhat(chains):
    """Split-free Gelman-Rubin over m chains (array m x n x p)."""
    m, n, _ = chains.shape
    cm = chains.mean(1)
    B = n * cm.var(0, ddof=1)
    Wv = chains.var(1, ddof=1).mean(0)
    return np.sqrt(((n - 1) / n * Wv + B / n) / Wv)
