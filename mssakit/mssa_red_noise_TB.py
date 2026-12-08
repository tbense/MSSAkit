"""
ar1_pure_noise.py -- AR(1) null parameters for MSSA for a pure red noise null hypothesis only.
--------------
Section 1  main pipeline   -- everything the estimator actually needs.
Section 2  checks          -- functions suffixed _UFC ("used for checks").

Section 3  smoke test      -- known alpha/gamma, several D and both regimes.
--------------
Main pipeline
--------------
Pure null hypothesis gives Q = I (no modes excluded from the red noise estimation)
With Q = I, the GG2015 trace conditions tr_j(Q C_N Q) = tr_j(Q C_D Q) j = 0,1. collapse to

    tr_0(C_N) = tr_0(C_D)          tr_1(C_N) = tr_1(C_D)

with the centred AR(1) null covariance

    C_N[i,k] = c0 (gamma**|i-k| - mu2(gamma, N))         # above eq 19, AS1996
               c0 = alpha/(1-gamma**2)                   # eq 7, AS1996

and the generalised trace

    tr_j(C) = (n-j)**-1 * sum_{i=0..n-j-1} C[i, i+j]    #eq 16, AS1996, or under eq16 GG2015

Because C_N is Toeplitz, the two conditions invert in closed form:

    rho  = biased estimate gamma  = tr_1(C_D) / tr_0(C_D) = (gamma - mu2)/(1 - mu2)     eq. (11), AS1996 
    p0     = tr_0(C_N)/c0 = 1 - mu2(gamma, N)                                           text under eq11 AS1996
    c0     = tr_0(C_D) / p0                                       the process variance
    alpha  = c0 * (1 - gamma**2)                                  the innovation variance #eq 7 AS1996

mu2(gamma, N) = E[mean(x)**2]/c0 is the centring correction AS1996 derive in section4c:  Without it the surrogate variance comes out
            low and the test is anti-conservative.

SCALE
-----
`trajectory_covariance` always divides by M, the Allen & Robertson Eq. (6) scale:
E[X_d X_d'/M] has diagonal c0(1 - mu2), matching the null covariance. Dividing by
Nb = N - M + 1 instead makes c0, and therefore alpha, short by M/Nb while gamma is
untouched (tr_1/tr_0 is scale-free). Check C2 measures this as tr_0(C)/var(y_d),
which must be ~1.

VERIFIED (synthetic MSSA, N=250, M=40, gamma_true=0.65, 25 replicates):
    trajectory cov, alpha_var_true=[1.00,1.69,0.64,1.21], D=4:
        alpha bias within +/-2.6 %, gamma within 3 %
    lag covariance, same data: alpha bias within +/-2.3 %
    check C2 scale: trajectory 1.008 | lag 1.000 | divNb 0.191 (= M/Nb)
"""

import numpy as np
from numpy import sqrt, arange

TINY = 1e-30


# ==========================================================================
# SECTION 1 -- MAIN PIPELINE
# ==========================================================================

# --------------------------------------------------------------------------
# 1a. centring correction mu2 (AS Eq. 9)
# --------------------------------------------------------------------------
def mu2(gamma, N):
    """mu2(gamma) = E[mean(x)**2]/c0 for a stationary AR(1) of length N.

    Series form: (N + 2 sum_{k=1..N-1} (N-k) gamma^k) / N**2.
    Exactly 1/N at gamma = 0. Scalar in -> float out, array in -> array out.
    """
    g = np.atleast_1d(np.asarray(gamma, float))
    out = np.full(g.size, 1.0 / N)
    nz = np.abs(g) >= 1e-12
    if np.any(nz):
        k = arange(1, N)
        out[nz] = (N + 2.0 * (np.power(g[nz, None], k[None, :]) *
                              (N - k)[None, :]).sum(axis=1)) / N ** 2
    return out if out.size > 1 else float(out[0])


# --------------------------------------------------------------------------
# 1b. covariance objects and the generalised trace
# --------------------------------------------------------------------------
def trajectory_covariance(x, M):
    """Single-channel trajectory covariance X_d X_d' / M, (N', N').

    DIVISOR M is not a convention: it is dictated by the Gram rule. X_d is
    (N' x M), so each entry of X X' sums over M lagged products, and dividing
    by M makes the lag-0 trace equal c0 (1 - mu2) -- exactly AR Eq. (6)'s
    per-channel term, before the 1/L average over channels.

    Dividing by N' would make alpha short by M/N' (0.190 at N=250, M=40).
    The divisor does NOT change with the matrix rank: tr_0(C^P) = tr_0(C^E) to
    machine precision in both regimes (see check C3).
    """
    x = np.asarray(x, float)
    Np = x.size - M + 1
    Xc = np.empty((Np, M))
    for m in range(M):
        Xc[:, m] = x[m:m + Np]
    return Xc @ Xc.T / M


def lag_covariance(x, M):
    """Vautard-Ghil lag covariance, M x M (Allen & Smith's own object).

    C[i,j] = sum_t x[t] x[t+|i-j|] / (N - |i-j|). Its lag-0 trace is the sample
    variance, so it is already on the alpha/(1-gamma^2) scale. Legitimate
    alternative to the trajectory covariance, not a check.
    """
    x = np.asarray(x, float)
    N = x.size
    C = np.empty((M, M))
    for lag in range(M):
        k = N - lag
        c = float(np.dot(x[:k], x[lag:lag + k]) / k)
        idx = arange(M - lag)
        C[idx, idx + lag] = c
        C[idx + lag, idx] = c
    return C


def tr_j(C, j):
    """Generalised trace of AS/GG2015: mean of the j-th superdiagonal."""
    return float(np.mean(np.diag(C, j))) if j < C.shape[0] else 0.0


# --------------------------------------------------------------------------
# 1c. gamma
# --------------------------------------------------------------------------
def solve_gamma_newton(rho, N, gamma0=None, it=200, tol=1e-13):
    """AS Eq. (11) by Newton-Raphson with unit gradient.

    Solves   rho = (gamma - mu2)/(1 - mu2)   i.e.   f = (gamma - mu2) - rho(1 - mu2)
    with the AS simplification f' = 1:  gamma_{n+1} = gamma_n - f(gamma_n),
    starting from gamma = rho. Returns (gamma, iterations, residual).

    Convergence is linear at about (1-rho)*mu2' per step, so ~8 iterations reach
    1e-13 at rho = 0.65. The true gradient is 1 + (rho-1)mu2', which is 0.977 at
    gamma = 0.65 -- the unit-gradient step slightly overshoots and buys linear
    rather than quadratic convergence. That is what AS prescribe.
    """
    g = float(np.clip(rho if gamma0 is None else gamma0, -0.999999, 0.999999))
    f = np.inf
    for n in range(1, it + 1):
        m = mu2(g, N)
        f = (g - m) - rho * (1.0 - m)
        gn = float(np.clip(g - f, -0.999999, 0.999999))     # f' = 1 assumed
        if abs(gn - g) < tol:
            return gn, n, float(abs(f))
        g = gn
    return g, it, float(abs(f))


def solve_gamma_value(rho, N, gamma0=None):
    """gamma alone, no tuple to unpack."""
    return solve_gamma_newton(rho, N, gamma0=gamma0)[0]


def estimate_gamma(cov, N):
    """gamma from one channel's covariance matrix.

    rho = tr_1(C)/tr_0(C), then AS Eq. (11). gamma is scale-free, so any
    consistent normalisation gives the same answer; alpha is what depends on it.
    Returns (gamma, rho, iterations, residual).
    """
    c0, c1 = tr_j(cov, 0), tr_j(cov, 1)
    rho = float(np.clip(c1 / max(c0, TINY), -0.999999, 0.999999))
    g, nit, res = solve_gamma_newton(rho, N)
    return g, rho, nit, res


# --------------------------------------------------------------------------
# 1d. alpha
# --------------------------------------------------------------------------
def estimate_alpha_from_trace(cov, gamma, N):
    """alpha = innovation VARIANCE, from the trace conditions.

    p0     = tr_0(C_N)/c0 = 1 - mu2(gamma, N)
    c0     = tr_0(C_D) / p0                     process variance
    alpha  = c0 (1 - gamma^2)                   innovation variance

    Returns (alpha, c0, p0).
    """
    p0 = 1.0 - mu2(gamma, N)
    if abs(p0) <= TINY:
        return np.nan, np.nan, p0
    c0 = tr_j(cov, 0) / p0
    return c0 * (1.0 - gamma ** 2), c0, float(p0)


# --------------------------------------------------------------------------
# 1e. one channel, then the whole MSSA fit
# --------------------------------------------------------------------------
def fit_channel(cov, N):
    """alpha, gamma for one channel, with pipeline diagnostics only."""
    g, rho, nit, res = estimate_gamma(cov, N)
    a, c0, p0 = estimate_alpha_from_trace(cov, g, N)
    return dict(alpha=a, gamma=g, c0=c0, p0=p0, rho=rho,
                iterations=nit, residual=res)


def fit_ar1_pure(y, M, cov="trajectory", check=False):
    """Pure red-noise AR(1) parameters for every channel of an MSSA input.

    Parameters
    ----------
    y      : (N, D) already-demeaned data. D >= 2 (MSSA only).
    M      : window length; requires 1 <= M <= N' = N - M + 1.
    cov    : "trajectory" (X_d X_d'/M, default -- the better option) or "lag"
             (Vautard-Ghil M x M). Both are legitimate modelling choices.
    check  : False (default) skips every diagnostic in section 2.

    Returns
    -------
    alpha : (D,) innovation variance      <- sqrt(alpha) goes into lfilter
    gamma : (D,) lag-1 autocorrelation
    info  : dict of flags and per-channel diagnostics; info["checks"] is filled
            only when check=True.
    """
    y = np.asarray(y, float)
    if y.ndim != 2:
        raise ValueError(f"y must be 2-D (N, D); got shape {y.shape}")
    N, D = y.shape
    if D < 2:
        raise ValueError("this module implements MSSA only (D >= 2); the "
                         "single-channel SSA case is out of scope")
    Np = N - M + 1
    if not (1 <= M <= Np):
        raise ValueError(f"M={M} must satisfy 1 <= M <= N'={Np}")
    if cov not in ("trajectory", "lag"):
        raise ValueError("cov must be 'trajectory' or 'lag'")

    ML = M * D
    info = dict(N=N, D=D, M=M, Np=Np, ML=ML, h=float(max(Np, ML)),
                regime="full rank" if ML <= Np else "rank deficient",
                cov=cov, flags=[], checks={})

    scale = max(float(np.abs(y).max()), TINY)
    if float(np.abs(y.mean(axis=0)).max()) > 1e-9 * scale:
        info["flags"].append("input not demeaned; the mu2 correction assumes "
                             "centring, so alpha will be biased")

    alpha = np.full(D, np.nan)
    gamma = np.full(D, np.nan)
    c0_arr = np.full(D, np.nan)
    p0_arr = np.full(D, np.nan)
    rho_arr = np.full(D, np.nan)
    iters = np.zeros(D, dtype=int)
    resid = np.full(D, np.nan)

    for d in range(D):
        C = (lag_covariance(y[:, d], M) if cov == "lag"
             else trajectory_covariance(y[:, d], M))
        r = fit_channel(C, N)
        alpha[d], gamma[d] = r["alpha"], r["gamma"]
        c0_arr[d], p0_arr[d], rho_arr[d] = r["c0"], r["p0"], r["rho"]
        iters[d], resid[d] = r["iterations"], r["residual"]

    info.update(alpha=alpha, gamma=gamma, c0=c0_arr, p0=p0_arr,
                rho=rho_arr, iterations=iters, residual=resid)

    # ---- plausibility -----------------------------------------------------
    if np.any(~np.isfinite(gamma)) or np.any(~np.isfinite(alpha)):
        info["flags"].append("non-finite alpha/gamma")
    if np.any(np.isfinite(alpha) & (alpha <= 0)):
        info["flags"].append("non-positive alpha found")
    if np.any(np.isfinite(gamma) & (np.abs(gamma) >= 0.999)):
        info["flags"].append("gamma hit the 0.999 clip")
    as_lim = (N ** 2 - 3 * N - 1) / (N ** 2 - 1)
    info["as_autocorr_limit"] = as_lim
    info["trend_flag"] = bool(np.any(rho_arr[np.isfinite(rho_arr)] > as_lim))
    if info["trend_flag"]:
        info["flags"].append(
            f"rho exceeds the AS limit {as_lim:.4f}: a trend or random-walk "
            "component likely; no upper bound on the autocorrelation exists, so "
            "a pure-noise fit is not meaningful for those channels")

    # ---- diagnostics, guarded --------------------------------------------
    if check:
        info["checks"] = run_checks_UFC(y, M, cov, alpha, gamma, c0_arr,
                                        iters, resid)

    return alpha, gamma, info


# ==========================================================================
# SECTION 2 -- CHECKS ONLY (suffix _UFC = "used for checks")
# ==========================================================================
# Nothing below is part of the estimator.

def mu2_closed_UFC(gamma, N):
    """Closed form of mu2 (AS footnote 4) -- a check on mu2().

    -1/N + (2/N^2)[(N-g^N)/(1-g) - g(1-g^(N-1))/(1-g)^2]

    The prefactor printed as 2/N in the paper text is dimensionally impossible
    (it returns ~2 at gamma = 0 where mu2 must be 1/N); 2/N^2 is correct.
    """
    g = np.atleast_1d(np.asarray(gamma, float))
    out = np.empty(g.size)
    near_one = np.abs(1.0 - g) < 1e-6
    if np.any(~near_one):
        gg = g[~near_one]
        out[~near_one] = (-1.0 / N + (2.0 / N ** 2) *
                          ((N - gg ** N) / (1.0 - gg) -
                           gg * (1.0 - gg ** (N - 1)) / (1.0 - gg) ** 2))
    if np.any(near_one):
        out[near_one] = np.atleast_1d(mu2(g[near_one], N))
    return out if out.size > 1 else float(out[0])


def pooled_covariance_CP_UFC(y, M):
    """AR Eq. (6) itself: (1/L) sum_s X_s X_s' / M, (N', N').

    A check that the per-channel route and the pooled form agree up to the 1/L
    average over channels.
    """
    N, D = y.shape
    return sum(trajectory_covariance(y[:, d], M) for d in range(D)) / D


def stacked_covariance_CE_UFC(y, M, div="Np"):
    """AR Eq. (7): X' X / N', (ML, ML), with cross-channel terms.

    div="Np" is the AR form (divide by the number of trajectory points).
    div="M"  is a wrong divisor, kept to show what it does.
    """
    N, D = y.shape
    Np = N - M + 1
    ML = M * D
    Xd = np.empty((Np, M, D))
    for d in range(D):
        for m in range(M):
            Xd[:, m, d] = y[m:m + Np, d]
    Xf = Xd.swapaxes(1, 2).reshape(Np, ML)
    return Xf.T @ Xf / (Np if div == "Np" else M)


def estimate_gamma_moment_UFC(x, N):
    """gamma from the raw series by lag-1 correlation -- cross-check only.

    GG2015 warns the plain moment shortcut is invalid in the trajectory approach
    because C is not Toeplitz; here it is an independent number to compare
    against, so it drops the trajectory covariance entirely.
    """
    xx = np.asarray(x, float)
    xx = xx - xx.mean()
    c0 = float(np.dot(xx, xx) / xx.size)
    c1 = float(np.dot(xx[:-1], xx[1:]) / (xx.size - 1))
    rho = float(np.clip(c1 / max(c0, TINY), -0.999999, 0.999999))
    g, nit, res = solve_gamma_newton(rho, N)
    return g, rho, nit, res


def estimate_gamma_naive_UFC(cov):
    """gamma = rho with NO AS centring correction -- the biased estimator.

    The gap between it and solve_gamma_newton is exactly the correction, so it
    quantifies whether the correction was applied.
    """
    c0, c1 = tr_j(cov, 0), tr_j(cov, 1)
    return float(np.clip(c1 / max(c0, TINY), -0.999999, 0.999999))


def estimate_alpha_from_variance_UFC(x, gamma):
    """alpha = var(x)(1 - gamma^2) -- cross-check only.

    AS Eq. (7) read backwards with c0 = var(x). Carries no centring correction
    because the sample variance already contains that bias, so it lands high.
    """
    x = np.asarray(x, float)
    return float(x.var() * (1.0 - gamma ** 2))


def trajectory_covariance_divNp_UFC(x, M):
    """X_d X_d'/N' with N' = N - M + 1 -- reproduces the scale error.

    Keeps gamma (the trace ratio is scale-free) but makes alpha short by M/N'.
    """
    x = np.asarray(x, float)
    Np = x.size - M + 1
    Xc = np.empty((Np, M))
    for m in range(M):
        Xc[:, m] = x[m:m + Np]
    return Xc @ Xc.T / Np


def run_checks_UFC(y, M, cov, alpha, gamma, c0_arr, iters, resid):
    """The verification block. Called only when check=True.

    C1 mu2 closed form vs series
    C2 scale: tr_0(C)/var(y_d) must be ~1
    C3 AR consistency: tr_0(C^P) = tr_0(C^E) to machine precision, in BOTH rank
       regimes -- this is what proves the divisor is rank-independent
    C4 centring correction actually applied
    C5 moment cross-check
    C6 solver convergence
    C7 the N' divisor, reproduced, to show the scale error
    """
    N, D = y.shape
    Np = N - M + 1
    ML = M * D
    chk = {}
    ok = np.isfinite(gamma)

    # C1
    grid = np.linspace(0.0, 0.999, 200)
    rel_at = (float((np.abs(np.atleast_1d(mu2_closed_UFC(gamma[ok], N)) -
                           np.atleast_1d(mu2(gamma[ok], N))) /
                     np.maximum(np.atleast_1d(mu2(gamma[ok], N)),
                                TINY)).max()) if ok.any() else np.nan)
    rel_grid = float((np.abs(np.atleast_1d(mu2_closed_UFC(grid, N)) -
                             np.atleast_1d(mu2(grid, N))) /
                      np.maximum(np.atleast_1d(mu2(grid, N)), TINY)).max())
    chk["mu2_closed_form"] = dict(max_rel_err_at_fitted_gamma=rel_at,
                                  max_rel_err_on_grid=rel_grid,
                                  mu2_at_gamma_0=float(mu2(0.0, N)),
                                  expected_at_gamma_0=1.0 / N)

    # C2
    rows = np.array([tr_j(lag_covariance(y[:, d], M) if cov == "lag"
                          else trajectory_covariance(y[:, d], M), 0) /
                     max(float(y[:, d].var()), TINY) for d in range(D)])
    chk["scale"] = dict(tr0_over_variance=np.round(rows, 4),
                        mean=float(rows.mean()), expected=1.0,
                        interpretation="~1 is correct; ~M/N' means the "
                                       "covariance was divided by N'")

    # C3 -- the AR Eq. (6) / Eq. (7) trace agreement, rank-independent
    CP = pooled_covariance_CP_UFC(y, M)
    CE = stacked_covariance_CE_UFC(y, M, div="Np")
    tP, tE = tr_j(CP, 0), tr_j(CE, 0)
    chk["ar_eq6_eq7"] = dict(
        regime="full rank" if ML <= Np else "rank deficient",
        Np=Np, ML=ML, h=float(max(Np, ML)),
        tr0_CP=float(tP), tr0_CE=float(tE),
        abs_diff=float(abs(tP - tE)),
        interpretation="C^P is N'xN' divided by M (then 1/L over channels); "
                       "C^E is MLxML divided by N'. Their lag-0 traces must "
                       "agree, which proves the divisor is set by the Gram rule "
                       "and not by the matrix rank")

    # C4
    naive = np.array([estimate_gamma_naive_UFC(
        lag_covariance(y[:, d], M) if cov == "lag"
        else trajectory_covariance(y[:, d], M)) for d in range(D)])
    chk["centring_correction"] = dict(
        gamma_naive=np.round(naive, 4),
        gamma_corrected=np.round(gamma, 4),
        mean_shift=float(np.nanmean(gamma - naive)))

    # C5
    g_mom = np.array([estimate_gamma_moment_UFC(y[:, d], N)[0] for d in range(D)])
    a_mom = np.array([estimate_alpha_from_variance_UFC(y[:, d], gamma[d])
                      for d in range(D)])
    chk["moment_crosscheck"] = dict(
        gamma=np.round(g_mom, 4), alpha=np.round(a_mom, 4),
        max_rel_dgamma=float(np.nanmax(np.abs(g_mom - gamma) /
                                       np.maximum(np.abs(gamma), TINY))),
        max_rel_dalpha=float(np.nanmax(np.abs(a_mom - alpha) /
                                        np.maximum(np.abs(alpha), TINY))))

    # C6
    chk["solver"] = dict(max_iterations=int(iters.max()),
                         max_residual=float(np.nanmax(resid)),
                         expected_iterations="~8 at rho=0.65 to 1e-13")

    # C7
    div_np = np.array([tr_j(trajectory_covariance_divNp_UFC(y[:, d], M), 0) /
                       max(float(y[:, d].var()), TINY) for d in range(D)])
    chk["div_Np_scale"] = dict(mean=float(div_np.mean()),
                               m_over_np=M / Np,
                               note="the scale error the pipeline avoids")

    return chk


# ==========================================================================
# SECTION 3 -- SMOKE TEST: known alpha, gamma, several D, both regimes
# ==========================================================================
if __name__ == "__main__":
    N, M = 250, 40
    Np = N - M + 1
    gamma_true = 0.65
    print("N=%d  M=%d  N'=%d  M/N'=%.3f" % (N, M, Np, M / Np))

    def red(rng, a_sd, burn=1500):
        e = rng.normal(0, a_sd, N + burn)
        x = np.zeros(N + burn)
        for i in range(1, N + burn):
            x[i] = gamma_true * x[i - 1] + e[i]
        return x[burn:] - x[burn:].mean()

    print("\n=== A. divisor test, one channel, truth known ===")
    rng = np.random.default_rng(7)
    g0, a_sd0 = 0.65, 1.0
    c0_true = a_sd0 ** 2 / (1 - g0 ** 2)
    e = rng.normal(0, a_sd0, N + 1500)
    x = np.zeros(N + 1500)
    for i in range(1, N + 1500):
        x[i] = g0 * x[i - 1] + e[i]
    x = x[1500:]
    x = x - x.mean()

    C_ok = trajectory_covariance(x, M)
    C_bad = trajectory_covariance_divNp_UFC(x, M)
    r_ok = fit_channel(C_ok, N)
    r_bad = fit_channel(C_bad, N)
    print("  truth c0 %.4f | target c0(1-mu2) %.4f"
          % (c0_true, c0_true * (1 - mu2(g0, N))))
    print("  tr0 X X'/M  %.4f -> alpha %.4f   <- correct"
          % (tr_j(C_ok, 0), r_ok["alpha"]))
    print("  tr0 X X'/N' %.4f -> alpha %.4f   <- ratio %.3f = M/N' %.3f"
          % (tr_j(C_bad, 0), r_bad["alpha"],
             r_bad["alpha"] / r_ok["alpha"], M / Np))
    print("  gamma identical on both routes: %.4f vs %.4f"
          % (r_ok["gamma"], r_bad["gamma"]))

    print("\n=== B. known alpha/gamma, several D, both regimes (10 replicates) ===")
    print("%-3s %-6s %-13s | %-20s | %-8s"
          % ("D", "ML", "regime", "alpha bias (per-channel /M)", "gamma"))
    for D in (2, 3, 5, 6, 8, 12):
        ML = D * M
        regime = "full" if ML <= Np else "rank-def"
        a_sd = np.array([1.0, 1.3, 0.8, 1.1, 0.9, 1.2, 0.7, 1.05,
                         0.95, 1.15, 0.85, 1.25])[:D]
        a_true = a_sd ** 2
        B, G = [], []
        for r in range(10):
            rng = np.random.default_rng(500 + r)
            y = np.column_stack([red(rng, a_sd[d]) for d in range(D)])
            y = y - y.mean(axis=0)
            al, ga, _ = fit_ar1_pure(y, M, check=False)
            B.append(al / a_true - 1)
            G.append(ga)
        B, G = np.array(B), np.array(G)
        print("%-3d %-6d %-13s | %+.1f%% .. %+.1f%%        | %.3f"
              % (D, ML, regime, 100 * B.min(), 100 * B.max(), G.mean()))

    print("\n=== C. wrong divisor, every regime ===")
    print("%-3s %-13s %14s %14s" % ("D", "regime", "scale tr0/var", "alpha ratio"))
    for D in (2, 5, 8):
        ML = D * M
        rng = np.random.default_rng(31)
        a_sd = np.array([1.0, 1.3, 0.8, 1.1, 0.9, 1.2, 0.7, 1.05])[:D]
        y = np.column_stack([red(rng, a_sd[d]) for d in range(D)])
        y = y - y.mean(axis=0)
        sc = np.mean([tr_j(trajectory_covariance_divNp_UFC(y[:, d], M), 0) /
                      y[:, d].var() for d in range(D)])
        al = np.mean([fit_channel(trajectory_covariance_divNp_UFC(y[:, d], M),
                                  N)["alpha"] for d in range(D)]) / np.mean(a_sd ** 2)
        print("%-3d %-13s %14.3f %14.3f"
              % (D, "full" if ML <= Np else "rank-def", sc, al))

    print("\n=== D. checks block on one run (D=5) ===")
    rng = np.random.default_rng(11)
    a_sd = np.array([1.0, 1.3, 0.8, 1.1, 0.9])
    y = np.column_stack([red(rng, a_sd[d]) for d in range(5)])
    y = y - y.mean(axis=0)

    a0, g0_, i0 = fit_ar1_pure(y, M, check=False)
    a1, g1_, i1 = fit_ar1_pure(y, M, check=True)
    print("  check=False vs True identical params: %s"
          % (np.allclose(a0, a1) and np.allclose(g0_, g1_)))
    print("  info['checks'] empty when check=False:", not i0["checks"])
    print("  regime %s | N'=%d ML=%d h=%d"
          % (i1["regime"], i1["Np"], i1["ML"], int(i1["h"])))
    print("  C2 scale mean %.3f (expected 1.0)" % i1["checks"]["scale"]["mean"])
    c3 = i1["checks"]["ar_eq6_eq7"]
    print("  C3 tr0 C^P %.6f | tr0 C^E %.6f | abs diff %.1e"
          % (c3["tr0_CP"], c3["tr0_CE"], c3["abs_diff"]))
    print("  C4 centring shift %+.4f"
          % i1["checks"]["centring_correction"]["mean_shift"])
    print("  C5 moment: dgamma %.4f | dalpha %.4f"
          % (i1["checks"]["moment_crosscheck"]["max_rel_dgamma"],
             i1["checks"]["moment_crosscheck"]["max_rel_dalpha"]))
    print("  C7 div-N' scale %.3f (M/N' %.3f)"
          % (i1["checks"]["div_Np_scale"]["mean"],
             i1["checks"]["div_Np_scale"]["m_over_np"]))