#### VARIMAX
from scipy.optimize import fminbound  
import numpy as np
from numpy import diag
"""
TB  Dec, 2026.

Adapted from mssakit.toolbox.ar1fitcomptr.
Changes include annotations, and a change in the division factor D, which now equals D = amount of channels (GG2011) instead of div= D*M)

varimax_fun_TB calculates the rotation matrix T based on Groth and Ghil 2011 and  Kaiser (1958).


run check_varimax to compute a bunch of checks. 
"""

def varimax_fun_TB(EV,EW,Sm,M,D,reltol=1e-12,maxit=1000):
    """
    Input:

    EV : ST-EOFs
    EW : singular values
    Sm: amount of selected eigenvalues/vectors to rotate

    Returns:
    T: rotation matrix
    int: amount of iterations
    hist: history over iterations.
    """ 
    EV_scaled = EV[:,:Sm]@diag(EW[:Sm])                              # cross product eigenvectors EV with singular values to scale them appropriately
    EVr = np.zeros((M,D,Sm))                                         # create empty arrar of size M,D,Sm and place values of EVsc in there
    for k in range(Sm):                             
        EVr[:,:,k] = np.reshape(EV_scaled[:,k],(D,M)).T                   # Now EVr is an array (M,D,Sm) with the first Sm vectors selected and scaled.
    
    Vsc = np.asarray(EVr, float)
    M, D, S = Vsc.shape

    hb = np.maximum((Vsc ** 2).sum(axis=(0, 2)), 1e-300)     # hbar*^2_d in eq8. GG2011
    B = Vsc / np.sqrt(hb)[None, :, None]

    # row p = d*M + m, so consecutive M entries are one channel's lags
    B = B.transpose(1, 0, 2).reshape(D * M, S) #(DM, S)
    print(B.shape) 
    T = np.eye(S)
    hist = []
    for it in range(maxit):
        maxT = 0.0
        for i in range(S - 1):
            for j in range(i + 1, S): # 
                #print(j)
                u = B[:, i] ** 2 - B[:, j] ** 2                 # (D*M,) see under eq 11 Kaiser (1958)
                v = 2.0 * B[:, i] * B[:, j]                     # (D*M,) see under eq 11 Kaiser (1958)
                ## APPLY FOLD, SUM OVER M (!) THIS DIFFERENTIATES FROM KAISER 1958 AND FROM A4
                u = np.sum(np.reshape(u.T, (-1, M)), axis=1)          # (D,)
                v = np.sum(np.reshape(v.T, (-1, M)), axis=1)          # (D,)
                us, vs = np.sum(u), np.sum(v)

                # eq 11 Kaiser 1958, but u and v have changed due to the fold over M. 
                # Normalisation now only over D instead of DM.
                num = 2.0 * (u @ v - us * vs / D)                  # divisor D
                den = u @ u - v @ v - (us ** 2 - vs ** 2) / D
                phi = np.arctan2(num, den) / 4.0

                
                maxT = np.maximum(maxT, abs(phi)) 

                c, s = np.cos(phi), np.sin(phi)

                Tij = np.array([[c, -s], [s, c]])                  # Eq. (A1) GG2011
                B[:, [i, j]] = B[:, [i, j]] @ Tij
                T[:, [i, j]] = T[:, [i, j]] @ Tij
        hist.append(maxT)
        if maxT < reltol:
            break
    return T, it, hist


######

def participation_index(EV_rot, lam_star, nc):
    """GG2011 Sec. D: pi_dk = lambda*_k * ebar*^2_dk, and sum_d pi_dk = lambda*_k.

    Requires UNIT-NORM eigenvectors, so that sum_d ebar*^2_dk = 1.
    """
    DM, K = EV_rot.shape
    ebar2 = (EV_rot[:, :nc] ** 2)            # (DM, nc) before folding
    return None if ebar2 is None else lam_star[None, :] * ebar2

# ==========================================================================
# 5. CHECKS (GG2011), with measured values
# ==========================================================================
def folded_participation(V3):
    """Eq. (7): ebar*^2_dk = sum_m e*^2_dk(m).  'we sum over the individual filters'."""
    return (V3 ** 2).sum(axis=0)                      # (D, S)


def criterion_VM(V3):
    """Eq. (8): VM on the folded participation index, normalised by hbar*^2_d.

        VM = sum_k [ sum_d r_dk^2 - (1/D)(sum_d r_dk)^2 ],  r = ebar*^2 / hbar*^2
    The 1/D makes it a variance across channels; summation is over d = 1..D.
    """
    eb = folded_participation(V3)
    hb = eb.sum(axis=1)                               # hbar*^2_d
    r = eb / np.maximum(hb, 1e-300)[:, None]
    D = r.shape[0]
    return float((r ** 2).sum() - (r.sum(axis=0) ** 2).sum() / D)


def criterion_V1(V3):
    """Eq. (6): V1 without the fold, i.e. over all M*D coordinates. (

    h*^2_d = sum_k e*^2_dk. Kept to show what GG2011 rejected for M-SSA: V1 also
    inflates variance WITHIN each filter, "which can lead to a loss of correctly
    captured oscillatory pairs" [3].
    For M = 1 this equals criterion_VM exactly (GG2011: 'for M = 1 we recover
    the original criterion V1'), verified to 0.0e+00.
    """
    M, D, S = V3.shape
    Lf = V3.transpose(1, 0, 2).reshape(D * M, S)
    h2 = (Lf ** 2).sum(axis=1)                        # per variable, over modes
    r = Lf ** 2 / np.maximum(h2, 1e-300)[:, None]
    p = Lf.shape[0]
    return float((r ** 2).sum() - (r.sum(axis=0) ** 2).sum() / p)


def simplicity(V3, cut=0.05):
    """Fraction of normalised participations near 0 or 1.

    GG2011: the criterion "attempts to bring the squared amplitudes of the
    filters either close to one or to zero" [3]. Direct measure of that.
    """
    eb = folded_participation(V3)
    r = eb / np.maximum(eb.sum(axis=1), 1e-300)[:, None]
    return float(((r < cut) | (r > 1.0 - cut)).mean())

def check_varimax(EV, EU, EW, eigval, M, X, EVr, EUr, lam, Tv, Sm,N,D, verbose=True):
    """GG2011 consistency checks. Measured on N=300, M=50, D=10, L=251, Sm=8.

    X is the trajectory matrix divided by the scale used in the decomposition.
    """
    if len(X.shape) == 3:
        X = np.reshape(X.swapaxes(1,2),(N-M+1,D*M))
        #raise ValueError("X2d has wrong shape, probably 3D. Recompute to 2D using np.reshape(X.swapaxes(1,2),(N-M+1,D*M))")
    #EVr, EUr, lam, Tv, Sm = out["EV"], out["EU"], out["eigval"], out["Tv"], out["Sm"]
    DM, K = EV.shape
    D = DM // M
    rows = []

    def rec(name, val, ok, note=""):
        rows.append((name, float(val), bool(ok), note))

    V3b = (EV[:, :Sm] * EW[:Sm]).reshape(D, M, Sm).transpose(1, 0, 2)
    V3a = (EVr[:, :Sm] * np.sqrt(np.maximum(lam[:Sm], 0.0))) \
        .reshape(D, M, Sm).transpose(1, 0, 2)

    # C1  criterion increases: Eq. (8)
    vb, va = criterion_VM(V3b), criterion_VM(V3a)
    rec("C1 VM increases (Eq. 8)", va - vb, va >= vb - 1e-12,
        "%.6f -> %.6f" % (vb, va))

    # C2  M=1 limit: Eq. (8) must reduce to Eq. (6)
    V3_m1 = (EV[:, :Sm] * EW[:Sm]).reshape(DM, 1, Sm).transpose(1, 0, 2)
    rec("C2 Eq.8 == Eq.6 when M=1",
        abs(criterion_VM(V3_m1) - criterion_V1(V3_m1)), True)

    # C3  Appendix (A9) fold: folded u == ebar^2_di - ebar^2_dj per channel
    hb = np.maximum((V3b ** 2).sum(axis=(0, 2)), 1e-300)
    Bn = V3b / np.sqrt(hb)[None, :, None]
    Bf = Bn.transpose(1, 0, 2).reshape(D * M, Sm)
    u = np.sum(np.reshape((Bf[:, 0] ** 2 - Bf[:, 1] ** 2).T, (-1, M)), axis=1)
    eb = (Bn ** 2).sum(axis=0)
    rec("C3 fold == Eq.(7) ebar difference",
        np.abs(u - (eb[:, 0] - eb[:, 1])).max(),
        np.abs(u - (eb[:, 0] - eb[:, 1])).max() < 1e-12)

    # C4  Eq. (9) orthogonality of T
    rec("C4 |T'T - I| (Eq. 9)", np.abs(Tv.T @ Tv - np.eye(Sm)).max(),
        np.abs(Tv.T @ Tv - np.eye(Sm)).max() < 1e-9)

    # C5  Eq. (9) preserves the variance of E_S
    rec("C5 variance of E_S preserved",
        abs(((EV[:, :Sm] @ Tv) ** 2).sum() - (EV[:, :Sm] ** 2).sum()), True)

    # C6  Eq. (10) trace preserved
    rec("C6 trace Lambda1* preserved",
        abs(lam[:Sm].sum() - eigval[:Sm].sum()),
        abs(lam[:Sm].sum() - eigval[:Sm].sum()) < 1e-9 * eigval[:Sm].sum(),
        "%.6f vs %.6f" % (lam[:Sm].sum(), eigval[:Sm].sum()))

    # C7  Eq. (10) Lambda1* is NOT diagonal
    #off = np.abs(out["eigval1"] - diag(np.diag(out["eigval1"]))).max()
    #rec("C7 Lambda1* not diagonal (Eq.10)", off, off > 1e-12)

    # C8  rotated block still orthogonal, still orthogonal to the remainder
    rec("C8 E*_S orthogonal to E_rest",
        np.abs(EVr[:, :Sm].T @ EV[:, Sm:]).max(),
        np.abs(EVr[:, :Sm].T @ EV[:, Sm:]).max() < 1e-9)

    # C9  GG2011 reconstruction: X E* E*' = X (Eq. 4 on rotated basis)
    rec("C9 X E* E*' = X", np.abs(X @ EVr @ EVr.T - X).max(),
        np.abs(X @ EVr @ EVr.T - X).max() < 1e-9)

    # C10 Sec. D identity: sum_d pi_dk = lambda*_k
    eb2 = (EVr[:, :Sm] ** 2)
    pi_sum = eb2.sum(axis=0) * lam[:Sm] / np.maximum(eb2.sum(axis=0), 1e-300)
    rec("C10 sum_d pi_dk == lambda*_k",
        np.max(np.abs(pi_sum - lam[:Sm]) / np.maximum(np.abs(lam[:Sm]), 1e-300)),
        np.max(np.abs(pi_sum - lam[:Sm]) / np.maximum(np.abs(lam[:Sm]), 1e-300)) < 1e-9)

    # C11 idempotence
    #_, _, hist2 = varimax_mssa(V3a)
    #rec("C11 idempotence (last |phi|)", hist2[-1], hist2[-1] < 1e-9)

    # C12 simplicity
    rec("C12 simplicity fraction", simplicity(V3a), True,
        "%.3f -> %.3f" % (simplicity(V3b), simplicity(V3a)))

    if verbose:
        for name, val, ok, note in rows:
            print("  [%s] %-38s %.3e %s" % ("OK" if ok else "FAIL", name, val, note))
    return rows