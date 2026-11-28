import os
import sys
from pathlib import Path

_ENV_ROOT = Path(sys.executable).resolve().parent
_DLL_DIRS = [
    _ENV_ROOT / "Library" / "bin",
    _ENV_ROOT / "Library" / "mingw-w64" / "bin",
    _ENV_ROOT / "DLLs",
]
_EXISTING_DLL_DIRS = [str(d) for d in _DLL_DIRS if d.exists()]
os.environ["PATH"] = os.pathsep.join(_EXISTING_DLL_DIRS + [os.environ.get("PATH", "")])
if hasattr(os, "add_dll_directory"):
    for _d in _EXISTING_DLL_DIRS:
        os.add_dll_directory(_d)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import linprog
from scipy.stats import pearsonr, rankdata
from sklearn.isotonic import IsotonicRegression


def minmax_normalize(M: np.ndarray) -> np.ndarray:
    arr = np.asarray(M, dtype=float)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx <= mn:
        return np.zeros_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)


def decompose_additive(M: np.ndarray) -> dict:
    """Exact orthogonal decomposition M_ij = mu + alpha_i + beta_j + gamma_ij."""
    arr = np.asarray(M, dtype=float)
    H, P = arr.shape
    mu = float(np.mean(arr))
    row_means = np.mean(arr, axis=1)
    col_means = np.mean(arr, axis=0)
    alpha = row_means - mu
    beta = col_means - mu
    M_add = mu + alpha[:, None] + beta[None, :]
    gamma = arr - M_add

    ss_tot = float(np.sum((arr - mu) ** 2))
    ss_host = float(P * np.sum(alpha ** 2))
    ss_path = float(H * np.sum(beta ** 2))
    ss_gxg = float(np.sum(gamma ** 2))

    if ss_tot > 0.0:
        eta2_host = ss_host / ss_tot
        eta2_path = ss_path / ss_tot
        eta2_main = (ss_host + ss_path) / ss_tot
        eta2_gxg = ss_gxg / ss_tot
    else:
        eta2_host = eta2_path = eta2_main = eta2_gxg = 0.0

    s_raw = np.linalg.svd(arr, compute_uv=False)
    s_raw_sq = s_raw ** 2
    tot_raw_sq = float(np.sum(s_raw_sq))
    eta2_svd1_raw = float(s_raw_sq[0] / tot_raw_sq) if tot_raw_sq > 0 else 0.0
    spectral_nestedness = float(np.sqrt(eta2_svd1_raw))

    s_cent = np.linalg.svd(arr - mu, compute_uv=False)
    s_cent_sq = s_cent ** 2
    eta2_svd1_cent = float(s_cent_sq[0] / np.sum(s_cent_sq)) if np.sum(s_cent_sq) > 0 else 0.0

    return {
        "mu": mu,
        "alpha": alpha,
        "beta": beta,
        "M_add": M_add,
        "gamma": gamma,
        "ss_tot": ss_tot,
        "ss_host": ss_host,
        "ss_path": ss_path,
        "ss_gxg": ss_gxg,
        "eta2_host": eta2_host,
        "eta2_path": eta2_path,
        "eta2_main": eta2_main,
        "eta2_gxg": eta2_gxg,
        "eta2_svd1_raw": eta2_svd1_raw,
        "eta2_svd1_cent": eta2_svd1_cent,
        "spectral_nestedness": spectral_nestedness,
    }


def decompose_log_multiplicative(M_norm: np.ndarray, eps: float = 0.05) -> dict:
    """Parametric log(M_norm + eps) decomposition (retained for explicit diagnostic contrast with link-invariant tests)."""
    L = np.log(np.clip(M_norm, 0.0, None) + eps)
    d = decompose_additive(L)
    return {
        "eta2_host_log": d["eta2_host"],
        "eta2_path_log": d["eta2_path"],
        "eta2_main_log": d["eta2_main"],
        "eta2_gxg_log": d["eta2_gxg"],
        "gamma_log": d["gamma"],
        "decomp_full": d,
    }


def decompose_logit(M_norm: np.ndarray, eps: float = 0.02) -> dict:
    """Parametric clipped logit decomposition (retained for explicit diagnostic contrast with link-invariant tests)."""
    Z_in = np.clip(np.asarray(M_norm, dtype=float), eps, 1.0 - eps)
    Z = np.log(Z_in / (1.0 - Z_in))
    d = decompose_additive(Z)
    return {
        "eta2_host_logit": d["eta2_host"],
        "eta2_path_logit": d["eta2_path"],
        "eta2_main_logit": d["eta2_main"],
        "eta2_gxg_logit": d["eta2_gxg"],
        "gamma_logit": d["gamma"],
        "decomp_full": d,
    }


def exact_2x2_crossover_stats(M: np.ndarray, tol: float = 1e-12) -> dict:
    """
    100% monotone-transformation-invariant 2x2 strict rank-reversal (crossover) statistics.
    For ANY non-decreasing main-effect model M_ij = f(a_i + b_j) (including linear, multiplicative Rank-1,
    logistic, clip(a+b, 0, 1), cloglog, cubic, steep logistic + floor, or step functions):
      host_cross_count == strain_cross_count == 0 IDENTICALLY (independent of min-max scaling or link shape).
    Computed exactly in O(H^2 * P + H * P^2).
    """
    A = np.asarray(M, dtype=float)
    H, P = A.shape
    total_tetrads = (H * (H - 1) // 2) * (P * (P - 1) // 2)
    if total_tetrads == 0:
        return {
            "total_tetrads": 0,
            "host_cross_count": 0,
            "strain_cross_count": 0,
            "host_cross_rate": 0.0,
            "host_cross_rate_nontied": 0.0,
            "strain_cross_rate": 0.0,
            "strain_cross_rate_nontied": 0.0,
            "tau_host_concordance": 1.0,
        }

    ri, rk = np.triu_indices(H, k=1)
    D_row = A[ri, :] - A[rk, :]
    n_pos = np.sum(D_row > tol, axis=1)
    n_neg = np.sum(D_row < -tol, axis=1)
    host_cross = int(np.sum(n_pos * n_neg))
    n_nz = n_pos + n_neg
    host_nontied = int(np.sum(n_nz * (n_nz - 1) // 2))
    conc_h = int(np.sum(n_pos * (n_pos - 1) // 2 + n_neg * (n_neg - 1) // 2))
    tau_h = float((conc_h - host_cross) / host_nontied) if host_nontied > 0 else 1.0

    cj, cl = np.triu_indices(P, k=1)
    D_col = A[:, cj] - A[:, cl]
    m_pos = np.sum(D_col > tol, axis=0)
    m_neg = np.sum(D_col < -tol, axis=0)
    strain_cross = int(np.sum(m_pos * m_neg))
    m_nz = m_pos + m_neg
    strain_nontied = int(np.sum(m_nz * (m_nz - 1) // 2))

    return {
        "total_tetrads": int(total_tetrads),
        "host_cross_count": host_cross,
        "strain_cross_count": strain_cross,
        "host_cross_rate": float(host_cross / total_tetrads),
        "host_cross_rate_nontied": float(host_cross / host_nontied) if host_nontied > 0 else 0.0,
        "strain_cross_rate": float(strain_cross / total_tetrads),
        "strain_cross_rate_nontied": float(strain_cross / strain_nontied) if strain_nontied > 0 else 0.0,
        "tau_host_concordance": tau_h,
    }


def fit_monotone_additive_model(M: np.ndarray, max_iter: int = 35, tol: float = 1e-7) -> dict:
    """
    Nonparametric Monotone Additive Model (ACE / PAVA alternating projection):
    Finds non-decreasing link f and additive latent scores Z_ij = a_i + b_j minimizing ||M - f(a_i + b_j)||_F^2.
    Absorbs arbitrary monotone link curvature (linear, log, logistic, clip(a+b,0,1), cloglog, cubic, etc.)
    without assuming any parametric link family.
    """
    A = np.asarray(M, dtype=float)
    H, P = A.shape
    y = A.ravel()
    y_var = float(np.sum((y - np.mean(y)) ** 2))
    if y_var <= 1e-15:
        return {
            "M_hat": A.copy(),
            "resid_raw": np.zeros_like(A),
            "resid_dc": np.zeros_like(A),
            "r2_mono": 1.0,
            "eta2_nonmono": 0.0,
        }

    # Constant monotone fit f(0) = mean(A) is always valid and handles zero-main-effect balanced blocks!
    best_Mhat = np.full_like(A, float(np.mean(A)))
    best_sse = y_var
    R_mat = rankdata(A).reshape(H, P) / float(H * P + 1)
    for init_mat in (A, R_mat):
        d0 = decompose_additive(init_mat)
        a = d0["alpha"].copy()
        b = d0["beta"].copy()
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        prev_sse = np.inf
        for it in range(max_iter):
            Z = a[:, None] + b[None, :]
            z_std = float(np.std(Z))
            if z_std < 1e-12:
                break
            Z = (Z - np.mean(Z)) / z_std
            g_y = iso.fit_transform(y, Z.ravel()).reshape(H, P)
            g_std = float(np.std(g_y))
            if g_std < 1e-12:
                break
            g_y = (g_y - np.mean(g_y)) / g_std
            a = g_y.mean(axis=1) - g_y.mean()
            b = g_y.mean(axis=0) - g_y.mean()
            Z_new = a[:, None] + b[None, :]
            M_hat = iso.fit_transform(Z_new.ravel(), y).reshape(H, P)
            sse = float(np.sum((A - M_hat) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_Mhat = M_hat.copy()
            if abs(prev_sse - sse) < tol * y_var and it >= 5:
                break
            prev_sse = sse

    resid = A - best_Mhat
    resid_dc = _double_center(resid)
    return {
        "M_hat": best_Mhat,
        "resid_raw": resid,
        "resid_dc": resid_dc,
        "r2_mono": float(max(0.0, 1.0 - best_sse / y_var)),
        "eta2_nonmono": float(max(0.0, best_sse / y_var)),
    }


def evaluate_monotone_link_adjusted_modularity(
    M_norm: np.ndarray,
    n_perm: int = 80,
    seed: int = 42,
    n_restarts: int = 6,
    max_iter: int = 35,
) -> dict:
    """
    Two-part nonparametric specificity suite separating:
    1. Exact 2x2 strict rank-reversal counts/rates (strictly invariant under any strictly increasing
       transformation, though flat plateaus in non-decreasing maps can collapse strict reversals to ties).
    2. Monotone-link-adjusted residual modularity (Q_mono): fits M_norm = f_hat(a_i + b_j) + resid_mono
       by alternating isotonic least squares (max_iter matched identically on observed and null draws)
       and evaluates signed modularity on doubly centered residuals against a refitted exchangeable
       residual-permutation null M_b = clip(M_hat + perm(resid_mono), 0, 1).
       NOTE: Q_mono adjusts for arbitrary monotone link curvature on the analysis scale, but is NOT
       strictly invariant to nonlinear re-transformation of M_norm and assumes approximately exchangeable
       homoskedastic residual variance on that scale.
    Exact zero-crossover gate: if strict 2x2 crossovers == 0 (consistent with a noiseless monotone main-effect
    hierarchy), returns Q_mono_z = 0.0, Q_mono_p = 1.0 by definition.
    """
    A = np.asarray(M_norm, dtype=float)
    H, P = A.shape
    cr = exact_2x2_crossover_stats(A)
    fit = fit_monotone_additive_model(A, max_iter=max_iter)

    if (
        (cr["host_cross_count"] == 0 and cr["strain_cross_count"] == 0)
        or fit["eta2_nonmono"] < 1e-10
        or float(np.sum(np.abs(fit["resid_dc"]))) < 1e-10
    ):
        return {
            "r2_mono": fit["r2_mono"],
            "eta2_nonmono": fit["eta2_nonmono"],
            "host_cross_count": cr["host_cross_count"],
            "strain_cross_count": cr["strain_cross_count"],
            "host_cross_rate": cr["host_cross_rate"],
            "host_cross_rate_nontied": cr["host_cross_rate_nontied"],
            "strain_cross_rate": cr["strain_cross_rate"],
            "tau_host_concordance": cr["tau_host_concordance"],
            "Q_mono_resid": 0.0,
            "Q_mono_modules": 1,
            "Q_mono_null_mean": 0.0,
            "Q_mono_z": 0.0,
            "Q_mono_p": 1.0,
        }

    obs_mod = compute_signed_residual_modularity(fit["resid_dc"], seed=seed, n_restarts=n_restarts)
    rng = np.random.default_rng(seed + 4100)
    flat_r = fit["resid_raw"].ravel()
    null_q = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        r_p = rng.permutation(flat_r).reshape(H, P)
        M_b = np.clip(fit["M_hat"] + r_p, 0.0, 1.0)
        fb = fit_monotone_additive_model(M_b, max_iter=max_iter)
        null_q[b] = compute_signed_residual_modularity(fb["resid_dc"], seed=seed + b + 1, n_restarts=n_restarts)["Q"]

    mu_n, _, z_n, p_n = _z_and_p(obs_mod["Q"], null_q)
    return {
        "r2_mono": fit["r2_mono"],
        "eta2_nonmono": fit["eta2_nonmono"],
        "host_cross_count": cr["host_cross_count"],
        "strain_cross_count": cr["strain_cross_count"],
        "host_cross_rate": cr["host_cross_rate"],
        "host_cross_rate_nontied": cr["host_cross_rate_nontied"],
        "strain_cross_rate": cr["strain_cross_rate"],
        "tau_host_concordance": cr["tau_host_concordance"],
        "Q_mono_resid": obs_mod["Q"],
        "Q_mono_modules": obs_mod["n_modules"],
        "Q_mono_null_mean": mu_n,
        "Q_mono_z": z_n,
        "Q_mono_p": p_n,
    }


# Backward-compatible alias for external audit reproduction scripts
evaluate_monotone_link_invariant_modularity = evaluate_monotone_link_adjusted_modularity


def _wnodf_standard_axis(As: np.ndarray, fills: np.ndarray, tol: float) -> float:
    """Exact Almeida-Neto & Ulrich (2011) WNODF axis sum (matches vegan::nestednodf weighted=TRUE)."""
    n, _ = As.shape
    pos = As > tol
    total = 0.0
    for i in range(n - 1):
        if fills[i] == 0:
            continue
        valid = (fills[i] > fills[i + 1:]) & (fills[i + 1:] > 0)
        if not np.any(valid):
            continue
        sub_pos = pos[i + 1:][valid]
        sub_val = As[i + 1:][valid]
        sub_fill = fills[i + 1:][valid]
        k_ik = np.sum(sub_pos & (As[i][None, :] > sub_val + tol), axis=1)
        total += float(np.sum(100.0 * k_ik / sub_fill))
    return total


def compute_wnodf_standard(W: np.ndarray, tol: float = 1e-12) -> float:
    """
    Standard Weighted NODF (Almeida-Neto & Ulrich 2011; vegan::nestednodf weighted=TRUE).
    Sorts by descending (fill, marginal sum) and strictly requires fill[i] > fill[k] > 0.
    """
    A = np.asarray(W, dtype=float)
    A = np.where(A > tol, A, 0.0)
    H, P = A.shape
    if H < 2 or P < 2:
        return 0.0
    rfill = (A > tol).sum(axis=1)
    rsum = A.sum(axis=1)
    r_ord = np.lexsort((-rsum, -rfill))
    cfill = (A > tol).sum(axis=0)
    csum = A.sum(axis=0)
    c_ord = np.lexsort((-csum, -cfill))
    As = A[np.ix_(r_ord, c_ord)]
    rf = rfill[r_ord]
    cf = cfill[c_ord]
    row_sum = _wnodf_standard_axis(As, rf, tol)
    col_sum = _wnodf_standard_axis(As.T, cf, tol)
    denom = (H * (H - 1) // 2) + (P * (P - 1) // 2)
    return float((row_sum + col_sum) / denom) if denom > 0 else 0.0


def _wnoda_axis(As: np.ndarray, margins: np.ndarray, tol: float) -> float:
    """WNODA axis sum (Pinheiro et al. 2019): strictly decreasing marginal abundance/sum."""
    n, _ = As.shape
    pos = As > tol
    deg = pos.sum(axis=1)
    total = 0.0
    for i in range(n - 1):
        valid = (margins[i] > margins[i + 1:] + tol) & (deg[i + 1:] > 0)
        if not np.any(valid):
            continue
        sub_pos = pos[i + 1:][valid]
        sub_val = As[i + 1:][valid]
        sub_deg = deg[i + 1:][valid]
        k_ik = np.sum(sub_pos & (As[i][None, :] > sub_val + tol), axis=1)
        total += float(np.sum(100.0 * k_ik / sub_deg))
    return total


def compute_wnoda(W: np.ndarray, tol: float = 1e-12) -> float:
    """
    Weighted Nestedness metric based on Overlap and Decreasing Abundance (WNODA; Pinheiro et al. 2019).
    Sorts by descending (marginal sum, fill) and requires strictly decreasing marginal sum.
    """
    A = np.asarray(W, dtype=float)
    A = np.where(A > tol, A, 0.0)
    H, P = A.shape
    if H < 2 or P < 2:
        return 0.0
    rsum = A.sum(axis=1)
    rdeg = (A > tol).sum(axis=1)
    r_ord = np.lexsort((-rdeg, -rsum))
    csum = A.sum(axis=0)
    cdeg = (A > tol).sum(axis=0)
    c_ord = np.lexsort((-cdeg, -csum))
    As = A[np.ix_(r_ord, c_ord)]
    rs = rsum[r_ord]
    cs = csum[c_ord]
    row_sum = _wnoda_axis(As, rs, tol)
    col_sum = _wnoda_axis(As.T, cs, tol)
    denom = (H * (H - 1) // 2) + (P * (P - 1) // 2)
    return float((row_sum + col_sum) / denom) if denom > 0 else 0.0


def compute_binary_nodf(B: np.ndarray) -> float:
    """Vectorized Binary NODF (Almeida-Neto et al. 2008) on 0/1 matrix B in [0, 100]."""
    A = (np.asarray(B) > 0).astype(np.float64)
    H, P = A.shape
    if H < 2 or P < 2:
        return 0.0
    rdeg = A.sum(axis=1)
    cdeg = A.sum(axis=0)
    r_ord = np.argsort(-rdeg)
    c_ord = np.argsort(-cdeg)
    As = A[np.ix_(r_ord, c_ord)]
    rd = rdeg[r_ord]
    cd = cdeg[c_ord]

    row_ov = As @ As.T
    ri_idx, rk_idx = np.triu_indices(H, k=1)
    r_mask = (rd[ri_idx] > rd[rk_idx]) & (rd[rk_idx] > 0)
    row_sum = float(np.sum(100.0 * row_ov[ri_idx[r_mask], rk_idx[r_mask]] / rd[rk_idx[r_mask]])) if np.any(r_mask) else 0.0

    col_ov = As.T @ As
    cj_idx, cl_idx = np.triu_indices(P, k=1)
    c_mask = (cd[cj_idx] > cd[cl_idx]) & (cd[cl_idx] > 0)
    col_sum = float(np.sum(100.0 * col_ov[cj_idx[c_mask], cl_idx[c_mask]] / cd[cl_idx[c_mask]])) if np.any(c_mask) else 0.0

    denom = (H * (H - 1) // 2) + (P * (P - 1) // 2)
    return float((row_sum + col_sum) / denom) if denom > 0 else 0.0


def _wine_wincomp(M: np.ndarray, Nl: int, xi: np.ndarray, yj: np.ndarray, tie_break_by_sum: bool = True) -> float:
    """
    Galeano et al. (2009) wincomp().
    - tie_break_by_sum=True ('WINE_tiebroken'): sorts by ascending (fill, marginal sum) symmetrically on both
      observed and equiprobable null draws so dense positive matrices are invariant to row/column input order.
    - tie_break_by_sum=False ('WINE_fillonly'): literal cran/bipartite::wine fill-only stable sort (for sensitivity audit).
    """
    rfill = (M > 0.0).sum(axis=1)
    cfill = (M > 0.0).sum(axis=0)
    rsum = M.sum(axis=1)
    csum = M.sum(axis=0)
    if tie_break_by_sum:
        r_ord = np.lexsort((rsum, rfill))
        c_ord = np.lexsort((csum, cfill))
    else:
        r_ord = np.argsort(rfill, kind="stable")
        c_ord = np.argsort(cfill, kind="stable")
    Mp = M[np.ix_(r_ord, c_ord)]
    rs = rsum[r_ord]
    cs = csum[c_ord]
    Pc = np.divide(Mp, rs[:, None], out=np.zeros_like(Mp), where=rs[:, None] > 0.0)
    Pr = np.divide(Mp, cs[None, :], out=np.zeros_like(Mp), where=cs[None, :] > 0.0)
    dij_w = Pr * xi[:, None] + Pc * yj[None, :]
    return float(np.sum(dij_w) / Nl)


def _wine_mpack(M: np.ndarray) -> np.ndarray:
    """Exact port of mpack() from cran/bipartite/R/wine.r."""
    dim1, dim2 = M.shape
    M_pack = np.zeros((dim1, dim2), dtype=float)
    vals = np.sort(M[M > 0.0])
    i_val = len(vals) - 1
    for i in range(dim1):
        if i_val < 0:
            break
        M_pack[dim1 - 1 - i, dim2 - 1] = vals[i_val]
        i_val -= 1
    ultif = dim1 - 1
    ultic = dim2 - 2
    while i_val >= 0 and ultif >= 0 and ultic >= 0:
        n_row_fill = min(ultic + 1, i_val + 1)
        for i in range(n_row_fill):
            M_pack[ultif, ultic - i] = vals[i_val]
            i_val -= 1
        ultif -= 1
        if i_val >= 0 and ultif >= 0:
            n_col_fill = min(ultif + 1, i_val + 1)
            for i in range(n_col_fill):
                M_pack[ultif - i, ultic] = vals[i_val]
                i_val -= 1
            ultic -= 1
    return M_pack


def _wine_shuffle_equiprob(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact port of shuffle.equiprob() from cran/bipartite/R/wine.r (ensures all margins > 0)."""
    H, P = M.shape
    vals = M[M > 0.0]
    n_vals = len(vals)
    transpose = H > P
    vdims = P if transpose else H
    vdimb = H if transpose else P

    MR = np.zeros((vdims, vdimb), dtype=float)
    if n_vals == vdims * vdimb:
        MR = rng.permutation(vals).reshape(vdims, vdimb)
        return MR.T if transpose else MR

    cols_perm = rng.permutation(vdimb)
    sample1 = cols_perm[:vdims]
    sample2 = cols_perm[vdims:]
    row_perm = rng.permutation(vdims)
    occ = np.zeros((vdims, vdimb), dtype=bool)
    occ[row_perm, sample1] = True
    if len(sample2) > 0:
        pos = rng.integers(0, vdims, size=len(sample2))
        occ[pos, sample2] = True
    n_occ = int(occ.sum())
    vleft = n_vals - n_occ
    if vleft > 0:
        free_idx = np.flatnonzero(~occ.ravel())
        chosen = rng.choice(free_idx, size=vleft, replace=False)
        occ.ravel()[chosen] = True
    MR[occ] = rng.permutation(vals)
    return MR.T if transpose else MR


def compute_wine_standard(
    W: np.ndarray,
    nreps: int = 50,
    seed: int = 42,
    tol: float = 1e-12,
    tie_break_by_sum: bool = True,
) -> float:
    """
    Galeano, Pastor & Iriondo (2009) WINE.
    - tie_break_by_sum=True: 'WINE_tiebroken' variant (symmetric fill-then-sum ordering on observed & nulls,
      eliminating arbitrary input-order dependence on dense matrices where all fills are equal).
    - tie_break_by_sum=False: 'WINE_fillonly' literal reference port of cran/bipartite::wine.
    """
    A = np.asarray(W, dtype=float)
    A = np.where(A > tol, A, 0.0)
    r_keep = A.sum(axis=1) > tol
    c_keep = A.sum(axis=0) > tol
    A = A[np.ix_(r_keep, c_keep)]
    Nr, Nc = A.shape
    Nl = int(np.sum(A > tol))
    if Nr < 2 or Nc < 2 or Nl < max(Nr, Nc):
        return 0.0

    xi = (np.arange(Nr, dtype=float) + 0.5) / Nr
    yj = (np.arange(Nc, dtype=float) + 0.5) / Nc

    dw = _wine_wincomp(A, Nl, xi, yj, tie_break_by_sum=tie_break_by_sum)
    dmax = _wine_wincomp(_wine_mpack(A), Nl, xi, yj, tie_break_by_sum=tie_break_by_sum)
    rng = np.random.default_rng(seed)
    d_rnd = np.empty(nreps, dtype=float)
    for b in range(nreps):
        MR = _wine_shuffle_equiprob(A, rng)
        d_rnd[b] = _wine_wincomp(MR, Nl, xi, yj, tie_break_by_sum=tie_break_by_sum)
    drnd_mean = float(np.mean(d_rnd))
    if dmax <= drnd_mean + tol:
        return 0.0
    return float((dw - drnd_mean) / (dmax - drnd_mean))


def _brim_refine_fast(B: np.ndarray, g_init: np.ndarray, n_mod: int, max_iter: int = 20) -> tuple:
    """Fast vectorized Barber BRIM alternating exact maximization on B (H x P)."""
    H, P = B.shape
    g = g_init.copy()
    h = np.empty(P, dtype=np.int32)
    h_prev = np.full(P, -1, dtype=np.int32)
    rows_idx = np.arange(H)
    cols_idx = np.arange(P)

    for _ in range(max_iter):
        G_oh = np.zeros((n_mod, H), dtype=float)
        G_oh[g, rows_idx] = 1.0
        scores_p = G_oh @ B
        h = np.argmax(scores_p, axis=0)

        H_oh = np.zeros((P, n_mod), dtype=float)
        H_oh[cols_idx, h] = 1.0
        scores_h = B @ H_oh
        g_new = np.argmax(scores_h, axis=1)

        if np.array_equal(g_new, g) and np.array_equal(h, h_prev):
            break
        g = g_new
        h_prev = h

    H_oh = np.zeros((P, n_mod), dtype=float)
    H_oh[cols_idx, h] = 1.0
    scores_h = B @ H_oh
    q_num = float(np.sum(scores_h[rows_idx, g]))
    return q_num, g, h


def _power_top_u(B: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Fast leading left singular vector via power iteration on B B^T."""
    H, P = B.shape
    if H <= P:
        M = B @ B.T
        v = np.linspace(1.0, -1.0, H)
        nrm = float(np.linalg.norm(v))
        v = v / (nrm if nrm > 0 else 1.0)
        for _ in range(n_iter):
            w = M @ v
            nw = float(np.linalg.norm(w))
            if nw < 1e-14:
                break
            v = w / nw
        return v
    else:
        M = B.T @ B
        v = np.linspace(1.0, -1.0, P)
        nrm = float(np.linalg.norm(v))
        v = v / (nrm if nrm > 0 else 1.0)
        for _ in range(n_iter):
            w = M @ v
            nw = float(np.linalg.norm(w))
            if nw < 1e-14:
                break
            v = w / nw
        u = B @ v
        nu = float(np.linalg.norm(u))
        return u / nu if nu > 1e-14 else np.linspace(1.0, -1.0, H)


def optimize_bipartite_modularity(
    B: np.ndarray,
    norm_denom: float,
    seed: int = 42,
    n_restarts: int = 6,
    max_modules: int = 5,
) -> dict:
    """Symmetric spectral + multi-start BRIM optimization of bipartite modularity Q."""
    H, P = B.shape
    if norm_denom <= 1e-12 or H < 2 or P < 2:
        return {"Q": 0.0, "n_modules": 1, "g": np.zeros(H, dtype=int), "h": np.zeros(P, dtype=int)}

    rng = np.random.default_rng(seed)
    k_max = min(max_modules, H, P)

    best_num = -1e18
    best_g = np.zeros(H, dtype=int)
    best_h = np.zeros(P, dtype=int)

    u1 = _power_top_u(B)
    g0 = (u1 >= 0).astype(np.int32)
    q_num, g, h = _brim_refine_fast(B, g0, 2)
    if q_num > best_num:
        best_num, best_g, best_h = q_num, g, h

    ranks = np.argsort(np.argsort(u1))
    for k in range(2, min(4, k_max) + 1):
        g0 = ((ranks * k) // H).astype(np.int32)
        q_num, g, h = _brim_refine_fast(B, g0, k)
        if q_num > best_num:
            best_num, best_g, best_h = q_num, g, h

    for r in range(n_restarts):
        k = 2 + (r % max(1, k_max - 1))
        g0 = rng.integers(0, k, size=H, dtype=np.int32)
        q_num, g, h = _brim_refine_fast(B, g0, k)
        if q_num > best_num:
            best_num, best_g, best_h = q_num, g, h

    active = len(set(best_g.tolist()) & set(best_h.tolist()))
    Q_val = max(0.0, float(best_num / norm_denom))
    return {"Q": Q_val, "n_modules": int(max(1, active)), "g": best_g, "h": best_h}


def compute_barber_modularity(W: np.ndarray, seed: int = 42, n_restarts: int = 6) -> dict:
    A = np.clip(np.asarray(W, dtype=float), 0.0, None)
    m = float(np.sum(A))
    if m <= 1e-12:
        return {"Q": 0.0, "n_modules": 1, "g": np.zeros(A.shape[0], dtype=int), "h": np.zeros(A.shape[1], dtype=int)}
    r = A.sum(axis=1)
    c = A.sum(axis=0)
    B = A - np.outer(r, c) / m
    return optimize_bipartite_modularity(B, norm_denom=m, seed=seed, n_restarts=n_restarts)


def compute_signed_residual_modularity(gamma: np.ndarray, seed: int = 42, n_restarts: int = 6) -> dict:
    G = np.asarray(gamma, dtype=float)
    denom = float(np.sum(np.abs(G)))
    if denom <= 1e-12:
        return {"Q": 0.0, "n_modules": 1, "g": np.zeros(G.shape[0], dtype=int), "h": np.zeros(G.shape[1], dtype=int)}
    return optimize_bipartite_modularity(G, norm_denom=denom, seed=seed, n_restarts=n_restarts)


def _double_center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + X.mean()


def _z_and_p(obs_val: float, null_arr: np.ndarray) -> tuple:
    mu_n = float(np.mean(null_arr))
    sd_n = float(np.std(null_arr, ddof=1))
    z = float((obs_val - mu_n) / sd_n) if sd_n > 1e-12 else 0.0
    p = float((1 + np.sum(null_arr >= obs_val - 1e-12)) / (len(null_arr) + 1))
    return mu_n, sd_n, z, p


def _solve_primal_p_and_v(A: np.ndarray, lexicographic: bool = True, tol_v: float = 1e-12) -> tuple:
    """
    HiGHS primal LP returning (p_opt, v_mix, v_mono).
    When lexicographic=True (v3 default, symmetric to monoculture mean-burden tie-breaking):
      Stage 1: minimize v  s.t. p^T A <= v, sum(p)=1, p>=0
      Stage 2: minimize mean_j (p^T A)_j  s.t. p^T A <= v* + tol_v, sum(p)=1, p>=0
    Uses ONLY the training matrix A.
    """
    H, P = A.shape
    row_max = np.max(A, axis=1)
    v_mono = float(np.min(row_max))
    c_p = np.zeros(H + 1, dtype=float)
    c_p[-1] = 1.0
    A_ub_p = np.hstack([A.T, -np.ones((P, 1), dtype=float)])
    b_ub_p = np.zeros(P, dtype=float)
    A_eq_p = np.zeros((1, H + 1), dtype=float)
    A_eq_p[0, :H] = 1.0
    b_eq_p = np.array([1.0], dtype=float)
    bounds_p = [(0.0, 1.0)] * H + [(None, None)]
    res_p = linprog(c_p, A_ub=A_ub_p, b_ub=b_ub_p, A_eq=A_eq_p, b_eq=b_eq_p, bounds=bounds_p, method="highs")
    if not res_p.success:
        raise RuntimeError(f"Primal LP failed: {res_p.message}")
    p_opt = np.clip(res_p.x[:H], 0.0, 1.0)
    s = float(np.sum(p_opt))
    p_opt = p_opt / s if s > 0 else np.eye(H)[int(np.argmin(row_max))]
    v_mix = float(np.max(p_opt @ A))

    if lexicographic:
        row_means = np.mean(A, axis=1)
        res_lex = linprog(
            row_means,
            A_ub=A.T,
            b_ub=np.full(P, v_mix + tol_v, dtype=float),
            A_eq=np.ones((1, H), dtype=float),
            b_eq=np.array([1.0], dtype=float),
            bounds=[(0.0, 1.0)] * H,
            method="highs",
        )
        if res_lex.success:
            p2 = np.clip(res_lex.x, 0.0, 1.0)
            s2 = float(np.sum(p2))
            if s2 > 0:
                p2 = p2 / s2
                v2 = float(np.max(p2 @ A))
                if v2 <= v_mix + 1e-8:
                    return p2, v2, v_mono

    return p_opt, v_mix, v_mono


def _min_max_2host_exact_1d(ra: np.ndarray, rb: np.ndarray) -> tuple:
    """
    True worst-case O(P log P) upper-envelope minimization of f(t) = max_j (rb[j] + t * (ra[j] - rb[j])) on [0, 1].
    1. Sorts P lines by ascending slope in O(P log P).
    2. Builds the exact convex upper envelope stack in O(P).
    3. Evaluates ONLY the active envelope line at each interior breakpoint in O(1) per breakpoint (O(P) total).
    4. Performs a single O(P) exact verification np.max(best_t * ra + (1 - best_t) * rb) at the winning t*.
    """
    m = ra - rb
    c = rb
    order = np.lexsort((-c, m))
    m_s = m[order]
    c_s = c[order]

    env_m = []
    env_c = []
    env_x = []
    for k in range(len(m_s)):
        mk = float(m_s[k])
        ck = float(c_s[k])
        while env_m and abs(mk - env_m[-1]) <= 1e-12:
            if ck <= env_c[-1] + 1e-14:
                mk = None
                break
            env_m.pop()
            env_c.pop()
            env_x.pop()
        if mk is None:
            continue
        while env_m:
            x_int = (env_c[-1] - ck) / (mk - env_m[-1])
            if x_int <= env_x[-1] + 1e-14:
                env_m.pop()
                env_c.pop()
                env_x.pop()
            else:
                break
        x_start = -np.inf if not env_m else (env_c[-1] - ck) / (mk - env_m[-1])
        env_m.append(mk)
        env_c.append(ck)
        env_x.append(x_start)

    # O(P) scan of candidate minimizers using O(1) active-line evaluation at each breakpoint
    best_t = 0.0
    best_v = float(np.max(rb))
    v1 = float(np.max(ra))
    if v1 < best_v:
        best_v = v1
        best_t = 1.0
    for idx in range(1, len(env_x)):
        tx = env_x[idx]
        if 0.0 < tx < 1.0:
            vx = env_m[idx] * tx + env_c[idx]
            if vx < best_v:
                best_v = vx
                best_t = tx

    # Single O(P) exact evaluation at best_t to eliminate any floating-point underestimation
    exact_v = float(np.max(best_t * ra + (1.0 - best_t) * rb))
    return exact_v, float(best_t)


def solve_exact_all_pairs_2mix(A: np.ndarray, v_mono: float = None) -> dict:
    """
    Exact global optimum over ALL H*(H-1)/2 host pairs using lossless lower-bound pruning
    and true O(P log P) upper-envelope 1D minimization per surviving pair.
    """
    H, P = A.shape
    row_max = np.max(A, axis=1)
    if v_mono is None:
        v_mono = float(np.min(row_max))
    best_i = _pick_best_mono_idx(A)
    v_best = v_mono
    best_pair = (best_i, best_i)
    best_t = 1.0
    n_pairs_total = H * (H - 1) // 2
    n_pairs_evaluated_lp = 0

    order = np.argsort(row_max)
    for idx_a in range(H):
        ia = int(order[idx_a])
        ra = A[ia]
        for idx_b in range(idx_a + 1, H):
            ib = int(order[idx_b])
            rb = A[ib]
            lb = float(np.max(np.minimum(ra, rb)))
            if lb >= v_best - 1e-12:
                continue
            n_pairs_evaluated_lp += 1
            v_pair, t_opt = _min_max_2host_exact_1d(ra, rb)
            if v_pair < v_best - 1e-12:
                v_best = v_pair
                best_pair = (ia, ib)
                best_t = t_opt

    p_2mix = np.zeros(H, dtype=float)
    if best_pair[0] == best_pair[1]:
        p_2mix[best_pair[0]] = 1.0
    else:
        p_2mix[best_pair[0]] = best_t
        p_2mix[best_pair[1]] = 1.0 - best_t
    delta_2mix = max(0.0, v_mono - v_best)
    if delta_2mix < 1e-12:
        delta_2mix = 0.0
    return {
        "v_2mix": v_best,
        "delta_2mix": delta_2mix,
        "best_pair": best_pair,
        "best_t": best_t,
        "p_2mix": p_2mix,
        "n_pairs_total": n_pairs_total,
        "n_pairs_evaluated_lp": n_pairs_evaluated_lp,
    }


def compute_exact_frontier_margin(A: np.ndarray, v_mono: float = None, tol: float = 1e-9) -> dict:
    """
    Proposition 1b Exact Resistant-Frontier Crossover Margin:
      I* = {i : max_j A[i,j] == v_mono}
      For each i* in I*, J*(i*) = {j : A[i*,j] == v_mono}, and
      m_cross_joint(i*) = v_mono - min_{p in Delta_H} max_{j in J*(i*)} (p^T A)_j.
      m_cross_joint = min_{i* in I*} m_cross_joint(i*).
    Guarantees (up to numerical LP tolerance 1e-9):
      0 <= delta_mix <= m_cross_joint <= m_cross_max, and
      delta_mix > 0  <==>  m_cross_joint > 0.
    (Note: delta_mix <= ub_gamma_tight is a separate additive-residual upper bound, not nested above m_cross_max.)
    """
    H, P = A.shape
    row_max = np.max(A, axis=1)
    if v_mono is None:
        v_mono = float(np.min(row_max))
    i_star_set = np.flatnonzero(row_max <= v_mono + tol)
    joint_vals = []
    max_vals = []
    n_active_worst_strains = []
    for i_star in i_star_set:
        j_star = np.flatnonzero(A[i_star] >= v_mono - tol)
        n_active_worst_strains.append(int(len(j_star)))
        sub = A[:, j_star]
        _, v_sub, _ = _solve_primal_p_and_v(sub, lexicographic=False)
        m_j = max(0.0, v_mono - v_sub)
        if m_j < 1e-12:
            m_j = 0.0
        joint_vals.append(m_j)
        m_max_i = max(0.0, float(np.max(v_mono - sub)))
        max_vals.append(m_max_i)

    m_cross_joint = float(min(joint_vals))
    idx_min = int(np.argmin(joint_vals))
    m_cross_max = float(max_vals[idx_min])
    return {
        "m_cross_joint": m_cross_joint,
        "m_cross_max": m_cross_max,
        "n_tied_opt_monocultures": int(len(i_star_set)),
        "n_active_worst_strains": int(n_active_worst_strains[idx_min]),
    }


def residual_modularity_and_nestedness_suite(
    M_norm: np.ndarray,
    decomp: dict,
    n_perm: int = 200,
    n_perm_mono: int = 80,
    seed: int = 42,
    n_restarts: int = 6,
) -> dict:
    """
    Full v3 nestedness, nonparametric link-invariant specificity, and parametric-diagnostic modularity suite:
    - Standard WNODF (Almeida-Neto & Ulrich 2011), WNODA (Pinheiro et al. 2019),
      WINE_tiebroken (symmetric fill-then-sum ordering) & WINE_fillonly (literal bipartite::wine)
    - Truly monotone-link-invariant 2x2 strict crossover rates + nonparametric monotone-additive Q_mono_z
    - Parametric Linear / Log(M+0.05) / Log(M+0.01) / Clipped-Logit signed modularity z-scores
      (retained explicitly to quantify link-curvature inflation vs Q_mono_z!)
    - Exact Barber identity audit & unstructured random-GxG minimax null baseline
    """
    gamma = decomp["gamma"]
    M_add = decomp["M_add"]
    alpha = decomp["alpha"]
    beta = decomp["beta"]
    mu = decomp["mu"]
    H, P = M_norm.shape

    tot_W = float(np.sum(M_norm))
    if tot_W > 1e-12 and abs(mu) > 1e-12:
        B_barber = M_norm - np.outer(M_norm.sum(axis=1), M_norm.sum(axis=0)) / tot_W
        B_ident = gamma - np.outer(alpha, beta) / mu
        barber_identity_err = float(np.max(np.abs(B_barber - B_ident)))
    else:
        barber_identity_err = 0.0

    gamma_pos = np.clip(gamma, 0.0, None)
    M_add_clip = np.clip(M_add, 0.0, None)
    M_int9 = np.floor(np.clip(M_norm, 0.0, 1.0 - 1e-12) * 10.0)

    wnodf_raw = compute_wnodf_standard(M_norm)
    wnodf_int9 = compute_wnodf_standard(M_int9)
    wnodf_add = compute_wnodf_standard(M_add_clip)
    wnodf_gamma_pos = compute_wnodf_standard(gamma_pos)

    wnoda_raw = compute_wnoda(M_norm)
    wnoda_add = compute_wnoda(M_add_clip)
    wnoda_gamma_pos = compute_wnoda(gamma_pos)

    wine_raw = compute_wine_standard(M_norm, nreps=50, seed=seed + 11, tie_break_by_sum=True)
    wine_fillonly_raw = compute_wine_standard(M_norm, nreps=50, seed=seed + 11, tie_break_by_sum=False)
    wine_int9 = compute_wine_standard(M_int9, nreps=50, seed=seed + 12, tie_break_by_sum=True)
    wine_add = compute_wine_standard(M_add_clip, nreps=50, seed=seed + 13, tie_break_by_sum=True)
    wine_gamma_pos = compute_wine_standard(gamma_pos, nreps=50, seed=seed + 14, tie_break_by_sum=True)

    s_gp = np.linalg.svd(gamma_pos, compute_uv=False)
    spec_gamma_pos = float(s_gp[0] / np.sqrt(np.sum(s_gp ** 2))) if np.sum(s_gp ** 2) > 1e-12 else 0.0

    # Exact 2x2 rank-crossover stats + monotone-link-adjusted residual modularity Q_mono (matched max_iter=35)
    mono_res = evaluate_monotone_link_adjusted_modularity(
        M_norm, n_perm=n_perm_mono, seed=seed + 31, n_restarts=n_restarts, max_iter=35
    )

    # Parametric modularity diagnostics (Linear, Log(0.05), Log(0.01), Clipped Logit)
    obs_raw = compute_barber_modularity(M_norm, seed=seed, n_restarts=n_restarts)
    obs_pos = compute_barber_modularity(gamma_pos, seed=seed, n_restarts=n_restarts)
    obs_sig = compute_signed_residual_modularity(gamma, seed=seed, n_restarts=n_restarts)

    d_log05 = decompose_log_multiplicative(M_norm, eps=0.05)
    d_log01 = decompose_log_multiplicative(M_norm, eps=0.01)
    d_logit = decompose_logit(M_norm, eps=0.02)

    g_log05 = d_log05["gamma_log"]
    g_log01 = d_log01["gamma_log"]
    g_logit = d_logit["gamma_logit"]

    obs_sig_log05 = compute_signed_residual_modularity(g_log05, seed=seed + 21, n_restarts=n_restarts)
    obs_sig_log01 = compute_signed_residual_modularity(g_log01, seed=seed + 22, n_restarts=n_restarts)
    obs_sig_logit = compute_signed_residual_modularity(g_logit, seed=seed + 23, n_restarts=n_restarts)

    _, v_mix_obs, v_mono_obs = _solve_primal_p_and_v(M_norm, lexicographic=False)
    dmix_obs = max(0.0, v_mono_obs - v_mix_obs)
    if dmix_obs < 1e-12:
        dmix_obs = 0.0

    rng = np.random.default_rng(seed + 1000)
    flat_g = gamma.ravel()
    nrm_obs = float(np.linalg.norm(gamma))
    flat_g_log05 = g_log05.ravel()
    nrm_log05 = float(np.linalg.norm(g_log05))
    flat_g_log01 = g_log01.ravel()
    nrm_log01 = float(np.linalg.norm(g_log01))
    flat_g_logit = g_logit.ravel()
    nrm_logit = float(np.linalg.norm(g_logit))

    null_raw = np.empty(n_perm, dtype=float)
    null_pos = np.empty(n_perm, dtype=float)
    null_sig_unclip = np.empty(n_perm, dtype=float)
    null_sig_clip = np.empty(n_perm, dtype=float)
    null_sig_rowshuf = np.empty(n_perm, dtype=float)
    null_sig_log05 = np.empty(n_perm, dtype=float)
    null_sig_log01 = np.empty(n_perm, dtype=float)
    null_sig_logit = np.empty(n_perm, dtype=float)

    clip_rates = np.empty(n_perm, dtype=float)
    margin_drifts = np.empty(n_perm, dtype=float)

    n_minimax_null = min(60, n_perm)
    null_dmix_clip = np.empty(n_minimax_null, dtype=float)
    null_dmix_unclip = np.empty(n_minimax_null, dtype=float)
    null_relbuf_clip = np.empty(n_minimax_null, dtype=float)

    for b in range(n_perm):
        s_b = seed + b + 1
        perm_g = _double_center(rng.permutation(flat_g).reshape(H, P))
        nrm_p = float(np.linalg.norm(perm_g))
        if nrm_p > 1e-12:
            perm_g = perm_g * (nrm_obs / nrm_p)

        M_unclip = M_add + perm_g
        clip_mask = (M_unclip < 0.0) | (M_unclip > 1.0)
        clip_rates[b] = float(np.mean(clip_mask))
        M_clip = np.clip(M_unclip, 0.0, 1.0)
        d_clip = decompose_additive(M_clip)
        g_clip = d_clip["gamma"]
        margin_drifts[b] = float(max(np.max(np.abs(d_clip["alpha"] - alpha)), np.max(np.abs(d_clip["beta"] - beta))))

        null_raw[b] = compute_barber_modularity(M_clip, seed=s_b, n_restarts=n_restarts)["Q"]
        null_pos[b] = compute_barber_modularity(np.clip(g_clip, 0.0, None), seed=s_b, n_restarts=n_restarts)["Q"]
        null_sig_unclip[b] = compute_signed_residual_modularity(perm_g, seed=s_b, n_restarts=n_restarts)["Q"]
        null_sig_clip[b] = compute_signed_residual_modularity(g_clip, seed=s_b, n_restarts=n_restarts)["Q"]

        row_shuf = np.array([rng.permutation(gamma[i]) for i in range(H)])
        row_g = _double_center(row_shuf)
        nrm_r = float(np.linalg.norm(row_g))
        if nrm_r > 1e-12:
            row_g = row_g * (nrm_obs / nrm_r)
        null_sig_rowshuf[b] = compute_signed_residual_modularity(row_g, seed=s_b, n_restarts=n_restarts)["Q"]

        pg_l5 = _double_center(rng.permutation(flat_g_log05).reshape(H, P))
        nl5 = float(np.linalg.norm(pg_l5))
        if nl5 > 1e-12:
            pg_l5 = pg_l5 * (nrm_log05 / nl5)
        null_sig_log05[b] = compute_signed_residual_modularity(pg_l5, seed=s_b + 300, n_restarts=n_restarts)["Q"]

        pg_l1 = _double_center(rng.permutation(flat_g_log01).reshape(H, P))
        nl1 = float(np.linalg.norm(pg_l1))
        if nl1 > 1e-12:
            pg_l1 = pg_l1 * (nrm_log01 / nl1)
        null_sig_log01[b] = compute_signed_residual_modularity(pg_l1, seed=s_b + 600, n_restarts=n_restarts)["Q"]

        pg_lt = _double_center(rng.permutation(flat_g_logit).reshape(H, P))
        nlt = float(np.linalg.norm(pg_lt))
        if nlt > 1e-12:
            pg_lt = pg_lt * (nrm_logit / nlt)
        null_sig_logit[b] = compute_signed_residual_modularity(pg_lt, seed=s_b + 900, n_restarts=n_restarts)["Q"]

        if b < n_minimax_null:
            _, vm_c, vmo_c = _solve_primal_p_and_v(M_clip, lexicographic=False)
            dm_c = max(0.0, vmo_c - vm_c)
            null_dmix_clip[b] = 0.0 if dm_c < 1e-12 else dm_c
            null_relbuf_clip[b] = (null_dmix_clip[b] / vmo_c) if vmo_c > 1e-12 else 0.0

            _, vm_u, vmo_u = _solve_primal_p_and_v(M_unclip, lexicographic=False)
            dm_u = max(0.0, vmo_u - vm_u)
            null_dmix_unclip[b] = 0.0 if dm_u < 1e-12 else dm_u

    raw_mu, _, z_raw, p_raw = _z_and_p(obs_raw["Q"], null_raw)
    pos_mu, _, z_pos, p_pos = _z_and_p(obs_pos["Q"], null_pos)
    sig_mu, _, z_sig_unclip, p_sig_unclip = _z_and_p(obs_sig["Q"], null_sig_unclip)
    sig_clip_mu, _, z_sig_clip, p_sig_clip = _z_and_p(obs_sig["Q"], null_sig_clip)
    _, _, z_sig_row, p_sig_row = _z_and_p(obs_sig["Q"], null_sig_rowshuf)
    log05_mu, _, z_log05, p_log05 = _z_and_p(obs_sig_log05["Q"], null_sig_log05)
    log01_mu, _, z_log01, p_log01 = _z_and_p(obs_sig_log01["Q"], null_sig_log01)
    logit_mu, _, z_logit, p_logit = _z_and_p(obs_sig_logit["Q"], null_sig_logit)

    rel_obs = (dmix_obs / v_mono_obs) if v_mono_obs > 1e-12 else 0.0

    return {
        "barber_identity_err": barber_identity_err,
        "null_clip_rate_mean": float(np.mean(clip_rates)),
        "null_margin_drift_max": float(np.max(margin_drifts)),
        "wnodf_raw": wnodf_raw,
        "wnodf_int9": wnodf_int9,
        "wnodf_additive": wnodf_add,
        "wnodf_gamma_pos": wnodf_gamma_pos,
        "wnodf_collapse_pos": wnodf_raw - wnodf_gamma_pos,
        "wnoda_raw": wnoda_raw,
        "wnoda_additive": wnoda_add,
        "wnoda_gamma_pos": wnoda_gamma_pos,
        "wnoda_collapse_pos": wnoda_raw - wnoda_gamma_pos,
        "wine_raw": wine_raw,
        "wine_fillonly_raw": wine_fillonly_raw,
        "wine_int9": wine_int9,
        "wine_additive": wine_add,
        "wine_gamma_pos": wine_gamma_pos,
        "wine_collapse_pos": wine_raw - wine_gamma_pos,
        "spectral_nestedness_raw": decomp["spectral_nestedness"],
        "spectral_nestedness_gamma_pos": spec_gamma_pos,
        "eta2_main_log05": d_log05["eta2_main_log"],
        "eta2_gxg_log05": d_log05["eta2_gxg_log"],
        "eta2_main_log01": d_log01["eta2_main_log"],
        "eta2_gxg_log01": d_log01["eta2_gxg_log"],
        "eta2_main_logit": d_logit["eta2_main_logit"],
        "eta2_gxg_logit": d_logit["eta2_gxg_logit"],
        **mono_res,
        "Q_raw": obs_raw["Q"],
        "Q_raw_modules": obs_raw["n_modules"],
        "Q_raw_null_mean": raw_mu,
        "Q_raw_z": z_raw,
        "Q_raw_p": p_raw,
        "Q_pos_resid": obs_pos["Q"],
        "Q_pos_resid_modules": obs_pos["n_modules"],
        "Q_pos_resid_null_mean": pos_mu,
        "Q_pos_resid_z": z_pos,
        "Q_pos_resid_p": p_pos,
        "Q_signed_resid": obs_sig["Q"],
        "Q_signed_resid_modules": obs_sig["n_modules"],
        "Q_signed_resid_null_mean": sig_mu,
        "Q_signed_resid_z": z_sig_unclip,
        "Q_signed_resid_p": p_sig_unclip,
        "Q_signed_resid_null_clip_mean": sig_clip_mu,
        "Q_signed_resid_z_clipped_null": z_sig_clip,
        "Q_signed_resid_p_clipped_null": p_sig_clip,
        "Q_signed_resid_z_rowshuf": z_sig_row,
        "Q_signed_resid_p_rowshuf": p_sig_row,
        "Q_signed_log05": obs_sig_log05["Q"],
        "Q_signed_log05_null_mean": log05_mu,
        "Q_signed_log05_z": z_log05,
        "Q_signed_log05_p": p_log05,
        "Q_signed_log01": obs_sig_log01["Q"],
        "Q_signed_log01_null_mean": log01_mu,
        "Q_signed_log01_z": z_log01,
        "Q_signed_log01_p": p_log01,
        "Q_signed_logit": obs_sig_logit["Q"],
        "Q_signed_logit_null_mean": logit_mu,
        "Q_signed_logit_z": z_logit,
        "Q_signed_logit_p": p_logit,
        "delta_mix_null_mean": float(np.mean(null_dmix_clip)),
        "delta_mix_null_unclip_mean": float(np.mean(null_dmix_unclip)),
        "delta_mix_excess_vs_null": float(dmix_obs - np.mean(null_dmix_clip)),
        "delta_mix_excess_vs_unclip_null": float(dmix_obs - np.mean(null_dmix_unclip)),
        "rel_buffering_null_mean": float(np.mean(null_relbuf_clip)),
        "rel_buffering_excess_vs_null": float(rel_obs - np.mean(null_relbuf_clip)),
    }


def curveball_step(adj_sets: list, rng: np.random.Generator, n_trades: int) -> None:
    """Strona et al. (2014) exact degree-preserving Curveball trade steps in-place."""
    n = len(adj_sets)
    if n < 2:
        return
    pairs = rng.integers(0, n, size=(n_trades, 2))
    for idx in range(n_trades):
        i = int(pairs[idx, 0])
        j = int(pairs[idx, 1])
        if i == j:
            continue
        si = adj_sets[i]
        sj = adj_sets[j]
        diff_i = si - sj
        diff_j = sj - si
        if not diff_i or not diff_j:
            continue
        pool = list(diff_i) + list(diff_j)
        rng.shuffle(pool)
        k = len(diff_i)
        common = si & sj
        adj_sets[i] = common | set(pool[:k])
        adj_sets[j] = common | set(pool[k:])


def generate_curveball_nulls(
    B: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
    burnin_mult: int = 10,
    between_mult: int = 4,
) -> list:
    """Generate n_perm binary matrices preserving exact row and column sums via Curveball."""
    H, P = B.shape
    transpose = H > P
    M_work = B.T if transpose else B
    nr, nc = M_work.shape
    adj = [set(np.flatnonzero(M_work[i]).tolist()) for i in range(nr)]
    curveball_step(adj, rng, n_trades=max(50, burnin_mult * nr))
    out = []
    trades_between = max(20, between_mult * nr)
    for _ in range(n_perm):
        curveball_step(adj, rng, n_trades=trades_between)
        mat = np.zeros((nr, nc), dtype=np.int8)
        for i, s in enumerate(adj):
            if s:
                mat[i, list(s)] = 1
        out.append(mat.T if transpose else mat)
    return out


def _single_threshold_sweep(
    M_norm: np.ndarray,
    thresholds: list,
    n_perm: int,
    z_crit: float,
    seed: int,
    n_restarts: int,
    burnin_mult: int = 10,
    between_mult: int = 4,
) -> tuple:
    H, P = M_norm.shape
    rng = np.random.default_rng(seed)

    curve_rows = []
    reg_z = []
    reg_p025 = []
    reg_p05 = []
    z_nodf_vals = []
    z_q_vals = []

    for idx, th in enumerate(thresholds):
        B = (M_norm >= th).astype(np.int8)
        conn = float(B.mean())
        rdeg = B.sum(axis=1)
        cdeg = B.sum(axis=0)
        n_part_r = int(np.sum((rdeg > 0) & (rdeg < P)))
        n_part_c = int(np.sum((cdeg > 0) & (cdeg < H)))
        if conn <= 0.0 or conn >= 1.0 or n_part_r < 2 or n_part_c < 2:
            curve_rows.append({
                "theta": th,
                "connectance": conn,
                "estimable": False,
                "nodf_bin": np.nan,
                "z_nodf": np.nan,
                "p_nodf": np.nan,
                "Q_bin": np.nan,
                "z_Q": np.nan,
                "p_Q": np.nan,
                "regime": "NE",
                "regime_p025": "NE",
                "regime_p05": "NE",
            })
            continue

        nodf_obs = compute_binary_nodf(B)
        q_obs = compute_barber_modularity(B.astype(float), seed=seed + idx * 100, n_restarts=n_restarts)["Q"]

        null_mats = generate_curveball_nulls(B, n_perm=n_perm, rng=rng, burnin_mult=burnin_mult, between_mult=between_mult)
        null_nodf = np.array([compute_binary_nodf(nm) for nm in null_mats], dtype=float)
        null_q = np.array(
            [compute_barber_modularity(nm.astype(float), seed=seed + idx * 100 + k + 1, n_restarts=n_restarts)["Q"]
             for k, nm in enumerate(null_mats)],
            dtype=float,
        )

        sd_n = float(np.std(null_nodf, ddof=1))
        sd_q = float(np.std(null_q, ddof=1))
        z_n = float((nodf_obs - np.mean(null_nodf)) / sd_n) if sd_n > 1e-12 else 0.0
        z_q = float((q_obs - np.mean(null_q)) / sd_q) if sd_q > 1e-12 else 0.0
        p_n = float((1 + np.sum(null_nodf >= nodf_obs - 1e-12)) / (n_perm + 1))
        p_q = float((1 + np.sum(null_q >= q_obs - 1e-12)) / (n_perm + 1))

        def _classify(is_n, is_m):
            if is_n and is_m:
                return "Compound"
            if is_n:
                return "Nested"
            if is_m:
                return "Modular"
            return "Non-significant"

        rz = _classify(z_n > z_crit, z_q > z_crit)
        rp025 = _classify(p_n <= 0.025, p_q <= 0.025)
        rp05 = _classify(p_n <= 0.05, p_q <= 0.05)

        reg_z.append(rz)
        reg_p025.append(rp025)
        reg_p05.append(rp05)
        z_nodf_vals.append(z_n)
        z_q_vals.append(z_q)
        curve_rows.append({
            "theta": th,
            "connectance": conn,
            "estimable": True,
            "nodf_bin": nodf_obs,
            "z_nodf": z_n,
            "p_nodf": p_n,
            "Q_bin": q_obs,
            "z_Q": z_q,
            "p_Q": p_q,
            "regime": rz,
            "regime_p025": rp025,
            "regime_p05": rp05,
        })

    def _summarize_regimes(rlist):
        uniq = sorted(set(rlist))
        n_v = len(rlist)
        any_f = bool(len(uniq) >= 2) if n_v >= 2 else False
        has_ns = any(r in ("Nested", "Compound") for r in rlist)
        has_mo = any(r == "Modular" for r in rlist)
        has_no = any(r == "Nested" for r in rlist)
        has_ms = any(r in ("Modular", "Compound") for r in rlist)
        dir_rev = bool((has_no and has_ms) or (has_mo and has_ns))
        return uniq, any_f, dir_rev

    uniq_z, flip_z, rev_z = _summarize_regimes(reg_z)
    uniq_p025, flip_p025, rev_p025 = _summarize_regimes(reg_p025)
    uniq_p05, flip_p05, rev_p05 = _summarize_regimes(reg_p05)

    summary = {
        "n_valid_thresholds": len(reg_z),
        "n_distinct_regimes": len(uniq_z),
        "regimes_observed": "|".join(uniq_z) if uniq_z else "NE",
        "regimes_observed_p025": "|".join(uniq_p025) if uniq_p025 else "NE",
        "any_classification_flip": flip_z,
        "any_classification_flip_p025": flip_p025,
        "any_classification_flip_p05": flip_p05,
        "direct_gfg_ma_reversal": rev_z,
        "direct_gfg_ma_reversal_p025": rev_p025,
        "z_nodf_max": float(np.max(z_nodf_vals)) if z_nodf_vals else np.nan,
        "z_nodf_min": float(np.min(z_nodf_vals)) if z_nodf_vals else np.nan,
        "z_nodf_span": float(np.max(z_nodf_vals) - np.min(z_nodf_vals)) if z_nodf_vals else np.nan,
        "z_Q_max": float(np.max(z_q_vals)) if z_q_vals else np.nan,
        "z_Q_min": float(np.min(z_q_vals)) if z_q_vals else np.nan,
        "z_Q_span": float(np.max(z_q_vals) - np.min(z_q_vals)) if z_q_vals else np.nan,
    }
    return summary, curve_rows


def analyze_threshold_instability(
    M_norm: np.ndarray,
    decomp: dict,
    thresholds: list = None,
    n_perm: int = 200,
    z_crit: float = 1.96,
    seed: int = 42,
    n_restarts: int = 4,
    n_noise_null: int = 8,
    burnin_mult: int = 10,
    between_mult: int = 4,
) -> tuple:
    """
    Binary threshold classification instability with IDENTICAL Curveball fixed-fixed compute budget
    (n_perm, n_restarts, burnin_mult, between_mult matched exactly!) between the observed matrix
    and additive+unstructured-noise baseline matrices of matched ||gamma||_F.
    """
    if thresholds is None:
        thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

    obs_sum, curve_rows = _single_threshold_sweep(
        M_norm, thresholds=thresholds, n_perm=n_perm, z_crit=z_crit,
        seed=seed + 2000, n_restarts=n_restarts, burnin_mult=burnin_mult, between_mult=between_mult,
    )

    if n_noise_null > 0:
        H, P = M_norm.shape
        M_add = decomp["M_add"]
        gamma = decomp["gamma"]
        flat_g = gamma.ravel()
        nrm_obs = float(np.linalg.norm(gamma))
        rng = np.random.default_rng(seed + 7777)

        null_z_nodf_spans = []
        null_z_q_spans = []
        null_flips = []
        null_flips_p025 = []
        for k in range(n_noise_null):
            pg = _double_center(rng.permutation(flat_g).reshape(H, P))
            nrm_p = float(np.linalg.norm(pg))
            if nrm_p > 1e-12:
                pg = pg * (nrm_obs / nrm_p)
            M_null = np.clip(M_add + pg, 0.0, 1.0)
            # EXACT SAME n_perm, n_restarts, burnin_mult, between_mult as observed sweep!
            ns, _ = _single_threshold_sweep(
                M_null, thresholds=thresholds, n_perm=n_perm, z_crit=z_crit,
                seed=seed + 8000 + k * 37, n_restarts=n_restarts,
                burnin_mult=burnin_mult, between_mult=between_mult,
            )
            if np.isfinite(ns["z_nodf_span"]):
                null_z_nodf_spans.append(ns["z_nodf_span"])
            if np.isfinite(ns["z_Q_span"]):
                null_z_q_spans.append(ns["z_Q_span"])
            null_flips.append(float(ns["any_classification_flip"]))
            null_flips_p025.append(float(ns["any_classification_flip_p025"]))

        zn_null_mean = float(np.mean(null_z_nodf_spans)) if null_z_nodf_spans else np.nan
        zq_null_mean = float(np.mean(null_z_q_spans)) if null_z_q_spans else np.nan
        fl_null_mean = float(np.mean(null_flips)) if null_flips else np.nan
        fl_p025_null_mean = float(np.mean(null_flips_p025)) if null_flips_p025 else np.nan

        obs_sum["z_nodf_span_null_mean"] = zn_null_mean
        obs_sum["z_Q_span_null_mean"] = zq_null_mean
        obs_sum["flip_rate_null_mean"] = fl_null_mean
        obs_sum["flip_rate_p025_null_mean"] = fl_p025_null_mean
        obs_sum["z_nodf_span_excess"] = (
            float(obs_sum["z_nodf_span"] - zn_null_mean)
            if (np.isfinite(obs_sum["z_nodf_span"]) and np.isfinite(zn_null_mean))
            else np.nan
        )
        obs_sum["z_Q_span_excess"] = (
            float(obs_sum["z_Q_span"] - zq_null_mean)
            if (np.isfinite(obs_sum["z_Q_span"]) and np.isfinite(zq_null_mean))
            else np.nan
        )
        obs_sum["flip_excess_vs_null"] = (
            float(float(obs_sum["any_classification_flip"]) - fl_null_mean)
            if np.isfinite(fl_null_mean)
            else np.nan
        )
        obs_sum["flip_p025_excess_vs_null"] = (
            float(float(obs_sum["any_classification_flip_p025"]) - fl_p025_null_mean)
            if np.isfinite(fl_p025_null_mean)
            else np.nan
        )
    return obs_sum, curve_rows


def _pick_best_mono_idx(A_train: np.ndarray) -> int:
    """Deterministic optimal monoculture selector (min worst-case burden; tie-break by lowest mean burden)."""
    row_max = np.max(A_train, axis=1)
    v_min = float(np.min(row_max))
    tied = np.flatnonzero(row_max <= v_min + 1e-12)
    if len(tied) == 1:
        return int(tied[0])
    row_mean = np.mean(A_train[tied], axis=1)
    return int(tied[int(np.argmin(row_mean))])


def evaluate_oos_and_noise_minimax(
    M_norm: np.ndarray,
    decomp: dict,
    seed: int = 42,
    n_split50: int = 40,
    n_null_loso: int = 15,
    n_noise_reps: int = 30,
) -> dict:
    """
    Exploratory out-of-sample cross-validation & normalized-scale perturbation stability of minimax mixtures
    using SYMMETRIC lexicographic tie-breaking (Stage 1: min worst-case; Stage 2: min training mean burden)
    for BOTH monoculture and full LP mixtures (plus untied Stage-1 LP sensitivity log).
    1. Leave-One-Strain-Out (LOSO) CV on unseen held-out strains (lexicographic full LP, untied LP sensitivity, exact 2-mix)
    2. Noise-null LOSO CV baseline on additive + unstructured random GxG null matrices
    3. Strictly leakage-free outer 50/50 split-strain CV (for P >= 6): logs training-only m_cross_joint(A_tr) -> disjoint A_te!
    4. Normalized-scale Gaussian perturbation sensitivity (SD = 0.05 and 0.10): train on perturbed M, evaluate on unperturbed observed M.
    """
    A = np.asarray(M_norm, dtype=float)
    H, P = A.shape

    def _run_loso(mat: np.ndarray, compute_2mix: bool = True, log_untied: bool = False) -> dict:
        _, Pn = mat.shape
        mono_oos = np.empty(Pn, dtype=float)
        mix_oos = np.empty(Pn, dtype=float)
        mix_untied_oos = np.empty(Pn, dtype=float) if log_untied else None
        mix2_oos = np.empty(Pn, dtype=float) if compute_2mix else None
        fold_m_tr = np.empty(Pn, dtype=float) if compute_2mix else None
        for j in range(Pn):
            cols = np.arange(Pn) != j
            A_tr = mat[:, cols]
            i_m = _pick_best_mono_idx(A_tr)
            p_m, _, v_m_tr = _solve_primal_p_and_v(A_tr, lexicographic=True)
            mono_oos[j] = float(mat[i_m, j])
            mix_oos[j] = float(p_m @ mat[:, j])
            if log_untied:
                p_u, _, _ = _solve_primal_p_and_v(A_tr, lexicographic=False)
                mix_untied_oos[j] = float(p_u @ mat[:, j])
            if compute_2mix:
                r2 = solve_exact_all_pairs_2mix(A_tr, v_mono=v_m_tr)
                mix2_oos[j] = float(r2["p_2mix"] @ mat[:, j])
                fold_m_tr[j] = compute_exact_frontier_margin(A_tr, v_mono=v_m_tr)["m_cross_joint"]

        w_mono = float(np.max(mono_oos))
        w_mix = float(np.max(mix_oos))
        m_mono = float(np.mean(mono_oos))
        m_mix = float(np.mean(mix_oos))
        out = {
            "worst_mono": w_mono,
            "worst_mix": w_mix,
            "worst_gain": w_mono - w_mix,
            "worst_rel": (w_mono - w_mix) / w_mono if w_mono > 1e-12 else 0.0,
            "mean_gain": m_mono - m_mix,
        }
        if log_untied:
            out["untied_worst_gain"] = w_mono - float(np.max(mix_untied_oos))
            out["untied_mean_gain"] = m_mono - float(np.mean(mix_untied_oos))
        if compute_2mix:
            out["worst_2mix_gain"] = w_mono - float(np.max(mix2_oos))
            out["mean_2mix_gain"] = m_mono - float(np.mean(mix2_oos))
            out["fold_train_m_joint_mean"] = float(np.mean(fold_m_tr))
        return out

    obs_loso = _run_loso(A, compute_2mix=True, log_untied=True)

    rng = np.random.default_rng(seed + 5000)
    M_add = decomp["M_add"]
    gamma = decomp["gamma"]
    flat_g = gamma.ravel()
    nrm_obs = float(np.linalg.norm(gamma))
    null_loso_worst = np.empty(n_null_loso, dtype=float)
    null_loso_mean = np.empty(n_null_loso, dtype=float)
    for b in range(n_null_loso):
        pg = _double_center(rng.permutation(flat_g).reshape(H, P))
        nrm_p = float(np.linalg.norm(pg))
        if nrm_p > 1e-12:
            pg = pg * (nrm_obs / nrm_p)
        M_null = np.clip(M_add + pg, 0.0, 1.0)
        nl = _run_loso(M_null, compute_2mix=False, log_untied=False)
        null_loso_worst[b] = nl["worst_gain"]
        null_loso_mean[b] = nl["mean_gain"]

    # Strictly leakage-free outer 50/50 split-strain CV (for P >= 6)
    if P >= 6:
        s50_w = np.empty(n_split50, dtype=float)
        s50_m = np.empty(n_split50, dtype=float)
        s50_mtr = np.empty(n_split50, dtype=float)
        half = P // 2
        for r in range(n_split50):
            perm = rng.permutation(P)
            tr_c, te_c = perm[:half], perm[half:]
            A_tr, A_te = A[:, tr_c], A[:, te_c]
            i_m = _pick_best_mono_idx(A_tr)
            p_m, _, v_tr = _solve_primal_p_and_v(A_tr, lexicographic=True)
            s50_mtr[r] = compute_exact_frontier_margin(A_tr, v_mono=v_tr)["m_cross_joint"]
            b_mo = A_te[i_m]
            b_mx = p_m @ A_te
            s50_w[r] = float(np.max(b_mo) - np.max(b_mx))
            s50_m[r] = float(np.mean(b_mo) - np.mean(b_mx))
        split50_worst = float(np.mean(s50_w))
        split50_mean = float(np.mean(s50_m))
        split50_train_m_joint = float(np.mean(s50_mtr))
    else:
        split50_worst = np.nan
        split50_mean = np.nan
        split50_train_m_joint = np.nan

    # Normalized-scale Gaussian perturbation sensitivity (evaluate on unperturbed observed matrix A)
    noise_res = {}
    for sig, tag in [(0.05, "noise05"), (0.10, "noise10")]:
        wg = np.empty(n_noise_reps, dtype=float)
        mg = np.empty(n_noise_reps, dtype=float)
        for r in range(n_noise_reps):
            M_pert = np.clip(A + rng.normal(0.0, sig, size=(H, P)), 0.0, 1.0)
            i_m = _pick_best_mono_idx(M_pert)
            p_m, _, _ = _solve_primal_p_and_v(M_pert, lexicographic=True)
            b_mo = A[i_m]
            b_mx = p_m @ A
            wg[r] = float(np.max(b_mo) - np.max(b_mx))
            mg[r] = float(np.mean(b_mo) - np.mean(b_mx))
        noise_res[f"{tag}_worst_gain"] = float(np.mean(wg))
        noise_res[f"{tag}_mean_gain"] = float(np.mean(mg))

    s50_null = evaluate_split50_random_gxg_null(A, decomp, seed=seed, n_null=5, n_split50=20)

    return {
        "loso_worst_mono": obs_loso["worst_mono"],
        "loso_worst_mix": obs_loso["worst_mix"],
        "loso_worst_gain": obs_loso["worst_gain"],
        "loso_worst_rel": obs_loso["worst_rel"],
        "loso_mean_gain": obs_loso["mean_gain"],
        "loso_untied_worst_gain": obs_loso["untied_worst_gain"],
        "loso_untied_mean_gain": obs_loso["untied_mean_gain"],
        "loso_2mix_worst_gain": obs_loso["worst_2mix_gain"],
        "loso_2mix_mean_gain": obs_loso["mean_2mix_gain"],
        "loso_fold_train_m_joint": obs_loso["fold_train_m_joint_mean"],
        "loso_null_worst_gain_mean": float(np.mean(null_loso_worst)),
        "loso_null_mean_gain_mean": float(np.mean(null_loso_mean)),
        "loso_worst_excess_vs_null": float(obs_loso["worst_gain"] - np.mean(null_loso_worst)),
        "split50_worst_gain": split50_worst,
        "split50_mean_gain": split50_mean,
        "split50_train_m_joint": split50_train_m_joint,
        "split50_null_train_m_joint": s50_null["split50_null_train_m_joint"],
        "split50_null_worst_gain": s50_null["split50_null_worst_gain"],
        **noise_res,
    }


def evaluate_split50_random_gxg_null(
    A: np.ndarray,
    decomp: dict,
    seed: int = 42,
    n_null: int = 5,
    n_split50: int = 20,
) -> dict:
    """
    Matched unstructured random-GxG null for outer 50/50 split-strain CV:
    quantifies whether training-only m_cross_joint -> test worst-case gain correlation
    arises purely from unstructured variance scaling without biological structure.
    """
    H, P = A.shape
    if P < 6:
        return {"split50_null_train_m_joint": np.nan, "split50_null_worst_gain": np.nan}
    rng = np.random.default_rng(seed + 7777)
    M_add = decomp["M_add"]
    gamma = decomp["gamma"]
    flat_g = gamma.ravel()
    nrm_obs = float(np.linalg.norm(gamma))
    half = P // 2
    mtr_all = []
    wg_all = []
    for _ in range(n_null):
        pg = _double_center(rng.permutation(flat_g).reshape(H, P))
        nrm_p = float(np.linalg.norm(pg))
        if nrm_p > 1e-12:
            pg = pg * (nrm_obs / nrm_p)
        M_null = np.clip(M_add + pg, 0.0, 1.0)
        for _ in range(n_split50):
            perm = rng.permutation(P)
            tr_c, te_c = perm[:half], perm[half:]
            A_tr, A_te = M_null[:, tr_c], M_null[:, te_c]
            i_m = _pick_best_mono_idx(A_tr)
            p_m, _, v_tr = _solve_primal_p_and_v(A_tr, lexicographic=True)
            mtr_all.append(compute_exact_frontier_margin(A_tr, v_mono=v_tr)["m_cross_joint"])
            wg_all.append(float(np.max(A_te[i_m]) - np.max(p_m @ A_te)))
    return {
        "split50_null_train_m_joint": float(np.mean(mtr_all)),
        "split50_null_worst_gain": float(np.mean(wg_all)),
    }


def solve_minimax_game(M: np.ndarray, lexicographic: bool = True) -> dict:
    """
    Proposition 1: Exact two-player zero-sum coevolutionary game via HiGHS LP (with symmetric
    lexicographic minimum-mean-burden tie-breaking), exact joint resistant-frontier margin m_cross_joint,
    and true O(P log P) exact all-pairs 2-host mixture.
    """
    A = np.asarray(M, dtype=float)
    H, P = A.shape

    row_max = np.max(A, axis=1)
    best_mono_idx = _pick_best_mono_idx(A)
    v_mono = float(row_max[best_mono_idx])
    v_unif = float(np.max(np.mean(A, axis=0)))

    p_opt, v_mix, _ = _solve_primal_p_and_v(A, lexicographic=lexicographic)

    c_d = np.zeros(P + 1, dtype=float)
    c_d[-1] = -1.0
    A_ub_d = np.hstack([-A, np.ones((H, 1), dtype=float)])
    b_ub_d = np.zeros(H, dtype=float)
    A_eq_d = np.zeros((1, P + 1), dtype=float)
    A_eq_d[0, :P] = 1.0
    b_eq_d = np.array([1.0], dtype=float)
    bounds_d = [(0.0, 1.0)] * P + [(None, None)]
    res_d = linprog(c_d, A_ub=A_ub_d, b_ub=b_ub_d, A_eq=A_eq_d, b_eq=b_eq_d, bounds=bounds_d, method="highs")
    if not res_d.success:
        raise RuntimeError(f"Dual LP failed: {res_d.message}")
    q_opt = np.clip(res_d.x[:P], 0.0, 1.0)
    q_opt = q_opt / np.sum(q_opt)
    w_dual = float(np.min(A @ q_opt))

    duality_gap = abs(v_mix - w_dual)
    if duality_gap > 1e-8:
        raise RuntimeError(f"Strong duality gap exceeded tolerance: {duality_gap}")

    delta_mix = max(0.0, v_mono - v_mix)
    if delta_mix < 1e-12:
        delta_mix = 0.0
    rel_buffering = float(delta_mix / v_mono) if v_mono > 1e-12 else 0.0

    if delta_mix == 0.0:
        h_eff = 1.0
        n_active = 1
    else:
        nz = p_opt[p_opt > 1e-9]
        h_eff = float(np.exp(-np.sum(nz * np.log(nz))))
        n_active = int(np.sum(p_opt > 1e-6))

    r2 = solve_exact_all_pairs_2mix(A, v_mono=v_mono)
    v_2mix = r2["v_2mix"]
    delta_2mix = r2["delta_2mix"]
    assert v_2mix >= v_mix - 1e-9, f"2-host mixture cannot beat global LP: {v_2mix} < {v_mix}"
    assert delta_2mix <= delta_mix + 1e-9, f"delta_2mix > delta_mix: {delta_2mix} > {delta_mix}"
    frac_captured_by_2mix = float(min(1.0, delta_2mix / delta_mix)) if delta_mix > 1e-12 else np.nan

    # Separate additive-residual upper bound: delta_mix <= ub_gamma_tight
    d = decompose_additive(A)
    i_min = int(np.argmin(d["alpha"]))
    j_max = int(np.argmax(d["beta"]))
    gamma = d["gamma"]
    ub_gamma_tight = float(np.max(gamma[i_min, :]) - np.min(gamma[:, j_max]))
    ub_gamma_range = float(np.max(gamma) - np.min(gamma))
    assert delta_mix <= ub_gamma_tight + 1e-9, f"Residual upper bound violated: {delta_mix} > {ub_gamma_tight}"

    # Proposition 1b exact joint resistant-frontier bound: 0 <= delta_mix <= m_cross_joint <= m_cross_max
    fr = compute_exact_frontier_margin(A, v_mono=v_mono)
    m_cross_joint = fr["m_cross_joint"]
    m_cross_max = fr["m_cross_max"]
    assert delta_mix <= m_cross_joint + 1e-9, f"Proposition 1b joint frontier bound violated: {delta_mix} > {m_cross_joint}"
    assert m_cross_joint <= m_cross_max + 1e-9, f"m_cross_joint > m_cross_max: {m_cross_joint} > {m_cross_max}"
    assert (delta_mix > 1e-9) == (m_cross_joint > 1e-9), f"Proposition 1b iff violated: delta={delta_mix}, m_joint={m_cross_joint}"

    frontier_tightness_ratio = float(delta_mix / m_cross_joint) if m_cross_joint > 1e-12 else np.nan

    return {
        "v_mono": v_mono,
        "v_mix": v_mix,
        "w_dual": w_dual,
        "duality_gap": duality_gap,
        "v_unif": v_unif,
        "delta_mix": delta_mix,
        "rel_buffering": rel_buffering,
        "h_eff_opt": h_eff,
        "n_active_hosts": n_active,
        "v_2mix": v_2mix,
        "delta_2mix": delta_2mix,
        "frac_captured_by_2mix": frac_captured_by_2mix,
        "ub_gamma_tight": ub_gamma_tight,
        "ub_gamma_range": ub_gamma_range,
        "m_cross_joint": m_cross_joint,
        "m_cross_max": m_cross_max,
        "frontier_tightness_ratio": frontier_tightness_ratio,
        "n_tied_opt_monocultures": fr["n_tied_opt_monocultures"],
        "n_active_worst_strains": fr["n_active_worst_strains"],
        "has_diversity_advantage": bool(delta_mix > 1e-6),
        "p_opt": p_opt,
        "q_opt": q_opt,
    }


def analyze_virulence_cost_decomposition(
    M_norm: np.ndarray,
    decomp: dict,
    theta: float = 0.50,
    n_perm: int = 200,
    seed: int = 42,
) -> dict:
    """
    Exact covariance decomposition of host-breadth vs virulence plus clipping-consistent
    additive-residual permutation calibration (re-decomposing every clipped null draw so
    the exact covariance identity holds <= 1e-12 on observed AND every null draw).
    """
    H, P = M_norm.shape
    alpha = decomp["alpha"]
    beta = decomp["beta"]
    gamma = decomp["gamma"]
    M_add = decomp["M_add"]

    def _compute_stats(M_mat, alpha_v, beta_v, g_mat):
        mask_mat = M_mat >= theta
        cnt = mask_mat.sum(axis=0)
        active = cnt > 0
        n_act = int(np.sum(active))
        if n_act < 3:
            return None
        b_act = cnt[active] / float(H)
        if float(np.std(b_act)) < 1e-12:
            return None

        M_sub = M_mat[:, active]
        g_sub = g_mat[:, active]
        mk_sub = mask_mat[:, active]
        cnt_sub = cnt[active].astype(float)

        v_raw = np.sum(np.where(mk_sub, M_sub, 0.0), axis=0) / cnt_sub
        beta_a = beta_v[active]
        alpha_a = np.sum(np.where(mk_sub, alpha_v[:, None], 0.0), axis=0) / cnt_sub
        gamma_a = np.sum(np.where(mk_sub, g_sub, 0.0), axis=0) / cnt_sub

        sd_b = float(np.std(b_act, ddof=1))
        sd_v = float(np.std(v_raw, ddof=1))
        if sd_b < 1e-12 or sd_v < 1e-12:
            return None

        cov_raw = float(np.cov(b_act, v_raw, ddof=1)[0, 1])
        cov_beta = float(np.cov(b_act, beta_a, ddof=1)[0, 1])
        cov_alpha = float(np.cov(b_act, alpha_a, ddof=1)[0, 1])
        cov_gamma = float(np.cov(b_act, gamma_a, ddof=1)[0, 1])
        denom = sd_b * sd_v

        r_raw = cov_raw / denom
        c_beta = cov_beta / denom
        c_alpha = cov_alpha / denom
        c_gamma = cov_gamma / denom
        decomp_err = abs(r_raw - (c_beta + c_alpha + c_gamma))

        sd_g = float(np.std(gamma_a, ddof=1))
        r_resid_cond = float(cov_gamma / (sd_b * sd_g)) if sd_g > 1e-12 else 0.0
        return {
            "n_active": n_act,
            "r_raw": r_raw,
            "c_beta": c_beta,
            "c_alpha": c_alpha,
            "c_gamma": c_gamma,
            "decomp_err": decomp_err,
            "r_resid_cond": r_resid_cond,
        }

    def _thresh_free(M_mat, g_mat):
        M_pos = np.clip(M_mat, 0.0, None)
        csum = np.sum(M_pos, axis=0)
        valid = csum > 1e-12
        if int(np.sum(valid)) < 4:
            return np.nan, np.nan
        W = M_pos[:, valid] / csum[valid][None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.sum(np.where(W > 1e-15, W * np.log(W), 0.0), axis=0)
        breadth_eff = np.exp(ent) / H
        peak_spec = np.max(g_mat[:, valid], axis=0)
        mean_raw = np.mean(M_pos[:, valid], axis=0)
        r_tf_spec = float(pearsonr(breadth_eff, peak_spec)[0]) if (np.std(breadth_eff) > 1e-12 and np.std(peak_spec) > 1e-12) else np.nan
        r_tf_raw = float(pearsonr(breadth_eff, mean_raw)[0]) if (np.std(breadth_eff) > 1e-12 and np.std(mean_raw) > 1e-12) else np.nan
        return r_tf_raw, r_tf_spec

    obs = _compute_stats(M_norm, alpha, beta, gamma)
    r_tf_raw, r_tf_spec = _thresh_free(M_norm, gamma)

    rng = np.random.default_rng(seed + 3000)
    flat_g = gamma.ravel()
    nrm_obs = float(np.linalg.norm(gamma))
    null_r_cond_clip = []
    null_r_cond_unclip = []
    null_r_tf_clip = []
    max_null_ident_err = 0.0

    for _ in range(n_perm):
        pg = _double_center(rng.permutation(flat_g).reshape(H, P))
        nrm_p = float(np.linalg.norm(pg))
        if nrm_p > 1e-12:
            pg = pg * (nrm_obs / nrm_p)

        M_p_clip = np.clip(M_add + pg, 0.0, 1.0)
        d_p = decompose_additive(M_p_clip)
        st_c = _compute_stats(M_p_clip, d_p["alpha"], d_p["beta"], d_p["gamma"])
        if st_c is not None:
            max_null_ident_err = max(max_null_ident_err, st_c["decomp_err"])
            null_r_cond_clip.append(st_c["r_resid_cond"])
        _, rtf_c = _thresh_free(M_p_clip, d_p["gamma"])
        if np.isfinite(rtf_c):
            null_r_tf_clip.append(rtf_c)

        M_p_unclip = M_add + pg
        st_u = _compute_stats(M_p_unclip, alpha, beta, pg)
        if st_u is not None:
            max_null_ident_err = max(max_null_ident_err, st_u["decomp_err"])
            null_r_cond_unclip.append(st_u["r_resid_cond"])

    return {
        "vc_estimable": obs is not None,
        "vc_n_active_strains": obs["n_active"] if obs else 0,
        "r_breadth_vir_raw": obs["r_raw"] if obs else np.nan,
        "c_beta_contrib": obs["c_beta"] if obs else np.nan,
        "c_alpha_contrib": obs["c_alpha"] if obs else np.nan,
        "c_gamma_contrib": obs["c_gamma"] if obs else np.nan,
        "vc_identity_err": obs["decomp_err"] if obs else np.nan,
        "vc_null_max_identity_err": max_null_ident_err,
        "r_breadth_gamma_cond": obs["r_resid_cond"] if obs else np.nan,
        "r_breadth_gamma_null_mean": float(np.mean(null_r_cond_clip)) if len(null_r_cond_clip) >= 10 else np.nan,
        "r_breadth_gamma_null_unclip_mean": float(np.mean(null_r_cond_unclip)) if len(null_r_cond_unclip) >= 10 else np.nan,
        "delta_r_breadth_gamma_adj": (
            float(obs["r_resid_cond"] - np.mean(null_r_cond_clip))
            if (obs is not None and len(null_r_cond_clip) >= 10)
            else np.nan
        ),
        "delta_r_breadth_gamma_adj_unclip": (
            float(obs["r_resid_cond"] - np.mean(null_r_cond_unclip))
            if (obs is not None and len(null_r_cond_unclip) >= 10)
            else np.nan
        ),
        "r_tf_breadth_mean_raw": r_tf_raw,
        "r_tf_breadth_peak_gamma": r_tf_spec,
        "r_tf_peak_gamma_null_mean": float(np.mean(null_r_tf_clip)) if len(null_r_tf_clip) >= 10 else np.nan,
        "delta_r_tf_peak_gamma_adj": (
            float(r_tf_spec - np.mean(null_r_tf_clip))
            if (np.isfinite(r_tf_spec) and len(null_r_tf_clip) >= 10)
            else np.nan
        ),
    }


def analyze_single_matrix(
    M_raw: np.ndarray,
    seed: int = 42,
    n_perm_mod: int = 200,
    n_perm_mono: int = 80,
    n_perm_bin: int = 200,
    n_perm_vc: int = 200,
    thresholds: list = None,
    n_noise_null_bin: int = 8,
    n_split50: int = 40,
    n_null_loso: int = 15,
    n_noise_reps: int = 30,
) -> tuple:
    """Complete v3 evaluation of a single quantitative H x P host-pathogen matrix."""
    M_raw = np.asarray(M_raw, dtype=float)
    M_norm = minmax_normalize(M_raw)

    decomp = decompose_additive(M_norm)
    mod_res = residual_modularity_and_nestedness_suite(
        M_norm, decomp, n_perm=n_perm_mod, n_perm_mono=n_perm_mono, seed=seed
    )
    th_sum, th_curve = analyze_threshold_instability(
        M_norm, decomp, thresholds=thresholds, n_perm=n_perm_bin, seed=seed,
        n_restarts=4, n_noise_null=n_noise_null_bin, burnin_mult=10, between_mult=4,
    )
    game_norm = solve_minimax_game(M_norm, lexicographic=True)
    oos_res = evaluate_oos_and_noise_minimax(
        M_norm, decomp, seed=seed, n_split50=n_split50,
        n_null_loso=n_null_loso, n_noise_reps=n_noise_reps,
    )
    vc_50 = analyze_virulence_cost_decomposition(M_norm, decomp, theta=0.50, n_perm=n_perm_vc, seed=seed)
    vc_30 = analyze_virulence_cost_decomposition(M_norm, decomp, theta=0.30, n_perm=50, seed=seed + 7)
    vc_70 = analyze_virulence_cost_decomposition(M_norm, decomp, theta=0.70, n_perm=50, seed=seed + 13)

    if float(np.min(M_raw)) >= -1e-9:
        M_nat = np.clip(M_raw, 0.0, None)
        game_native = solve_minimax_game(M_nat, lexicographic=True)
        rel_buf_native = game_native["rel_buffering"]
        rel_buf_norm_on_nat = game_norm["rel_buffering"]
        mn_raw = float(np.min(M_nat))
        mx_raw = float(np.max(M_nat))
        if mx_raw > mn_raw and game_native["v_mono"] > 1e-12:
            pred_ratio = (game_norm["v_mono"] * (mx_raw - mn_raw)) / (mn_raw + game_norm["v_mono"] * (mx_raw - mn_raw))
            origin_shift_err = abs(rel_buf_native - rel_buf_norm_on_nat * pred_ratio)
        else:
            origin_shift_err = 0.0
    else:
        rel_buf_native = np.nan
        rel_buf_norm_on_nat = np.nan
        origin_shift_err = np.nan

    row = {
        "eta2_host": decomp["eta2_host"],
        "eta2_path": decomp["eta2_path"],
        "eta2_main": decomp["eta2_main"],
        "eta2_gxg": decomp["eta2_gxg"],
        "eta2_svd1_raw": decomp["eta2_svd1_raw"],
        "eta2_svd1_cent": decomp["eta2_svd1_cent"],
        **mod_res,
        **th_sum,
        "v_mono": game_norm["v_mono"],
        "v_mix": game_norm["v_mix"],
        "w_dual": game_norm["w_dual"],
        "duality_gap": game_norm["duality_gap"],
        "v_unif": game_norm["v_unif"],
        "delta_mix": game_norm["delta_mix"],
        "rel_buffering": game_norm["rel_buffering"],
        "rel_buffering_native": rel_buf_native,
        "rel_buffering_norm_matched_nonneg": rel_buf_norm_on_nat,
        "origin_shift_identity_err": origin_shift_err,
        "h_eff_opt": game_norm["h_eff_opt"],
        "n_active_hosts": game_norm["n_active_hosts"],
        "v_2mix": game_norm["v_2mix"],
        "delta_2mix": game_norm["delta_2mix"],
        "frac_captured_by_2mix": game_norm["frac_captured_by_2mix"],
        "ub_gamma_tight": game_norm["ub_gamma_tight"],
        "ub_gamma_range": game_norm["ub_gamma_range"],
        "m_cross_joint": game_norm["m_cross_joint"],
        "m_cross_max": game_norm["m_cross_max"],
        "frontier_tightness_ratio": game_norm["frontier_tightness_ratio"],
        "n_tied_opt_monocultures": game_norm["n_tied_opt_monocultures"],
        "n_active_worst_strains": game_norm["n_active_worst_strains"],
        "has_diversity_advantage": game_norm["has_diversity_advantage"],
        **oos_res,
        **vc_50,
        "r_breadth_vir_raw_th30": vc_30["r_breadth_vir_raw"],
        "c_beta_contrib_th30": vc_30["c_beta_contrib"],
        "r_breadth_vir_raw_th70": vc_70["r_breadth_vir_raw"],
        "c_beta_contrib_th70": vc_70["c_beta_contrib"],
    }
    return row, th_curve
