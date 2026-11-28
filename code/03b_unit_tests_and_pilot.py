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

import hashlib
import importlib
import json
import numpy as np
from scipy.optimize import linprog
from scipy.special import expit
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
lib = importlib.import_module("03_coevolution_theory_lib")
rep_mod = importlib.import_module("04b_replicate_split_validation")


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [lo, hi]


def run_unit_tests_v4() -> dict:
    print("=== Running v4 Mathematical, Multi-Regime Negative-Control & Counterexample Unit Tests UT1-UT6 ===")
    rng = np.random.default_rng(20261127)
    ut_report = {}

    # -------------------------------------------------------------------------
    # UT1: Exact Nestedness Definitions (WNODF vs WNODA vs WINE_tiebroken vs WINE_fillonly)
    # -------------------------------------------------------------------------
    A_ce = np.array([[3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]], dtype=float)
    wnodf_ce_raw = lib.compute_wnodf_standard(A_ce)
    wnodf_ce_norm = lib.compute_wnodf_standard(lib.minmax_normalize(A_ce))
    wnoda_ce_raw = lib.compute_wnoda(A_ce)
    assert abs(wnodf_ce_raw - 0.0) <= 1e-12
    assert abs(wnodf_ce_norm - 50.0) <= 1e-12
    assert abs(wnoda_ce_raw - 100.0) <= 1e-12

    M_w2 = np.array([[4.0, 3.0], [2.0, 1.0]])
    xi2 = np.array([0.25, 0.75])
    yj2 = np.array([0.25, 0.75])
    win_fillonly = lib._wine_wincomp(M_w2, 4, xi2, yj2, tie_break_by_sum=False)
    win_tiebroken = lib._wine_wincomp(M_w2, 4, xi2, yj2, tie_break_by_sum=True)
    assert abs(win_fillonly - 0.4181547619047619) <= 1e-12
    assert abs(win_tiebroken - 0.5818452380952381) <= 1e-12

    max_gamma_err = 0.0
    max_ss_err = 0.0
    min_wnoda_add = 100.0
    for _ in range(50):
        H = int(rng.integers(5, 14))
        P = int(rng.integers(5, 14))
        alpha = np.sort(rng.uniform(0.5, 5.0, size=H))[::-1] + np.linspace(0.5, 0.0, H)
        beta = np.sort(rng.uniform(0.5, 5.0, size=P))[::-1] + np.linspace(0.5, 0.0, P)
        M_add = 1.0 + alpha[:, None] + beta[None, :]
        d = lib.decompose_additive(M_add)
        max_gamma_err = max(max_gamma_err, float(np.max(np.abs(d["gamma"]))))
        max_ss_err = max(max_ss_err, abs(d["ss_tot"] - (d["ss_host"] + d["ss_path"] + d["ss_gxg"])))
        min_wnoda_add = min(min_wnoda_add, lib.compute_wnoda(M_add))
    assert max_gamma_err <= 1e-12 and max_ss_err <= 1e-10 and min_wnoda_add >= 99.999999

    M_stair = np.zeros((10, 10), dtype=float)
    for i in range(10):
        for j in range(10):
            if i + j >= 9:
                M_stair[i, j] = float(i + j - 8)
    wine_stair = lib.compute_wine_standard(M_stair, nreps=60, seed=11, tie_break_by_sum=True)
    wine_rand = lib.compute_wine_standard(rng.uniform(0.1, 1.0, size=(10, 10)), nreps=60, seed=12, tie_break_by_sum=True)
    assert wine_stair > 0.70 and abs(wine_rand) < 0.15

    ut_report["UT1"] = {
        "status": "PASS",
        "counterexample_wnodf_raw": wnodf_ce_raw,
        "counterexample_wnodf_norm": wnodf_ce_norm,
        "counterexample_wnoda_raw": wnoda_ce_raw,
        "wine_2x2_internal_fillonly": win_fillonly,
        "wine_2x2_internal_tiebroken": win_tiebroken,
        "max_gamma_err_50_additive": max_gamma_err,
        "max_ss_orthogonality_err": max_ss_err,
        "min_wnoda_50_additive": min_wnoda_add,
        "wine_staircase": wine_stair,
        "wine_random": wine_rand,
    }
    print(f"  [PASS] UT1: WNODF/WNODA exact, WINE 2x2 fillonly={win_fillonly:.4f} vs tiebroken={win_tiebroken:.4f}")

    # -------------------------------------------------------------------------
    # UT2: Zero-Crossover Gate, Balanced 4x4 Block Positive Control, Scale-Sensitivity Check,
    #      and Honest Multi-Regime Calibration Stress Test (Homoskedastic + Non-Exchangeable Errors)
    # -------------------------------------------------------------------------
    a_v = np.linspace(-2.5, 2.5, 12)
    b_v = np.linspace(-2.5, 2.5, 15)
    S = a_v[:, None] + b_v[None, :]
    noiseless_links = {
        "pure_linear": S,
        "pure_rank1": np.outer(np.exp(0.6 * a_v), np.exp(0.6 * b_v)),
        "pure_logistic": expit(S),
        "pure_clip01": np.clip((S + 3.0) / 6.0, 0.0, 1.0),
        "pure_cloglog": 1.0 - np.exp(-np.exp(0.7 * S)),
        "pure_cubic": S ** 3,
        "pure_steep_floor": 0.1 + 0.9 * expit(2.5 * S),
    }
    noiseless_audit = {}
    for name, raw_mat in noiseless_links.items():
        Mn = lib.minmax_normalize(raw_mat)
        res = lib.residual_modularity_and_nestedness_suite(Mn, lib.decompose_additive(Mn), n_perm=80, n_perm_mono=40, seed=77)
        assert res["host_cross_count"] == 0 and res["strain_cross_count"] == 0, f"UT2 {name}: non-zero crossovers!"
        # NOTE: Q_mono_z == 0 and Q_mono_p == 1 hold by definition of the exact zero-crossover gate!
        assert res["Q_mono_z"] == 0.0 and res["Q_mono_p"] == 1.0, f"UT2 {name}: Q_mono_z != 0!"
        noiseless_audit[name] = {
            "Q_signed_resid_z": res["Q_signed_resid_z"],
            "Q_signed_log05_z": res["Q_signed_log05_z"],
            "Q_signed_logit_z": res["Q_signed_logit_z"],
            "Q_mono_z": res["Q_mono_z"],
            "host_cross_count": res["host_cross_count"],
            "eta2_nonmono": res["eta2_nonmono"],
        }
    assert noiseless_audit["pure_logistic"]["Q_signed_logit_z"] > 4.0
    assert noiseless_audit["pure_clip01"]["Q_signed_logit_z"] > 4.0

    # Balanced zero-main-effect pure block GxG positive controls (previously crashed with NoneType!)
    # 4x4 balanced block: exact theoretical max Q_mono_resid=0.50, 2 modules (noting finite-size 4x4 permutation discreteness)
    block_4x4 = np.array([
        [0.1, 0.2, 0.8, 0.9],
        [0.2, 0.1, 0.9, 0.8],
        [0.8, 0.9, 0.1, 0.2],
        [0.9, 0.8, 0.2, 0.1],
    ], dtype=float)
    r_blk4 = lib.evaluate_monotone_link_adjusted_modularity(block_4x4, n_perm=80, seed=88)
    assert abs(r_blk4["eta2_nonmono"] - 1.0) <= 1e-12
    assert abs(r_blk4["Q_mono_resid"] - 0.50) <= 1e-12 and r_blk4["Q_mono_modules"] == 2 and r_blk4["Q_mono_z"] > 1.0
    # 8x8 balanced zero-main-effect block + noisy perturbation: high power verified!
    block_8x8 = np.block([
        [np.full((4, 4), 0.15), np.full((4, 4), 0.85)],
        [np.full((4, 4), 0.85), np.full((4, 4), 0.15)],
    ])
    r_blk8 = lib.evaluate_monotone_link_adjusted_modularity(block_8x8, n_perm=80, seed=88)
    assert abs(r_blk8["eta2_nonmono"] - 1.0) <= 1e-12 and abs(r_blk8["Q_mono_resid"] - 0.50) <= 1e-12
    assert r_blk8["Q_mono_z"] > 5.0 and r_blk8["Q_mono_p"] <= 0.025
    r_blk8_pert = lib.evaluate_monotone_link_adjusted_modularity(
        lib.minmax_normalize(np.clip(block_8x8 + rng.normal(0.0, 0.05, size=(8, 8)), 0.0, 1.0)),
        n_perm=80, seed=89,
    )
    assert r_blk8_pert["Q_mono_z"] > 4.0 and r_blk8_pert["Q_mono_p"] <= 0.025

    # Strictly-increasing transformation audit: exact 2x2 crossovers are strictly invariant, while Q_mono depends on scale
    M_sc = lib.minmax_normalize(expit(0.7 * S) + rng.normal(0.0, 0.12, size=S.shape))
    r_id = lib.evaluate_monotone_link_adjusted_modularity(M_sc, n_perm=40, seed=91)
    r_sq = lib.evaluate_monotone_link_adjusted_modularity(lib.minmax_normalize(M_sc ** 2), n_perm=40, seed=91)
    assert r_id["host_cross_count"] == r_sq["host_cross_count"]
    assert r_id["strain_cross_count"] == r_sq["strain_cross_count"]

    # Homoskedastic observed-scale noisy monotone controls (5 links x 6 seeds = 30 trials)
    noisy_links = {
        "noisy_logistic": expit(S),
        "noisy_clip01": np.clip((S + 3.0) / 6.0, 0.0, 1.0),
        "noisy_cloglog": 1.0 - np.exp(-np.exp(0.7 * S)),
        "noisy_steep_floor": 0.1 + 0.9 * expit(2.5 * S),
        "noisy_rank1": lib.minmax_normalize(np.outer(np.exp(0.6 * a_v), np.exp(0.6 * b_v))),
    }
    noisy_audit = {}
    total_noisy_fp_z = 0
    total_noisy_fp_p = 0
    total_noisy_n = 0
    for lname, base_m in noisy_links.items():
        zs_mono = []
        ps_mono = []
        zs_lin = []
        for tr in range(6):
            Mn = lib.minmax_normalize(np.clip(base_m + rng.normal(0.0, 0.06, size=S.shape), 0.0, 1.0))
            rm = lib.evaluate_monotone_link_adjusted_modularity(Mn, n_perm=40, seed=400 + tr)
            rl = lib.residual_modularity_and_nestedness_suite(Mn, lib.decompose_additive(Mn), n_perm=40, n_perm_mono=20, seed=400 + tr)
            zs_mono.append(rm["Q_mono_z"])
            ps_mono.append(rm["Q_mono_p"])
            zs_lin.append(rl["Q_signed_resid_z"])
            total_noisy_n += 1
            if rm["Q_mono_z"] > 1.96:
                total_noisy_fp_z += 1
            if rm["Q_mono_p"] <= 0.05:
                total_noisy_fp_p += 1
        noisy_audit[lname] = {
            "Q_mono_z_mean": float(np.mean(zs_mono)),
            "Q_mono_z_max": float(np.max(zs_mono)),
            "Q_lin_z_mean": float(np.mean(zs_lin)),
            "fpr_gt_196": float(np.mean(np.array(zs_mono) > 1.96)),
            "fpr_p_le_005": float(np.mean(np.array(ps_mono) <= 0.05)),
        }
    noisy_fpr_z = total_noisy_fp_z / float(total_noisy_n)
    noisy_fpr_ci = clopper_pearson_ci(total_noisy_fp_z, total_noisy_n)
    assert noisy_fpr_z <= 0.15

    # Honest non-exchangeable / latent-noise / count / heteroskedastic stress test (20 trials per regime)
    # Explicitly documents where exchangeable residual permutation anti-conservatism arises!
    T_log = expit(S)
    sd_het = np.full(S.shape, 0.015)
    sd_het[:6, :8] = 0.15
    sd_het[6:, 8:] = 0.15
    stress_audit = {}
    for smode in ["latent_logistic_sd04", "latent_cloglog_sd04", "mult_lognormal_sd04", "binomial_10", "heteroskedastic_block_sd"]:
        zs_s = []
        ps_s = []
        for tr in range(20):
            r_tr = np.random.default_rng(10000 + tr)
            if smode == "latent_logistic_sd04":
                A_s = expit(S + r_tr.normal(0.0, 0.4, size=S.shape))
            elif smode == "latent_cloglog_sd04":
                A_s = 1.0 - np.exp(-np.exp(0.7 * (S + r_tr.normal(0.0, 0.4, size=S.shape))))
            elif smode == "mult_lognormal_sd04":
                A_s = np.exp(0.5 * (S + r_tr.normal(0.0, 0.4, size=S.shape)))
            elif smode == "binomial_10":
                A_s = r_tr.binomial(10, T_log) / 10.0
            else:
                A_s = T_log + r_tr.normal(0.0, sd_het)
            rs = lib.evaluate_monotone_link_adjusted_modularity(lib.minmax_normalize(A_s), n_perm=40, seed=12000 + tr)
            zs_s.append(rs["Q_mono_z"])
            ps_s.append(rs["Q_mono_p"])
        stress_audit[smode] = {
            "n_trials": 20,
            "Q_mono_z_mean": float(np.mean(zs_s)),
            "fpr_gt_196": float(np.mean(np.array(zs_s) > 1.96)),
            "fpr_p_le_005": float(np.mean(np.array(ps_s) <= 0.05)),
        }

    # Main-effect + block-modular GxG positive control
    blk = np.zeros_like(S)
    blk[:6, :7] = 0.25
    blk[6:, 7:] = 0.25
    blk[:6, 7:] = -0.25
    blk[6:, :7] = -0.25
    M_pos = lib.minmax_normalize(np.clip(expit(0.7 * S) + blk, 0.0, 1.0))
    res_pos = lib.residual_modularity_and_nestedness_suite(M_pos, lib.decompose_additive(M_pos), n_perm=80, n_perm_mono=60, seed=101)
    assert res_pos["Q_mono_z"] > 5.0 and res_pos["host_cross_rate"] > 0.15

    max_barber_err = 0.0
    for _ in range(30):
        X = rng.uniform(0.0, 1.0, size=(10, 12))
        dx = lib.decompose_additive(X)
        B_b = X - np.outer(X.sum(1), X.sum(0)) / X.sum()
        B_id = dx["gamma"] - np.outer(dx["alpha"], dx["beta"]) / dx["mu"]
        max_barber_err = max(max_barber_err, float(np.max(np.abs(B_b - B_id))))
    assert max_barber_err <= 1e-12

    ut_report["UT2"] = {
        "status": "PASS",
        "zero_crossover_gate_note": "On noiseless monotone links (0 strict 2x2 crossovers), Q_mono_z=0 and Q_mono_p=1 hold by definition of the zero-crossover gate.",
        "noiseless_7links_identical_pipeline": noiseless_audit,
        "balanced_block_positive_controls": {
            "block_4x4_eta2_nonmono": r_blk4["eta2_nonmono"],
            "block_4x4_Q_mono_resid": r_blk4["Q_mono_resid"],
            "block_4x4_Q_mono_z": r_blk4["Q_mono_z"],
            "block_4x4_Q_mono_p": r_blk4["Q_mono_p"],
            "block_8x8_Q_mono_z": r_blk8["Q_mono_z"],
            "block_8x8_Q_mono_p": r_blk8["Q_mono_p"],
            "block_8x8_perturbed_Q_mono_z": r_blk8_pert["Q_mono_z"],
            "block_8x8_perturbed_Q_mono_p": r_blk8_pert["Q_mono_p"],
        },
        "scale_sensitivity_check": {
            "host_cross_identical": (r_id["host_cross_count"] == r_sq["host_cross_count"]),
            "Q_mono_z_identity": r_id["Q_mono_z"],
            "Q_mono_z_squared": r_sq["Q_mono_z"],
        },
        "noisy_homoskedastic_5links_30trials": noisy_audit,
        "noisy_homoskedastic_fpr_gt_196": noisy_fpr_z,
        "noisy_homoskedastic_fpr_95ci": noisy_fpr_ci,
        "nonexchangeable_stress_test_20trials": stress_audit,
        "positive_control_blockGxG": {
            "Q_signed_resid_z": res_pos["Q_signed_resid_z"],
            "Q_signed_log05_z": res_pos["Q_signed_log05_z"],
            "Q_signed_logit_z": res_pos["Q_signed_logit_z"],
            "Q_mono_z": res_pos["Q_mono_z"],
            "host_cross_rate": res_pos["host_cross_rate"],
            "eta2_nonmono": res_pos["eta2_nonmono"],
        },
        "max_barber_identity_err": max_barber_err,
    }
    print(
        f"  [PASS] UT2: balanced 4x4 Q_mono_z={r_blk4['Q_mono_z']:+.2f} (P={r_blk4['Q_mono_p']:.4f}) | "
        f"homoskedastic FPR={noisy_fpr_z:.1%} (95% CI {noisy_fpr_ci[0]:.1%}-{noisy_fpr_ci[1]:.1%}) | "
        f"non-exchangeable stress FPRs logged: het={stress_audit['heteroskedastic_block_sd']['fpr_p_le_005']:.0%}, bin10={stress_audit['binomial_10']['fpr_p_le_005']:.0%}, lognorm={stress_audit['mult_lognormal_sd04']['fpr_gt_196']:.0%}"
    )

    # -------------------------------------------------------------------------
    # UT3: Matched-Budget Binary Threshold Instability & Curveball Exact Conservation
    # -------------------------------------------------------------------------
    B_6 = np.array([
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 0],
    ], dtype=np.int8)
    nulls_6 = lib.generate_curveball_nulls(B_6, n_perm=200, rng=np.random.default_rng(123))
    assert all(np.array_equal(x.sum(1), B_6.sum(1)) and np.array_equal(x.sum(0), B_6.sum(0)) for x in nulls_6)

    H2, P2 = 16, 16
    blk2 = np.zeros((H2, P2))
    blk2[:8, :8] = 0.28
    blk2[8:, 8:] = 0.28
    blk2[:8, 8:] = -0.28
    blk2[8:, :8] = -0.28
    M_pt = lib.minmax_normalize(0.5 + np.linspace(0.45, 0.0, H2)[:, None] + np.linspace(0.45, 0.0, P2)[None, :] + blk2 + rng.normal(0.0, 0.02, size=(H2, P2)))
    th_sum, _ = lib.analyze_threshold_instability(M_pt, lib.decompose_additive(M_pt), n_perm=100, seed=202, n_restarts=4, n_noise_null=4)
    assert th_sum["any_classification_flip"] and th_sum["any_classification_flip_p025"]

    ut_report["UT3"] = {
        "status": "PASS",
        "curveball_degree_exact_200": True,
        "obs_and_null_budget_matched": True,
        "synthetic_regimes_z": th_sum["regimes_observed"],
        "synthetic_regimes_p025": th_sum["regimes_observed_p025"],
        "synthetic_z_Q_span": th_sum["z_Q_span"],
        "synthetic_z_Q_span_excess": th_sum["z_Q_span_excess"],
    }
    print(f"  [PASS] UT3: Matched-budget Curveball exact=True, regimes={th_sum['regimes_observed']}")

    # -------------------------------------------------------------------------
    # UT4: Proposition 1a-c, 4x4 Counterexample, Repaired 1c, & True O(P log P) 2-Mix
    # -------------------------------------------------------------------------
    max_delta_mono = 0.0
    max_mjoint_mono = 0.0
    max_dual_mono = 0.0
    for t in range(100):
        Ht = int(rng.integers(4, 14))
        Pt = int(rng.integers(4, 14))
        at = rng.normal(0.0, 1.0, size=Ht)
        bt = rng.normal(0.0, 1.0, size=Pt)
        Sm = at[:, None] + bt[None, :]
        kind = t % 5
        if kind == 0:
            Mt = lib.minmax_normalize(Sm)
        elif kind == 1:
            Mt = lib.minmax_normalize(np.exp(Sm * 0.7))
        elif kind == 2:
            Mt = lib.minmax_normalize(expit(Sm))
        elif kind == 3:
            Mt = lib.minmax_normalize(np.clip(Sm, -1.5, 1.5))
        else:
            Mt = lib.minmax_normalize(1.0 - np.exp(-np.exp(0.6 * Sm)))
        gt = lib.solve_minimax_game(Mt)
        max_delta_mono = max(max_delta_mono, gt["delta_mix"])
        max_mjoint_mono = max(max_mjoint_mono, gt["m_cross_joint"])
        max_dual_mono = max(max_dual_mono, gt["duality_gap"])
    assert max_delta_mono <= 1e-12 and max_mjoint_mono <= 1e-12 and max_dual_mono <= 1e-10

    M_tied = np.array([[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]], dtype=float)
    g_tied = lib.solve_minimax_game(M_tied)
    assert abs(g_tied["m_cross_max"] - 0.5) <= 1e-12 and abs(g_tied["m_cross_joint"]) <= 1e-12 and abs(g_tied["delta_mix"]) <= 1e-12

    A_4 = np.array([[.4, .4, .1, .1], [.5, .5, .5, .5], [.5, .5, .5, .5], [.8, .8, .8, .8]], dtype=float)
    G_break = np.array([[0, 0, 0, 0], [-.4, -.4, .4, .4], [.4, .4, -.4, -.4], [0, 0, 0, 0]], dtype=float)
    G_safe = np.array([[0, 0, 0, 0], [0, 0, .3, -.3], [0, 0, -.3, .3], [0, 0, 0, 0]], dtype=float)
    g_base = lib.solve_minimax_game(A_4)
    g_break = lib.solve_minimax_game(A_4 + G_break)
    g_safe = lib.solve_minimax_game(A_4 + G_safe)
    assert abs(g_base["delta_mix"]) <= 1e-12
    assert abs(g_break["delta_mix"] - (0.4 - 0.3181818181818182)) <= 1e-9
    assert abs(g_break["m_cross_joint"] - 0.3) <= 1e-9
    assert abs(g_safe["delta_mix"]) <= 1e-12 and abs(g_safe["m_cross_joint"]) <= 1e-12

    M_20 = rng.uniform(0.0, 1.0, size=(20, 15))
    r2_fast = lib.solve_exact_all_pairs_2mix(M_20)
    v_brute = float(np.min(np.max(M_20, axis=1)))
    for i in range(20):
        for j in range(i + 1, 20):
            res2 = linprog(
                c=np.array([0.0, 1.0]),
                A_ub=np.column_stack([M_20[i] - M_20[j], -np.ones(15)]),
                b_ub=-M_20[j],
                bounds=[(0.0, 1.0), (None, None)],
                method="highs",
            )
            if res2.success and res2.fun < v_brute:
                v_brute = float(res2.fun)
    err_2mix = abs(r2_fast["v_2mix"] - v_brute)
    assert err_2mix <= 1e-12

    ut_report["UT4"] = {
        "status": "PASS",
        "max_delta_100_monotone_5links": max_delta_mono,
        "max_mjoint_100_monotone_5links": max_mjoint_mono,
        "max_duality_gap": max_dual_mono,
        "tied_counterexample_m_cross_max": g_tied["m_cross_max"],
        "tied_counterexample_m_cross_joint": g_tied["m_cross_joint"],
        "prop1c_4x4_counterexample_delta_mix": g_break["delta_mix"],
        "prop1c_4x4_counterexample_m_joint": g_break["m_cross_joint"],
        "prop1c_4x4_repaired_delta_mix": g_safe["delta_mix"],
        "exact_O_PlogP_2mix_err_H20": err_2mix,
    }
    print(f"  [PASS] UT4: 100 monotone links delta={max_delta_mono:.2e}, 4x4 CE delta={g_break['delta_mix']:.4f} vs repaired={g_safe['delta_mix']:.1f}, 2mix_err={err_2mix:.2e}")

    # -------------------------------------------------------------------------
    # UT5: Clipping-Consistent Virulence-Cost Identity & Symmetric Lexicographic LP Tie-Break
    # -------------------------------------------------------------------------
    M_vc = lib.minmax_normalize(
        0.3 + np.linspace(0.0, 0.4, 12)[:, None] + np.linspace(0.0, 0.5, 20)[None, :] + rng.normal(0.0, 0.15, size=(12, 20))
    )
    vc_res = lib.analyze_virulence_cost_decomposition(M_vc, lib.decompose_additive(M_vc), theta=0.50, n_perm=100, seed=303)
    assert vc_res["vc_estimable"] and vc_res["vc_identity_err"] <= 1e-12 and vc_res["vc_null_max_identity_err"] <= 1e-12

    M_flat = np.array([[0.5, 0.5, 0.5], [0.5, 0.1, 0.1], [0.8, 0.0, 0.0]], dtype=float)
    p_lex, v_lex, _ = lib._solve_primal_p_and_v(M_flat, lexicographic=True)
    assert abs(v_lex - 0.5) <= 1e-10
    assert float(np.mean(p_lex @ M_flat)) <= float(np.mean(M_flat[1])) + 1e-9

    ut_report["UT5"] = {
        "status": "PASS",
        "vc_obs_identity_err": vc_res["vc_identity_err"],
        "vc_null_max_identity_err_100draws": vc_res["vc_null_max_identity_err"],
        "lexicographic_flat_face_mean_burden": float(np.mean(p_lex @ M_flat)),
    }
    print(f"  [PASS] UT5: VC obs/null err <= {max(vc_res['vc_identity_err'], vc_res['vc_null_max_identity_err']):.2e}, lex LP verified")

    # -------------------------------------------------------------------------
    # UT6: Replicate-Split Controls: (a) Additive+Noise Averaging & (b) Pure Logistic Curvature Trap
    # -------------------------------------------------------------------------
    true_gains = []
    noisy_halfB_gains = []
    for t in range(20):
        M_true = lib.minmax_normalize(np.linspace(0.0, 0.5, 10)[:, None] + np.linspace(0.0, 0.5, 40)[None, :])
        M_A = M_true + rng.normal(0.0, 0.08, size=M_true.shape)
        M_B = M_true + rng.normal(0.0, 0.08, size=M_true.shape)
        i_m = lib._pick_best_mono_idx(M_A)
        p_m, _, _ = lib._solve_primal_p_and_v(M_A, lexicographic=True)
        v_mono_true_opt = float(np.min(np.max(M_true, axis=1)))
        true_gains.append(float(np.max(M_true[i_m]) - np.max(p_m @ M_true)))
        noisy_halfB_gains.append(float(np.max(M_B[i_m]) - np.max(p_m @ M_B)))
        assert float(np.max(p_m @ M_true)) >= v_mono_true_opt - 1e-12
    assert float(np.mean(true_gains)) <= 1e-6
    assert float(np.mean(noisy_halfB_gains)) > 0.003

    # Pure logistic main-effect matrix + independent Gaussian replicates (SD=0.04, 10 reps/cell):
    # Linear gamma split-half r falsely spikes (>0.90), while monotone-adjusted r_mono collapses (~0.00)!
    a_l = np.linspace(-2.5, 2.5, 8)
    b_l = np.linspace(-2.5, 2.5, 10)
    T_l = expit(a_l[:, None] + b_l[None, :])
    rng_l = np.random.default_rng(9041)
    hosts_l, strains_l = list(range(8)), list(range(10))
    cells_l = {(i, j): T_l[i, j] + rng_l.normal(0.0, 0.04, size=10) for i in hosts_l for j in strains_l}
    r_log_rep = rep_mod.run_replicate_split_matrix(cells_l, hosts_l, strains_l, n_splits=20, n_loso_splits=5, seed=9042)
    assert r_log_rep["gamma_split_half_r"] > 0.85, f"Expected linear r > 0.85 on pure logistic, got {r_log_rep['gamma_split_half_r']}"
    assert r_log_rep["mono_split_half_r"] < 0.25 and (r_log_rep["gamma_split_half_r"] - r_log_rep["mono_split_half_r"]) > 0.70, (
        f"Expected monotone r_mono << r_lin on pure logistic, got r_mono={r_log_rep['mono_split_half_r']}"
    )

    ut_report["UT6"] = {
        "status": "PASS",
        "additive_noise_eval_on_noisefree_truth_mean_gain": float(np.mean(true_gains)),
        "additive_noise_eval_on_noisy_halfB_mean_gain": float(np.mean(noisy_halfB_gains)),
        "pure_logistic_linear_r": r_log_rep["gamma_split_half_r"],
        "pure_logistic_mono_r": r_log_rep["mono_split_half_r"],
        "pure_logistic_rep_worst_gain": r_log_rep["rep_split_worst_gain"],
    }
    print(
        f"  [PASS] UT6: Additive+noise truth={np.mean(true_gains):+.4f} vs noisy B={np.mean(noisy_halfB_gains):+.4f} | "
        f"Pure logistic r_lin={r_log_rep['gamma_split_half_r']:+.3f} vs r_mono={r_log_rep['mono_split_half_r']:+.3f}"
    )

    return ut_report


def main() -> None:
    for fname, sname in [
        ("preanalysis_protocol.json", "preanalysis_protocol.sha256"),
        ("split_lock.json", "split_lock.sha256"),
        ("protocol_v2_revision_amendment.json", "protocol_v2_revision_amendment.sha256"),
        ("protocol_v3_revision_amendment.json", "protocol_v3_revision_amendment.sha256"),
        ("protocol_v4_revision_amendment.json", "protocol_v4_revision_amendment.sha256"),
    ]:
        p = ROOT / "protocol" / fname
        if fname == "protocol_v4_revision_amendment.json" and not p.exists():
            continue
        expected = (ROOT / "protocol" / sname).read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {fname}"

    ut = run_unit_tests_v4()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "unit_test_report.json").write_text(json.dumps(ut, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\nSaved results/unit_test_report.json (UT1-UT6 ALL PASS)")


if __name__ == "__main__":
    main()
