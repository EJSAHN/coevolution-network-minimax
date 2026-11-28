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

import concurrent.futures
import hashlib
import importlib
import json
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr, wilcoxon
import openpyxl
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
lib = importlib.import_module("03_coevolution_theory_lib")


def exact_sign_flip_p(diffs: np.ndarray) -> float:
    x = np.asarray(diffs, dtype=float)
    x = x[np.isfinite(x)]
    K = len(x)
    if K == 0:
        return float("nan")
    obs = abs(float(np.mean(x)))
    if K <= 18:
        n_comb = 1 << K
        signs = ((np.arange(n_comb, dtype=np.uint32)[:, None] >> np.arange(K, dtype=np.uint32)) & 1) * 2.0 - 1.0
        means = np.abs((signs @ x) / K)
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(20261127)
    signs = rng.choice([-1.0, 1.0], size=(50000, K))
    means = np.abs((signs @ x) / K)
    return float((1 + np.sum(means >= obs - 1e-12)) / 50001.0)


def safe_wilcoxon_p(diffs: np.ndarray) -> float:
    x = np.asarray(diffs, dtype=float)
    x = x[np.isfinite(x)]
    nz = x[np.abs(x) > 1e-12]
    if len(nz) < 3:
        return float("nan")
    try:
        return float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue)
    except Exception:
        return float(wilcoxon(nz, alternative="two-sided").pvalue)


def classify_data_origin(row: pd.Series) -> str:
    mid = str(row["matrix_id"])
    src = str(row["source_id"])
    if mid in ("moury_M10", "moury_M11"):
        return "main_effect_logistic_fit_published"
    if mid in ("moury_M01", "moury_M02", "moury_M03", "moury_M04", "moury_M19", "moury_M20"):
        return "published_adjusted_summary_raw_reps_available"
    if src == "moury2021_zenodo":
        if mid in ("moury_M05", "moury_M07", "moury_M09", "moury_M16"):
            return "published_cell_summary_only"
        return "published_cell_mean_raw_reps_available"
    if src == "caseys2021_dryad":
        return "model_lsmean_raw_reps_available"
    if src in ("dutta2021_dryad", "usda_adc_macrophomina", "blatnik2022_zenodo", "laine2018_dryad", "hillung2014_dryad"):
        return "raw_replicate_cell_mean"
    if src == "ruud2019_dryad":
        return "published_cell_summary_only"
    if src == "gurney2017_dryad":
        return "experimental_coevolution_assay"
    return "published_cell_summary_only"


def _worker_eval(task: tuple) -> tuple:
    row_dict, mat_path_str, seed, n_perm_mod, n_perm_mono, n_perm_bin, n_perm_vc, thresholds, n_noise_bin = task
    df_m = pd.read_csv(mat_path_str, index_col=0)
    res, curve = lib.analyze_single_matrix(
        df_m.to_numpy(dtype=float),
        seed=seed,
        n_perm_mod=n_perm_mod,
        n_perm_mono=n_perm_mono,
        n_perm_bin=n_perm_bin,
        n_perm_vc=n_perm_vc,
        thresholds=thresholds,
        n_noise_null_bin=n_noise_bin,
        n_split50=40,
        n_null_loso=15,
        n_noise_reps=30,
    )
    mid = row_dict["matrix_id"]
    for c in curve:
        c["matrix_id"] = mid
        c["split"] = row_dict["split"]
        c["parasite_cluster"] = row_dict["parasite_cluster"]
    return ({**row_dict, **res}, curve)


def verify_frozen_protocols() -> tuple:
    proto_path = ROOT / "protocol" / "preanalysis_protocol.json"
    proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    assert proto_sha == (ROOT / "protocol" / "preanalysis_protocol.sha256").read_text(encoding="utf-8").split()[0]

    split_path = ROOT / "protocol" / "split_lock.json"
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert split_sha == (ROOT / "protocol" / "split_lock.sha256").read_text(encoding="utf-8").split()[0]

    v2_path = ROOT / "protocol" / "protocol_v2_revision_amendment.json"
    v2_sha = hashlib.sha256(v2_path.read_bytes()).hexdigest()
    assert v2_sha == (ROOT / "protocol" / "protocol_v2_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]

    v3_path = ROOT / "protocol" / "protocol_v3_revision_amendment.json"
    v3_sha = hashlib.sha256(v3_path.read_bytes()).hexdigest()
    assert v3_sha == (ROOT / "protocol" / "protocol_v3_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]

    v4_path = ROOT / "protocol" / "protocol_v4_revision_amendment.json"
    v4_sha = None
    if v4_path.exists():
        v4_sha = hashlib.sha256(v4_path.read_bytes()).hexdigest()
        assert v4_sha == (ROOT / "protocol" / "protocol_v4_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]

    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    assert proto["split_lock_sha256"] == split_sha
    assert v3["v1_protocol_sha256"] == proto_sha
    assert v3["v2_amendment_sha256"] == v2_sha
    print(f"[VERIFIED] v1={proto_sha[:10]}, split={split_sha[:10]}, v2={v2_sha[:10]}, v3={v3_sha[:10]}" + (f", v4={v4_sha[:10]}" if v4_sha else ""))
    return proto, v3


def aggregate_clusters(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    num_cols = [
        "H_hosts", "P_pathogens", "n_cells",
        "eta2_host", "eta2_path", "eta2_main", "eta2_gxg",
        "eta2_svd1_raw", "eta2_svd1_cent",
        "eta2_main_log05", "eta2_gxg_log05", "eta2_main_log01", "eta2_gxg_log01",
        "eta2_main_logit", "eta2_gxg_logit",
        "r2_mono", "eta2_nonmono", "host_cross_rate", "host_cross_rate_nontied",
        "strain_cross_rate", "tau_host_concordance",
        "Q_mono_resid", "Q_mono_modules", "Q_mono_null_mean", "Q_mono_z", "Q_mono_p",
        "barber_identity_err", "null_clip_rate_mean", "null_margin_drift_max",
        "wnodf_raw", "wnodf_int9", "wnodf_additive", "wnodf_gamma_pos", "wnodf_collapse_pos",
        "wnoda_raw", "wnoda_additive", "wnoda_gamma_pos", "wnoda_collapse_pos",
        "wine_raw", "wine_fillonly_raw", "wine_int9", "wine_additive", "wine_gamma_pos", "wine_collapse_pos",
        "spectral_nestedness_raw", "spectral_nestedness_gamma_pos",
        "Q_raw", "Q_raw_z", "Q_raw_p",
        "Q_pos_resid", "Q_pos_resid_z", "Q_pos_resid_p",
        "Q_signed_resid", "Q_signed_resid_modules", "Q_signed_resid_z", "Q_signed_resid_p",
        "Q_signed_resid_z_clipped_null", "Q_signed_resid_p_clipped_null",
        "Q_signed_resid_z_rowshuf", "Q_signed_resid_p_rowshuf",
        "Q_signed_log05", "Q_signed_log05_z", "Q_signed_log05_p",
        "Q_signed_log01", "Q_signed_log01_z", "Q_signed_log01_p",
        "Q_signed_logit", "Q_signed_logit_z", "Q_signed_logit_p",
        "n_valid_thresholds", "n_distinct_regimes",
        "z_nodf_span", "z_nodf_span_null_mean", "z_nodf_span_excess",
        "z_Q_span", "z_Q_span_null_mean", "z_Q_span_excess",
        "flip_rate_null_mean", "flip_excess_vs_null", "flip_rate_p025_null_mean", "flip_p025_excess_vs_null",
        "v_mono", "v_mix", "v_unif", "delta_mix", "rel_buffering",
        "rel_buffering_native", "rel_buffering_norm_matched_nonneg", "origin_shift_identity_err",
        "delta_mix_null_mean", "delta_mix_null_unclip_mean",
        "delta_mix_excess_vs_null", "delta_mix_excess_vs_unclip_null",
        "rel_buffering_null_mean", "rel_buffering_excess_vs_null",
        "h_eff_opt", "n_active_hosts", "v_2mix", "delta_2mix", "frac_captured_by_2mix",
        "ub_gamma_tight", "ub_gamma_range", "m_cross_joint", "m_cross_max", "frontier_tightness_ratio",
        "loso_worst_mono", "loso_worst_mix", "loso_worst_gain", "loso_worst_rel", "loso_mean_gain",
        "loso_untied_worst_gain", "loso_untied_mean_gain",
        "loso_2mix_worst_gain", "loso_2mix_mean_gain", "loso_fold_train_m_joint",
        "loso_null_worst_gain_mean", "loso_null_mean_gain_mean", "loso_worst_excess_vs_null",
        "split50_worst_gain", "split50_mean_gain", "split50_train_m_joint",
        "split50_null_train_m_joint", "split50_null_worst_gain",
        "noise05_worst_gain", "noise05_mean_gain", "noise10_worst_gain", "noise10_mean_gain",
        "r_breadth_vir_raw", "c_beta_contrib", "c_alpha_contrib", "c_gamma_contrib",
        "r_breadth_gamma_cond", "r_breadth_gamma_null_mean", "r_breadth_gamma_null_unclip_mean",
        "delta_r_breadth_gamma_adj", "delta_r_breadth_gamma_adj_unclip",
        "r_tf_breadth_mean_raw", "r_tf_breadth_peak_gamma", "r_tf_peak_gamma_null_mean", "delta_r_tf_peak_gamma_adj",
        "r_breadth_vir_raw_th30", "c_beta_contrib_th30", "r_breadth_vir_raw_th70", "c_beta_contrib_th70",
    ]
    rows = []
    for key, grp in df.groupby(group_col, sort=True):
        rec = {
            group_col: key,
            "n_matrices": int(len(grp)),
            "taxon": grp["taxon"].mode().iloc[0],
            "trophic_mode": grp["trophic_mode"].mode().iloc[0],
            "host_life_history": grp["host_life_history"].mode().iloc[0],
            "host_context": grp["host_context"].mode().iloc[0],
            "any_flip_rate": float(grp["any_classification_flip"].astype(float).mean()),
            "any_flip_p025_rate": float(grp["any_classification_flip_p025"].astype(float).mean()),
            "any_flip_p05_rate": float(grp["any_classification_flip_p05"].astype(float).mean()),
            "direct_gfg_ma_rate": float(grp["direct_gfg_ma_reversal"].astype(float).mean()),
            "has_div_adv_rate": float(grp["has_diversity_advantage"].astype(float).mean()),
            "q_mono_gt_196_rate": float((grp["Q_mono_z"] > 1.96).mean()),
            "q_mono_p05_rate": float((grp["Q_mono_p"] <= 0.05).mean()),
            "q_mono_p025_rate": float((grp["Q_mono_p"] <= 0.025).mean()),
            "q_sig_lin_gt_196_rate": float((grp["Q_signed_resid_z"] > 1.96).mean()),
            "q_sig_log05_gt_196_rate": float((grp["Q_signed_log05_z"] > 1.96).mean()),
            "q_sig_logit_gt_196_rate": float((grp["Q_signed_logit_z"] > 1.96).mean()),
            "q_raw_gt_196_rate": float((grp["Q_raw_z"] > 1.96).mean()),
        }
        for c in num_cols:
            vals = pd.to_numeric(grp[c], errors="coerce").dropna()
            rec[c] = float(vals.mean()) if len(vals) > 0 else float("nan")
        rec["z_Qsig_minus_z_Qraw"] = rec["Q_signed_resid_z"] - rec["Q_raw_z"]
        rec["z_lin_minus_z_mono"] = rec["Q_signed_resid_z"] - rec["Q_mono_z"]
        rows.append(rec)
    return pd.DataFrame(rows)


def run_statistical_tests(cl_df: pd.DataFrame, scope_label: str) -> list:
    tests = []

    def add_signed_test(provenance, hyp_id, metric_name, vals, direction="> 0"):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        k_eff = len(arr)
        pos_n = int(np.sum(arr > 1e-12))
        neg_n = int(np.sum(arr < -1e-12))
        wins = pos_n if direction == "> 0" else neg_n
        tests.append({
            "scope": scope_label,
            "provenance": provenance,
            "hypothesis": hyp_id,
            "metric": metric_name,
            "test_type": "signed_exact_sign_flip_and_wilcoxon",
            "K_clusters": k_eff,
            "mean": float(np.mean(arr)) if k_eff else np.nan,
            "median": float(np.median(arr)) if k_eff else np.nan,
            "sd": float(np.std(arr, ddof=1)) if k_eff > 1 else np.nan,
            "min": float(np.min(arr)) if k_eff else np.nan,
            "max": float(np.max(arr)) if k_eff else np.nan,
            "wins_k": f"{wins}/{k_eff} (+:{pos_n}, -:{neg_n})",
            "spearman_rho": np.nan,
            "p_sign_flip": exact_sign_flip_p(arr),
            "p_wilcoxon_or_corr": safe_wilcoxon_p(arr),
            "min_achievable_p": float(2.0 / (2 ** k_eff)) if k_eff <= 18 else np.nan,
        })

    def add_descriptive_nonneg(provenance, hyp_id, metric_name, vals):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        k_eff = len(arr)
        pos_n = int(np.sum(arr > 1e-12))
        tests.append({
            "scope": scope_label,
            "provenance": provenance,
            "hypothesis": hyp_id,
            "metric": metric_name,
            "test_type": "descriptive_nonnegative_no_zero_test",
            "K_clusters": k_eff,
            "mean": float(np.mean(arr)) if k_eff else np.nan,
            "median": float(np.median(arr)) if k_eff else np.nan,
            "sd": float(np.std(arr, ddof=1)) if k_eff > 1 else np.nan,
            "min": float(np.min(arr)) if k_eff else np.nan,
            "max": float(np.max(arr)) if k_eff else np.nan,
            "wins_k": f"{pos_n}/{k_eff} (>0)",
            "spearman_rho": np.nan,
            "p_sign_flip": np.nan,
            "p_wilcoxon_or_corr": np.nan,
            "min_achievable_p": np.nan,
        })

    def add_corr_test(provenance, hyp_id, metric_name, x, y):
        xv = np.asarray(x, dtype=float)
        yv = np.asarray(y, dtype=float)
        m = np.isfinite(xv) & np.isfinite(yv)
        k_eff = int(np.sum(m))
        rho, pval = spearmanr(xv[m], yv[m]) if k_eff >= 4 else (np.nan, np.nan)
        tests.append({
            "scope": scope_label,
            "provenance": provenance,
            "hypothesis": hyp_id,
            "metric": metric_name,
            "test_type": "spearman_rank_correlation",
            "K_clusters": k_eff,
            "mean": float(np.mean(yv[m])) if k_eff else np.nan,
            "median": float(np.median(yv[m])) if k_eff else np.nan,
            "sd": float(np.std(yv[m], ddof=1)) if k_eff > 1 else np.nan,
            "min": float(np.min(yv[m])) if k_eff else np.nan,
            "max": float(np.max(yv[m])) if k_eff else np.nan,
            "wins_k": "NA",
            "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
            "p_sign_flip": np.nan,
            "p_wilcoxon_or_corr": float(pval) if np.isfinite(pval) else np.nan,
            "min_achievable_p": np.nan,
        })

    # 1. Nestedness & Main-Effect Architecture (H1)
    add_corr_test("Pre-specified", "H1a", "eta2_main vs WNODF_standard_raw", cl_df["eta2_main"], cl_df["wnodf_raw"])
    add_corr_test("Exploratory", "H1a", "eta2_main vs WNODA_raw", cl_df["eta2_main"], cl_df["wnoda_raw"])
    add_corr_test("Pre-specified", "H1a", "eta2_main vs WINE_tiebroken_raw", cl_df["eta2_main"], cl_df["wine_raw"])
    add_corr_test("Exploratory", "H1a", "eta2_main vs WINE_fillonly_raw (bipartite::wine)", cl_df["eta2_main"], cl_df["wine_fillonly_raw"])
    add_corr_test("Exploratory", "H1a", "eta2_main vs WNODF_int9_Moury", cl_df["eta2_main"], cl_df["wnodf_int9"])
    add_descriptive_nonneg("Exploratory", "H1_desc", "WNODF_standard_raw (descriptive)", cl_df["wnodf_raw"])
    add_descriptive_nonneg("Exploratory", "H1_desc", "WNODA_raw (descriptive)", cl_df["wnoda_raw"])
    add_descriptive_nonneg("Exploratory", "H1_desc", "WINE_tiebroken_raw (descriptive)", cl_df["wine_raw"])
    add_descriptive_nonneg("Exploratory", "H1_desc", "WINE_fillonly_raw (descriptive)", cl_df["wine_fillonly_raw"])

    # 2. Monotone-Link-Adjusted Residual Modularity & Exact Crossovers vs Parametric Diagnostics (H2)
    add_descriptive_nonneg("Exploratory", "H2_mono", "eta2_nonmono (non-monotone variance share, descriptive)", cl_df["eta2_nonmono"])
    add_descriptive_nonneg("Exploratory", "H2_mono", "host_cross_rate (exact 2x2 strict crossovers, descriptive)", cl_df["host_cross_rate"])
    add_signed_test("Exploratory", "H2_mono", "Q_mono_z (monotone-link-adjusted residual modularity)", cl_df["Q_mono_z"])
    add_signed_test("Exploratory", "H2_diag", "Q_signed_resid_z minus Q_mono_z (linear link-curvature inflation)", cl_df["z_lin_minus_z_mono"])
    add_signed_test("Pre-specified", "H2_paired", "Q_signed_resid_z minus Q_raw_z (pre-specified paired)", cl_df["z_Qsig_minus_z_Qraw"])
    add_signed_test("Exploratory", "H2_diag", "Q_signed_resid_z linear (unclipped null, parametric diagnostic)", cl_df["Q_signed_resid_z"])
    add_signed_test("Exploratory", "H2_diag", "Q_signed_resid_z linear (clipped re-decomposed null)", cl_df["Q_signed_resid_z_clipped_null"])
    add_signed_test("Exploratory", "H2_diag", "Q_signed_log05_z log(M+0.05) (parametric diagnostic)", cl_df["Q_signed_log05_z"])
    add_signed_test("Exploratory", "H2_diag", "Q_signed_logit_z clipped logit (parametric diagnostic)", cl_df["Q_signed_logit_z"])
    add_signed_test("Exploratory", "H2_diag", "Q_raw_z Barber raw modularity", cl_df["Q_raw_z"])

    # 3. Binary Threshold Classification Instability (H3 — matched-budget Curveball)
    add_descriptive_nonneg("Exploratory", "H3_desc", "any_classification_flip_rate z>1.96 (descriptive)", cl_df["any_flip_rate"])
    add_descriptive_nonneg("Exploratory", "H3_desc", "any_classification_flip_rate p<=0.025 (descriptive)", cl_df["any_flip_p025_rate"])
    add_descriptive_nonneg("Exploratory", "H3_desc", "z_nodf_span across theta (descriptive)", cl_df["z_nodf_span"])
    add_descriptive_nonneg("Exploratory", "H3_desc", "z_Q_span across theta (descriptive)", cl_df["z_Q_span"])
    add_signed_test("Exploratory", "H3_excess", "z_nodf_span excess vs matched-budget additive+noise null", cl_df["z_nodf_span_excess"])
    add_signed_test("Exploratory", "H3_excess", "z_Q_span excess vs matched-budget additive+noise null", cl_df["z_Q_span_excess"])
    add_signed_test("Exploratory", "H3_excess", "flip_rate excess vs matched-budget additive+noise null (z>1.96)", cl_df["flip_excess_vs_null"])
    add_signed_test("Exploratory", "H3_excess", "flip_rate excess vs matched-budget additive+noise null (p<=0.025)", cl_df["flip_p025_excess_vs_null"])

    # 4. Proposition 1 Minimax Diversity, Frontier Bound, & Exploratory OOS / Perturbation (H4)
    add_descriptive_nonneg("Exploratory", "H4_desc", "delta_mix in-sample (descriptive)", cl_df["delta_mix"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "rel_buffering normalized (descriptive)", cl_df["rel_buffering"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "rel_buffering_native non-neg subset (descriptive)", cl_df["rel_buffering_native"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "rel_buffering_norm matched non-neg subset (descriptive)", cl_df["rel_buffering_norm_matched_nonneg"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "delta_2mix exact all-pairs (descriptive)", cl_df["delta_2mix"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "frac_captured_by_2mix exact all-pairs (descriptive)", cl_df["frac_captured_by_2mix"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "m_cross_joint exact frontier upper bound (descriptive)", cl_df["m_cross_joint"])
    add_descriptive_nonneg("Exploratory", "H4_desc", "frontier_tightness_ratio delta_mix/m_cross_joint (descriptive)", cl_df["frontier_tightness_ratio"])

    add_signed_test("Exploratory", "H4_null", "delta_mix excess vs random-GxG clipped null", cl_df["delta_mix_excess_vs_null"])
    add_signed_test("Exploratory", "H4_null", "delta_mix excess vs random-GxG unclipped null", cl_df["delta_mix_excess_vs_unclip_null"])
    add_signed_test("Exploratory", "H4_OOS", "LOSO CV worst-case unseen-strain gain (lexicographic LP)", cl_df["loso_worst_gain"])
    add_signed_test("Exploratory", "H4_OOS", "LOSO CV mean-strain gain (lexicographic LP, cost < 0)", cl_df["loso_mean_gain"], direction="< 0")
    add_signed_test("Exploratory", "H4_OOS", "LOSO CV mean-strain gain (untied LP sensitivity, cost < 0)", cl_df["loso_untied_mean_gain"], direction="< 0")
    add_signed_test("Exploratory", "H4_OOS", "LOSO CV worst-case unseen-strain gain (exact 2-mix)", cl_df["loso_2mix_worst_gain"])
    add_signed_test("Exploratory", "H4_OOS", "LOSO CV worst-case gain excess vs random-GxG null LOSO", cl_df["loso_worst_excess_vs_null"])
    add_signed_test("Exploratory", "H4_OOS", "50/50 split-strain CV worst-case gain (lexicographic LP)", cl_df["split50_worst_gain"])
    add_signed_test("Exploratory", "H4_OOS", "50/50 split-strain CV mean-strain gain (lexicographic LP)", cl_df["split50_mean_gain"], direction="< 0")
    add_signed_test("Exploratory", "H4_pert", "Normalized perturbation SD=0.05 unperturbed-matrix gain", cl_df["noise05_worst_gain"])
    add_signed_test("Exploratory", "H4_pert", "Normalized perturbation SD=0.10 unperturbed-matrix gain", cl_df["noise10_worst_gain"])

    # Global topology decoupling vs frontier-bound & strictly leakage-free outer 50/50 predictor
    add_corr_test("Pre-specified", "H4b", "eta2_gxg vs delta_mix", cl_df["eta2_gxg"], cl_df["delta_mix"])
    add_corr_test("Exploratory", "H4b", "eta2_nonmono vs delta_mix", cl_df["eta2_nonmono"], cl_df["delta_mix"])
    add_corr_test("Exploratory", "H4b", "host_cross_rate (2x2) vs delta_mix", cl_df["host_cross_rate"], cl_df["delta_mix"])
    add_corr_test("Exploratory", "H4b", "Q_mono_z (monotone-link-adjusted) vs delta_mix", cl_df["Q_mono_z"], cl_df["delta_mix"])
    add_corr_test("Pre-specified", "H4b", "Q_signed_resid_z (linear) vs delta_mix", cl_df["Q_signed_resid_z"], cl_df["delta_mix"])
    add_corr_test("Exploratory", "H4_bound", "m_cross_joint (upper bound) vs delta_mix", cl_df["m_cross_joint"], cl_df["delta_mix"])
    add_corr_test("Exploratory", "H4_bound", "Leakage-free outer 50/50 train m_cross_joint vs test worst_gain", cl_df["split50_train_m_joint"], cl_df["split50_worst_gain"])
    if "split50_null_train_m_joint" in cl_df.columns:
        add_corr_test("Exploratory", "H4_bound", "Control: unstructured random-GxG outer 50/50 train m_cross_joint vs test worst_gain", cl_df["split50_null_train_m_joint"], cl_df["split50_null_worst_gain"])
    add_corr_test("Exploratory", "H4_bound", "Post-hoc association: full-matrix m_cross_joint vs LOSO worst_gain", cl_df["m_cross_joint"], cl_df["loso_worst_gain"])

    # 5. Virulence-Breadth Covariance Decomposition (H5a)
    add_signed_test("Pre-specified", "H5a", "r_breadth_vir_raw (theta=0.50)", cl_df["r_breadth_vir_raw"])
    add_signed_test("Pre-specified", "H5a", "c_beta_contrib (pathogen main-effect component)", cl_df["c_beta_contrib"])
    add_signed_test("Pre-specified", "H5a", "c_alpha_contrib (host-selection component)", cl_df["c_alpha_contrib"], direction="< 0")
    add_signed_test("Pre-specified", "H5a", "c_gamma_contrib (residual specificity component)", cl_df["c_gamma_contrib"], direction="< 0")
    add_signed_test("Pre-specified", "H5a", "r_breadth_vir_raw minus delta_r_breadth_gamma_adj", cl_df["r_breadth_vir_raw"] - cl_df["delta_r_breadth_gamma_adj"])
    add_signed_test("Exploratory", "H5a", "delta_r_breadth_gamma_adj (re-decomposed clipped null)", cl_df["delta_r_breadth_gamma_adj"], direction="< 0")
    add_signed_test("Exploratory", "H5a", "delta_r_breadth_gamma_adj_unclip (unclipped null)", cl_df["delta_r_breadth_gamma_adj_unclip"], direction="< 0")
    add_signed_test("Exploratory", "H5a", "delta_r_tf_peak_gamma_adj (threshold-free null-calibrated)", cl_df["delta_r_tf_peak_gamma_adj"], direction="< 0")

    return tests


def write_supplementary_workbook(out_path: Path, sheets: dict) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, df in sheets.items():
        ws = wb.create_sheet(title=name[:31])
        cols = list(df.columns)
        ws.append(cols)
        for col_idx in range(1, len(cols) + 1):
            ws.cell(row=1, column=col_idx).font = Font(bold=True)
        for row_vals in df.itertuples(index=False, name=None):
            clean = []
            for v in row_vals:
                if isinstance(v, (np.bool_, bool)):
                    clean.append(bool(v))
                elif isinstance(v, (np.integer, int)):
                    clean.append(int(v))
                elif isinstance(v, (np.floating, float)):
                    clean.append(None if (np.isnan(v) or np.isinf(v)) else float(v))
                else:
                    clean.append(None if pd.isna(v) else str(v))
            ws.append(clean)
        ws.freeze_panes = "A2"

    wb.properties.creator = "Ezekiel Ahn"
    wb.properties.lastModifiedBy = "Ezekiel Ahn"
    wb.properties.title = "Supplementary Data S1: Nested Host-Pathogen Networks, Monotone-Link Bounds, and Host-Mixture Limits"
    wb.save(out_path)


def main() -> None:
    proto, v3 = verify_frozen_protocols()
    cat_path = ROOT / "data" / "processed" / "matrix_catalog_locked.csv"
    cat = pd.read_csv(cat_path)

    # Verify every single processed CSV SHA-256 against locked catalog
    for _, row in cat.iterrows():
        mp = ROOT / "data" / "processed" / "matrices" / f"{row['matrix_id']}.csv"
        actual_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
        assert actual_sha == row["matrix_sha256"], f"CSV SHA-256 mismatch for {row['matrix_id']}"
    print(f"[VERIFIED] All {len(cat)} processed matrix CSV SHA-256 hashes match catalog.")

    # Add explicit data_origin_type provenance classification
    cat["data_origin_type"] = cat.apply(classify_data_origin, axis=1)
    cat.to_csv(cat_path, index=False, lineterminator="\n")

    # Update TRAIT_DIRECTIONALITY_AUDIT.csv with data_origin_type too
    ta_path = ROOT / "data" / "processed" / "TRAIT_DIRECTIONALITY_AUDIT.csv"
    ta_df = pd.read_csv(ta_path)
    ta_df["data_origin_type"] = ta_df["matrix_id"].map(dict(zip(cat["matrix_id"], cat["data_origin_type"])))
    ta_df.to_csv(ta_path, index=False, lineterminator="\n")

    n_mod = int(v3["v3_parameters"]["modularity_null_permutations"])
    n_mono = int(v3["v3_parameters"]["monotone_link_invariant_permutations"])
    n_bin = int(v3["v3_parameters"]["binary_curveball_permutations_obs_and_null_matched"])
    n_noise_bin = int(v3["v3_parameters"]["binary_threshold_noise_null_matrices"])
    n_vc = int(v3["v3_parameters"]["virulence_cost_permutations"])
    thresholds = list(proto["binary_thresholds"])
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if "--from-cached" in sys.argv and (res_dir / "all_matrices_metrics.csv").exists():
        print("Reusing freshly computed all_matrices_metrics.csv and threshold_curves_all.csv...", flush=True)
        all_df = pd.read_csv(res_dir / "all_matrices_metrics.csv")
        curves_df = pd.read_csv(res_dir / "threshold_curves_all.csv")
        if "split50_null_train_m_joint" not in all_df.columns:
            print("Computing matched unstructured random-GxG outer 50/50 control across 67 matrices...", flush=True)
            s50n_m, s50n_w = [], []
            for idx, r in all_df.iterrows():
                mat_p = ROOT / "data" / "processed" / "matrices" / f"{r['matrix_id']}.csv"
                M_raw = pd.read_csv(mat_p, index_col=0).to_numpy(dtype=float)
                M_norm = lib.minmax_normalize(M_raw)
                dec = lib.decompose_additive(M_norm)
                seed = (1000 + int(idx)) if r["split"] == "pilot" else (2000 + int(idx))
                out_n = lib.evaluate_split50_random_gxg_null(M_norm, dec, seed=seed, n_null=5, n_split50=20)
                s50n_m.append(out_n["split50_null_train_m_joint"])
                s50n_w.append(out_n["split50_null_worst_gain"])
            all_df["split50_null_train_m_joint"] = s50n_m
            all_df["split50_null_worst_gain"] = s50n_w
    else:
        tasks = []
        for idx, row in cat.iterrows():
            mid = row["matrix_id"]
            mat_path = str(ROOT / "data" / "processed" / "matrices" / f"{mid}.csv")
            seed = (1000 + int(idx)) if row["split"] == "pilot" else (2000 + int(idx))
            tasks.append((row.to_dict(), mat_path, seed, n_mod, n_mono, n_bin, n_vc, thresholds, n_noise_bin))

        tasks_indexed = sorted(enumerate(tasks), key=lambda x: -int(x[1][0]["n_cells"]))
        ordered_results = [None] * len(tasks)
        print(f"Evaluating {len(tasks)} quantitative matrices in parallel (6 workers, N_mono={n_mono}, matched N_bin={n_bin}x(1+{n_noise_bin}))...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            fut_to_pos = {ex.submit(_worker_eval, t): orig_i for orig_i, t in tasks_indexed}
            done_n = 0
            for fut in concurrent.futures.as_completed(fut_to_pos):
                orig_i = fut_to_pos[fut]
                res_row, curve = fut.result()
                ordered_results[orig_i] = (res_row, curve)
                done_n += 1
                if done_n % 5 == 0 or done_n == len(tasks):
                    print(f"  completed {done_n}/{len(tasks)} matrices ({res_row['matrix_id']} | {res_row['split']})", flush=True)
        all_rows = [r for r, _ in ordered_results]
        all_curves = [c for _, cur in ordered_results for c in cur]
        all_df = pd.DataFrame(all_rows)
        curves_df = pd.DataFrame(all_curves)

    all_df.to_csv(res_dir / "all_matrices_metrics.csv", index=False, lineterminator="\n")
    curves_df.to_csv(res_dir / "threshold_curves_all.csv", index=False, lineterminator="\n")

    # Assert exact numerical invariants across ALL 67 matrices
    print(
        f"[INVARIANTS] duality_gap={all_df['duality_gap'].max():.2e}, "
        f"barber={all_df['barber_identity_err'].max():.2e}, "
        f"vc={all_df['vc_identity_err'].dropna().max():.2e}, "
        f"vc_null={all_df['vc_null_max_identity_err'].dropna().max():.2e}, "
        f"origin_shift={all_df['origin_shift_identity_err'].dropna().max():.2e}",
        flush=True,
    )
    assert float(all_df["duality_gap"].max()) <= 1e-9
    assert float(all_df["barber_identity_err"].max()) <= 1e-11
    assert float(all_df["vc_identity_err"].dropna().max()) <= 1e-11
    assert float(all_df["vc_null_max_identity_err"].dropna().max()) <= 1e-11
    assert float(all_df["origin_shift_identity_err"].dropna().max()) <= 1e-8
    # Two SEPARATE exact upper bounds (corrected per v3 amendment)
    assert bool((all_df["delta_mix"] <= all_df["m_cross_joint"] + 1e-9).all())
    assert bool((all_df["m_cross_joint"] <= all_df["m_cross_max"] + 1e-9).all())
    assert bool((all_df["delta_mix"] <= all_df["ub_gamma_tight"] + 1e-9).all())
    assert bool((all_df["delta_2mix"] <= all_df["delta_mix"] + 1e-9).all())
    assert bool((all_df["frac_captured_by_2mix"].dropna() <= 1.0 + 1e-9).all())
    # Verify M10 and M11 exact zero crossovers & Q_mono_z == 0!
    for mid_chk in ("moury_M10", "moury_M11"):
        r_chk = all_df[all_df["matrix_id"] == mid_chk].iloc[0]
        assert int(r_chk["host_cross_count"]) == 0 and float(r_chk["Q_mono_z"]) == 0.0

    # Exclude published logistic-fit model matrices (moury_M10, moury_M11) from PRIMARY experimental held-out inference!
    # Retain them explicitly in all_matrices_metrics.csv and in the K=13 sensitivity scope.
    held_all_df = all_df[all_df["split"] == "heldout"].copy()
    held_df = held_all_df[held_all_df["data_origin_type"] != "main_effect_logistic_fit_published"].copy()
    assert len(held_df) == 39 and held_df["parasite_cluster"].nunique() == 12
    pilot_df = all_df[all_df["split"] == "pilot"].copy()
    plant_all_df = all_df[all_df["tier"] == "plant_primary"].copy()
    plant_df = plant_all_df[plant_all_df["data_origin_type"] != "main_effect_logistic_fit_published"].copy()
    assert len(plant_df) == 47 and plant_df["parasite_cluster"].nunique() == 16
    phage_df = all_df[all_df["split"] == "auxiliary_phage"].copy()

    held_cl = aggregate_clusters(held_df, "parasite_cluster")
    held_cl_incl_m1011 = aggregate_clusters(held_all_df, "parasite_cluster")
    held_patho = aggregate_clusters(held_df, "pathosystem_cluster")
    all_plant_cl = aggregate_clusters(plant_df, "parasite_cluster")

    held_cl.to_csv(res_dir / "heldout_cluster_summary.csv", index=False, lineterminator="\n")
    held_patho.to_csv(res_dir / "heldout_pathosystem_summary.csv", index=False, lineterminator="\n")
    all_plant_cl.to_csv(res_dir / "all_plant_cluster_summary.csv", index=False, lineterminator="\n")
    pilot_df.to_csv(res_dir / "pilot_calibration_metrics.csv", index=False, lineterminator="\n")

    # Single-host P. aeruginosa PAO1 phage comparator (6 independent replicate lines)
    phage_df["phage_lineage"] = phage_df["parasite_cluster"]
    phage_df["timepoint"] = phage_df["matrix_id"].str.extract(r"_(T\d+)_")
    phage_df["replicate_line"] = phage_df["matrix_id"].str.extract(r"_(14|LU)_r(\d+)").agg("_r".join, axis=1)
    phage_rep_cl = aggregate_clusters(phage_df, "replicate_line")
    phage_rep_cl["phage_lineage"] = phage_rep_cl["replicate_line"].map(
        lambda s: "Phage 14/1" if str(s).startswith("14") else "Phage LUZ19"
    )
    num_phage_cols = [c for c in phage_rep_cl.columns if pd.api.types.is_numeric_dtype(phage_rep_cl[c])]
    phage_lineage_cl = phage_rep_cl.groupby("phage_lineage", as_index=False)[num_phage_cols].mean()
    phage_lineage_cl["n_replicate_lines"] = 3
    phage_lineage_cl["n_timepoints_per_line"] = 3
    phage_lineage_cl.to_csv(res_dir / "auxiliary_phage_summary.csv", index=False, lineterminator="\n")
    phage_rep_cl.to_csv(res_dir / "auxiliary_phage_by_replicate_line.csv", index=False, lineterminator="\n")

    # M21 orientation sensitivity (4-M21 primary vs M21 excluded vs raw uninverted M21)
    m21_inv_row = held_df[held_df["matrix_id"] == "moury_M21"].iloc[0]
    m21_raw_mat = 4.0 - pd.read_csv(ROOT / "data" / "processed" / "matrices" / "moury_M21.csv", index_col=0).to_numpy(dtype=float)
    m21_raw_res, _ = lib.analyze_single_matrix(
        m21_raw_mat, seed=2020, n_perm_mod=200, n_perm_mono=80, n_perm_bin=100, n_perm_vc=100,
        n_noise_null_bin=4, n_split50=40, n_null_loso=15, n_noise_reps=20
    )
    held_no_m21 = held_df[held_df["matrix_id"] != "moury_M21"].copy()
    cl_no_m21 = aggregate_clusters(held_no_m21, "parasite_cluster")
    held_raw_m21 = held_df.copy()
    for k, v in m21_raw_res.items():
        if k in held_raw_m21.columns:
            held_raw_m21.loc[held_raw_m21["matrix_id"] == "moury_M21", k] = v
    cl_raw_m21 = aggregate_clusters(held_raw_m21, "parasite_cluster")

    m21_sens_df = pd.DataFrame([
        {
            "variant": "Primary_K12_M21_oriented_4_minus_HR",
            "M21_delta_mix": float(m21_inv_row["delta_mix"]),
            "M21_loso_worst_gain": float(m21_inv_row["loso_worst_gain"]),
            "M21_Q_mono_z": float(m21_inv_row["Q_mono_z"]),
            "K12_mean_delta_mix": float(held_cl["delta_mix"].mean()),
            "K12_mean_loso_worst_gain": float(held_cl["loso_worst_gain"].mean()),
            "K12_loso_wilcoxon_p": safe_wilcoxon_p(held_cl["loso_worst_gain"].values),
            "K12_mean_loso_mean_gain": float(held_cl["loso_mean_gain"].mean()),
            "K12_mean_Q_mono_z": float(held_cl["Q_mono_z"].mean()),
            "K12_Q_mono_wilcoxon_p": safe_wilcoxon_p(held_cl["Q_mono_z"].values),
        },
        {
            "variant": "Sensitivity_M21_excluded_M22_only_for_Pviticola",
            "M21_delta_mix": np.nan,
            "M21_loso_worst_gain": np.nan,
            "M21_Q_mono_z": np.nan,
            "K12_mean_delta_mix": float(cl_no_m21["delta_mix"].mean()),
            "K12_mean_loso_worst_gain": float(cl_no_m21["loso_worst_gain"].mean()),
            "K12_loso_wilcoxon_p": safe_wilcoxon_p(cl_no_m21["loso_worst_gain"].values),
            "K12_mean_loso_mean_gain": float(cl_no_m21["loso_mean_gain"].mean()),
            "K12_mean_Q_mono_z": float(cl_no_m21["Q_mono_z"].mean()),
            "K12_Q_mono_wilcoxon_p": safe_wilcoxon_p(cl_no_m21["Q_mono_z"].values),
        },
        {
            "variant": "Sensitivity_M21_raw_uninverted_HR_score",
            "M21_delta_mix": float(m21_raw_res["delta_mix"]),
            "M21_loso_worst_gain": float(m21_raw_res["loso_worst_gain"]),
            "M21_Q_mono_z": float(m21_raw_res["Q_mono_z"]),
            "K12_mean_delta_mix": float(cl_raw_m21["delta_mix"].mean()),
            "K12_mean_loso_worst_gain": float(cl_raw_m21["loso_worst_gain"].mean()),
            "K12_loso_wilcoxon_p": safe_wilcoxon_p(cl_raw_m21["loso_worst_gain"].values),
            "K12_mean_loso_mean_gain": float(cl_raw_m21["loso_mean_gain"].mean()),
            "K12_mean_Q_mono_z": float(cl_raw_m21["Q_mono_z"].mean()),
            "K12_Q_mono_wilcoxon_p": safe_wilcoxon_p(cl_raw_m21["Q_mono_z"].values),
        },
    ])
    m21_sens_df.to_csv(res_dir / "sensitivity_m21_orientation.csv", index=False, lineterminator="\n")

    # WINE variant sensitivity (WINE_tiebroken vs literal bipartite::wine WINE_fillonly)
    exp_all_df = all_df[all_df["data_origin_type"] != "main_effect_logistic_fit_published"].copy()
    rho_wine_all, p_wine_all = spearmanr(exp_all_df["wine_raw"], exp_all_df["wine_fillonly_raw"])
    rho_wine_k12, p_wine_k12 = spearmanr(held_cl["wine_raw"], held_cl["wine_fillonly_raw"])
    wine_sens_df = pd.DataFrame([
        {
            "scope": "all_65_experimental_matrices",
            "mean_WINE_tiebroken": float(exp_all_df["wine_raw"].mean()),
            "mean_WINE_fillonly": float(exp_all_df["wine_fillonly_raw"].mean()),
            "spearman_between_variants": float(rho_wine_all),
            "p_between_variants": float(p_wine_all),
            "rho_eta2_main_tiebroken": float(spearmanr(exp_all_df["eta2_main"], exp_all_df["wine_raw"])[0]),
            "rho_eta2_main_fillonly": float(spearmanr(exp_all_df["eta2_main"], exp_all_df["wine_fillonly_raw"])[0]),
        },
        {
            "scope": "heldout_K12_species",
            "mean_WINE_tiebroken": float(held_cl["wine_raw"].mean()),
            "mean_WINE_fillonly": float(held_cl["wine_fillonly_raw"].mean()),
            "spearman_between_variants": float(rho_wine_k12),
            "p_between_variants": float(p_wine_k12),
            "rho_eta2_main_tiebroken": float(spearmanr(held_cl["eta2_main"], held_cl["wine_raw"])[0]),
            "rho_eta2_main_fillonly": float(spearmanr(held_cl["eta2_main"], held_cl["wine_fillonly_raw"])[0]),
        },
    ])
    wine_sens_df.to_csv(res_dir / "sensitivity_wine_variants.csv", index=False, lineterminator="\n")

    # Statistical tests across PRIMARY K=12 experimental held-out species + Sensitivities (incl. K=13 with M10/M11!)
    test_rows = []
    test_rows.extend(run_statistical_tests(held_cl, "heldout_primary_K12"))
    test_rows.extend(run_statistical_tests(held_cl_incl_m1011, "heldout_incl_M10M11_K13"))
    test_rows.extend(run_statistical_tests(held_patho, "heldout_pathosystem_K23"))
    held_micro = held_cl[~held_cl["taxon"].isin(["Insect", "Nematode"])].copy()
    test_rows.extend(run_statistical_tests(held_micro, "heldout_microbial_K10"))
    ext_held_df = held_df[held_df["source_id"] != "moury2021_zenodo"].copy()
    assert len(ext_held_df) == 15 and ext_held_df["parasite_cluster"].nunique() == 6
    ext_held_patho = aggregate_clusters(ext_held_df, "pathosystem_cluster")
    test_rows.extend(run_statistical_tests(ext_held_patho, "external_non_moury_heldout_K12patho"))
    test_rows.extend(run_statistical_tests(all_plant_cl, "all_plant_pooled_K16"))

    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(res_dir / "confirmatory_hypothesis_tests.csv", index=False, lineterminator="\n")

    # Ecological stratification summary
    eco_rows = []
    for scope_name, sub_df in [
        ("heldout_clusters_K12", held_cl),
        ("all_plant_clusters_K16", all_plant_cl),
        ("all_plant_matrices_N47", plant_df),
        ("auxiliary_phage_lines_K6", phage_rep_cl),
    ]:
        for strat_col in ["trophic_mode", "taxon", "host_life_history", "host_context"]:
            for val, g in sub_df.groupby(strat_col, sort=True):
                eco_rows.append({
                    "scope": scope_name,
                    "stratification": strat_col,
                    "group": val,
                    "n_units": int(len(g)),
                    "mean_eta2_main": float(g["eta2_main"].mean()),
                    "mean_eta2_nonmono": float(g["eta2_nonmono"].mean()),
                    "mean_host_cross_rate": float(g["host_cross_rate"].mean()),
                    "mean_wnodf_raw": float(g["wnodf_raw"].mean()),
                    "mean_wnoda_raw": float(g["wnoda_raw"].mean()),
                    "mean_wine_raw": float(g["wine_raw"].mean()),
                    "mean_Q_mono_z": float(g["Q_mono_z"].mean()),
                    "mean_Q_signed_resid_z": float(g["Q_signed_resid_z"].mean()),
                    "mean_delta_mix": float(g["delta_mix"].mean()),
                    "mean_rel_buffering": float(g["rel_buffering"].mean()),
                    "mean_loso_worst_gain": float(g["loso_worst_gain"].mean()),
                    "mean_loso_mean_gain": float(g["loso_mean_gain"].mean()),
                    "mean_h_eff_opt": float(g["h_eff_opt"].mean()),
                    "mean_r_vc_raw": float(pd.to_numeric(g["r_breadth_vir_raw"], errors="coerce").mean()),
                    "mean_c_beta": float(pd.to_numeric(g["c_beta_contrib"], errors="coerce").mean()),
                    "mean_delta_r_resid_adj": float(pd.to_numeric(g["delta_r_breadth_gamma_adj"], errors="coerce").mean()),
                })
    eco_df = pd.DataFrame(eco_rows)
    eco_df.to_csv(res_dir / "stratified_ecology_summary.csv", index=False, lineterminator="\n")

    eco_tests = []
    for scope_name, sub_df in [("all_plant_clusters_K16", all_plant_cl), ("heldout_clusters_K12", held_cl), ("all_plant_matrices_N47", plant_df)]:
        for metric in ["eta2_nonmono", "Q_mono_z", "rel_buffering", "delta_mix", "loso_worst_gain", "c_beta_contrib"]:
            grps = [pd.to_numeric(sub_df.loc[sub_df["trophic_mode"] == t, metric], errors="coerce").dropna().values
                    for t in ["Biotroph", "Hemibiotroph", "Necrotroph"]]
            if all(len(g) >= 2 for g in grps):
                stat, pval = kruskal(*grps)
                eco_tests.append({"scope": scope_name, "factor": "trophic_mode_3group", "metric": metric, "test": "Kruskal-Wallis", "stat": float(stat), "p_value": float(pval), "group_ns": str([len(g) for g in grps])})
            g_ann = pd.to_numeric(sub_df.loc[sub_df["host_life_history"] == "Annual", metric], errors="coerce").dropna().values
            g_per = pd.to_numeric(sub_df.loc[sub_df["host_life_history"] == "Perennial", metric], errors="coerce").dropna().values
            if len(g_ann) >= 2 and len(g_per) >= 2:
                stat, pval = mannwhitneyu(g_ann, g_per, alternative="two-sided")
                eco_tests.append({"scope": scope_name, "factor": "Annual_vs_Perennial", "metric": metric, "test": "Mann-Whitney_U", "stat": float(stat), "p_value": float(pval), "group_ns": f"[{len(g_ann)}, {len(g_per)}]"})
    pd.DataFrame(eco_tests).to_csv(res_dir / "ecological_group_tests.csv", index=False, lineterminator="\n")

    # Exceptions & negative/boundary cases audit (including published logistic-fit M10/M11)
    exc_rows = []
    for _, r in plant_all_df.iterrows():
        flags = []
        if int(r["host_cross_count"]) == 0:
            flags.append("Zero_2x2_crossovers_pure_monotone_link_fit")
        if r["delta_mix"] <= 1e-6 and r["eta2_nonmono"] >= 0.10:
            flags.append("Zero_minimax_gain_despite_nonmono_GxG>=10pct")
        if r["delta_mix"] <= 1e-6 and r["Q_mono_z"] > 1.96:
            flags.append("Zero_minimax_gain_despite_link_invariant_modularity")
        if r["loso_worst_gain"] < -1e-6:
            flags.append("Negative_LOSO_out_of_sample_worst_gain")
        if r["Q_mono_z"] <= 1.96:
            flags.append("Link_invariant_Q_mono_nonsignificant")
        if not bool(r["any_classification_flip_p025"]):
            flags.append("No_binary_threshold_flip_p025")
        if pd.notna(r["delta_r_breadth_gamma_adj"]) and r["delta_r_breadth_gamma_adj"] > 0.0:
            flags.append("Null_adjusted_residual_virulence_corr_positive")
        if flags:
            exc_rows.append({
                "matrix_id": r["matrix_id"],
                "split": r["split"],
                "data_origin_type": r["data_origin_type"],
                "parasite_cluster": r["parasite_cluster"],
                "host_species": r["host_species"],
                "eta2_nonmono": r["eta2_nonmono"],
                "host_cross_rate": r["host_cross_rate"],
                "Q_mono_z": r["Q_mono_z"],
                "Q_signed_resid_z": r["Q_signed_resid_z"],
                "m_cross_joint": r["m_cross_joint"],
                "delta_mix": r["delta_mix"],
                "loso_worst_gain": r["loso_worst_gain"],
                "any_flip_p025": bool(r["any_classification_flip_p025"]),
                "exception_flags": "; ".join(flags),
            })
    exc_df = pd.DataFrame(exc_rows)
    exc_df.to_csv(res_dir / "exceptions_and_negative_cases.csv", index=False, lineterminator="\n")

    # Build Supplementary_Data_S1.xlsx (17 sheets including Replicate_Cutoff_Sensitivity!)
    excl_df = pd.read_csv(ROOT / "data" / "processed" / "EXCLUDED_MATRICES_LOG.csv")
    v4_p = ROOT / "protocol" / "protocol_v4_revision_amendment.json"
    v4_sha_str = hashlib.sha256(v4_p.read_bytes()).hexdigest() if v4_p.exists() else "pending_v4_freeze"
    readme_df = pd.DataFrame([
        ("Workbook", "Supplementary Data S1: Monotone-link-adjusted specificity, threshold instability, resistant-frontier bounds, and biological replicate-split validation"),
        ("Authors", "Ezekiel Ahn, Insuck Baek, Moon S. Kim, Lyndel W. Meinhardt, and Clint Magill"),
        ("Primary_Corpus", f"{len(plant_df)} experimental plant-parasite matrices across {plant_df['parasite_cluster'].nunique()} parasite species ({plant_df['pathosystem_cluster'].nunique()} pathosystems); 2 published logistic-fit matrices (moury_M10, moury_M11) excluded from primary inference and retained as pipeline negative controls"),
        ("Locked_Split", f"Pilot K=4 species ({len(pilot_df)} matrices); Primary Held-Out K=12 experimental species ({len(held_df)} matrices; K=13 / N=41 sensitivity incl. M10/M11 also tabulated)"),
        ("Auxiliary_Comparator", "18 quantitative bacteria-phage matrices across 2 phages x 3 replicate lines x 3 timepoints on single host Pseudomonas aeruginosa PAO1 (Gurney et al. 2017)"),
        ("Replicate_Split_Cohort", "40 raw biological replicate-level plant-parasite matrices across 14 parasite species (zero-singleton clean biological units; offline reproducible via replicate_observations_N40.csv.gz)"),
        ("Protocol_v1_SHA256", hashlib.sha256((ROOT / "protocol" / "preanalysis_protocol.json").read_bytes()).hexdigest()),
        ("Protocol_v2_SHA256", hashlib.sha256((ROOT / "protocol" / "protocol_v2_revision_amendment.json").read_bytes()).hexdigest()),
        ("Protocol_v3_SHA256", hashlib.sha256((ROOT / "protocol" / "protocol_v3_revision_amendment.json").read_bytes()).hexdigest()),
        ("Protocol_v4_SHA256", v4_sha_str),
        ("Split_Lock_SHA256", hashlib.sha256((ROOT / "protocol" / "split_lock.json").read_bytes()).hexdigest()),
    ], columns=["Field", "Description"])

    wb_sheets = {
        "README": readme_df,
        "Matrix_Catalog": cat,
        "Trait_Directionality_Audit": ta_df,
        "All_Matrix_Metrics": all_df,
        "HeldOut_Clusters_K12": held_cl,
        "HeldOut_Pathosystems": held_patho,
        "Statistical_Tests": tests_df,
        "Threshold_Curves": curves_df,
        "Ecological_Summary": eco_df,
        "Auxiliary_Phage_PAO1": phage_rep_cl,
        "Sensitivity_M21": m21_sens_df,
        "Sensitivity_WINE": wine_sens_df,
        "Exceptions_Audit": exc_df,
        "Excluded_Archives": excl_df,
    }
    if (res_dir / "replicate_split_matrices.csv").exists():
        wb_sheets["Replicate_Split_N40"] = pd.read_csv(res_dir / "replicate_split_matrices.csv")
        wb_sheets["Replicate_Split_Tests"] = pd.read_csv(res_dir / "replicate_split_summary_tests.csv")
    if (res_dir / "replicate_split_cutoff_sensitivity.csv").exists():
        wb_sheets["Replicate_Cutoff_Sensitivity"] = pd.read_csv(res_dir / "replicate_split_cutoff_sensitivity.csv")

    write_supplementary_workbook(res_dir / "Supplementary_Data_S1.xlsx", wb_sheets)

    n_z196 = int((held_df["Q_mono_z"] > 1.96).sum())
    n_p05 = int((held_df["Q_mono_p"] <= 0.05).sum())
    n_p025 = int((held_df["Q_mono_p"] <= 0.025).sum())
    print(f"\n[Q_mono EXACT COUNTS on N=39 primary held-out matrices] z>1.96: {n_z196}/39 | P<=0.05: {n_p05}/39 | P<=0.025: {n_p025}/39")
    print("\n================ v4 HELD-OUT PRIMARY SUMMARY (K = 12 EXPERIMENTAL PARASITE SPECIES, N = 39) ================")
    p12 = tests_df[tests_df["scope"] == "heldout_primary_K12"]
    for _, r in p12.iterrows():
        if r["test_type"] == "spearman_rank_correlation":
            print(f"  [{r['provenance'][:8]}] {r['hypothesis']:9s} | {r['metric']:60s} | K={int(r['K_clusters']):2d} | rho={r['spearman_rho']:+.3f} | P={r['p_wilcoxon_or_corr']:.4g}")
        elif r["test_type"] == "descriptive_nonnegative_no_zero_test":
            print(f"  [{r['provenance'][:8]}] {r['hypothesis']:9s} | {r['metric']:60s} | K={int(r['K_clusters']):2d} | mean={r['mean']:.4f} (med={r['median']:.4f}) | {r['wins_k']}")
        else:
            print(f"  [{r['provenance'][:8]}] {r['hypothesis']:9s} | {r['metric']:60s} | K={int(r['K_clusters']):2d} | mean={r['mean']:+.4f} (med={r['median']:+.4f}) | {r['wins_k']:16s} | P_f={r['p_sign_flip']:.4g} | P_w={r['p_wilcoxon_or_corr']:.4g}")

    print("\n================ M21 SENSITIVITY & WINE VARIANT SENSITIVITY ================")
    print(m21_sens_df.to_string(index=False))
    print(wine_sens_df.to_string(index=False))

    print("\n================ SINGLE-HOST P. AERUGINOSA PAO1 PHAGE COMPARATOR ================")
    for _, r in phage_lineage_cl.iterrows():
        print(
            f"  {r['phage_lineage']:12s}: eta_main={r['eta2_main']:.3f}, nonmono={r['eta2_nonmono']:.3f}, "
            f"z_lin={r['Q_signed_resid_z']:+.2f}, z_MONO={r['Q_mono_z']:+.2f}, delta_mix={r['delta_mix']:.3f} (buf={r['rel_buffering']*100:.1f}%)"
        )
    print("DONE v4 VALIDATION")


if __name__ == "__main__":
    main()
