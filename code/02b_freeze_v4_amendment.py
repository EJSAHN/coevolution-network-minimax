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
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
PROTO_DIR = ROOT / "protocol"


def main() -> None:
    # Verify all prior frozen protocol files remain untouched!
    v1_sha = hashlib.sha256((PROTO_DIR / "preanalysis_protocol.json").read_bytes()).hexdigest()
    assert v1_sha == (PROTO_DIR / "preanalysis_protocol.sha256").read_text(encoding="utf-8").split()[0]
    split_sha = hashlib.sha256((PROTO_DIR / "split_lock.json").read_bytes()).hexdigest()
    assert split_sha == (PROTO_DIR / "split_lock.sha256").read_text(encoding="utf-8").split()[0]
    v2_sha = hashlib.sha256((PROTO_DIR / "protocol_v2_revision_amendment.json").read_bytes()).hexdigest()
    assert v2_sha == (PROTO_DIR / "protocol_v2_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]
    v3_sha = hashlib.sha256((PROTO_DIR / "protocol_v3_revision_amendment.json").read_bytes()).hexdigest()
    assert v3_sha == (PROTO_DIR / "protocol_v3_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]
    rep_obs_sha = hashlib.sha256((ROOT / "data" / "processed" / "replicate_observations_N40.csv.gz").read_bytes()).hexdigest()

    v4 = {
        "protocol_version": "v4.0_final_post_independent_v3_audits_amendment",
        "amended_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v1_protocol_sha256": v1_sha,
        "split_lock_sha256": split_sha,
        "v2_amendment_sha256": v2_sha,
        "v3_amendment_sha256": v3_sha,
        "replicate_observations_N40_sha256": rep_obs_sha,
        "transparency_statement": (
            "Original v1 pre-analysis protocol, split lock, and v2/v3 amendments remain preserved unmodified on disk. "
            "This v4 amendment records all final mathematical, calibration, biological-unit replicate-split, exclusion, "
            "and offline-reproducibility corrections motivated by two independent post-v3 audits."
        ),
        "v4_corrections": [
            "1. Fixed balanced zero-main-effect block NoneType bug in fit_monotone_additive_model by initializing best_Mhat to the constant grand mean (valid feasible monotone fit with SSE = y_var), matched max_iter=35 identically on observed and null PAVA fits, and added both 4x4 and 8x8 balanced block positive controls to UT2.",
            "2. Distinguished strictly-increasing 2x2 rank-crossover invariance (exact_2x2_crossover_stats) from monotone-link-adjusted residual modularity (Q_mono, renamed from 'monotone-link-invariant'), explicitly documenting scale sensitivity under nonlinear re-transformations and expanding UT2 with multi-regime negative-control stress tests (homoskedastic 30-trial exact 95% CI [0.1%, 17.2%], latent logistic/cloglog/lognormal noise, Binomial(10, T)/10, and block-heteroskedastic Gaussian) showing non-exchangeable FPR inflation (up to 20%-30%) and clarifying that noiseless 7/7 Q_mono_z=0 holds by definition of the zero-crossover gate.",
            "3. Excluded published logistic-fit model matrices Podosphaera xanthii moury_M10 and moury_M11 (data_origin_type = main_effect_logistic_fit_published; 0 strict crossovers, raw-scale logit interaction shares ~10^-19, absent from Moury raw replicate workbook) from primary experimental held-out inference (primary held-out K=12 experimental species, N=39 matrices; 47 experimental plant matrices across 16 species), retaining them explicitly as published-model negative controls and in a K=13 sensitivity table.",
            "4. Rebuilt 04b_replicate_split_validation.py with zero singleton copying (greedily removing rows/cols with n < 2 so 100% of retained cells across all N=40 matrices satisfy min_reps >= 2), true biological replicate units (Hillung Biological Replicate averaging 3 qPCR technical reps; Blatnik Glass jar; Dutta Replication greenhouse blocks; USDA inoculated Stem 1-3 excluding uninoculated control Stem=='C'; Caseys IndPlant; Laine Replicate; Moury Experimenter/row replicates), monotone-adjusted split-half reliability r_mono(A, B) immune to the pure-logistic curvature trap (UT6: r_lin=+0.963 -> r_mono=+0.194), three matched replicate-noise controls (variance-calibrated Gaussian, additive + within-cell residual bootstrap, and pure monotone-nonlinear + within-cell residual bootstrap), strictly disjoint 3-way splits (min_reps >= 3), post-hoc cutoff sensitivity curve (r_mono >= 0.00..0.70), and species-level primary reporting for m_cross_joint(Half A) -> Half B.",
            "5. Exported compact long-form biological replicate observations (data/processed/replicate_observations_N40.csv.gz + .sha256) and wired 04b_replicate_split_validation.py into run_all.py --from-processed so offline clean-room runs recompute all N=40 replicate-split analyses from scratch rather than reusing stored CSVs.",
            "6. Removed internal audit/version jargon from manuscript prose and Table 2 (using solely 'Pre-specified' vs 'Exploratory'), elevated the replicate-split worst-case gain vs mean-disease burden trade-off (-0.032 across 14/14 species) to a central finding, reported exact Q_mono significance criteria (z>1.96, P<=0.05, P<=0.025) separately, tightened Abstract strictly below 195 whitespace words, and synchronized Dutta/Mengistu/Laine citations in 00_fetch_sources.py."
        ],
        "v4_parameters": {
            "primary_heldout_experimental_species": 12,
            "primary_heldout_experimental_matrices": 39,
            "published_logistic_fit_negative_controls": ["moury_M10", "moury_M11"],
            "q_mono_pava_max_iter_obs_and_null_matched": 35,
            "replicate_split_min_bio_units_per_cell": 2,
            "replicate_split_controls": [
                "additive_plus_variance_calibrated_gaussian",
                "additive_plus_within_cell_residual_bootstrap",
                "monotone_nonlinear_plus_within_cell_residual_bootstrap"
            ],
            "replicate_split_stratification_status": "post_hoc_exploratory_with_full_cutoff_curve_and_disjoint_3way_check"
        }
    }

    out_json = PROTO_DIR / "protocol_v4_revision_amendment.json"
    out_json.write_text(json.dumps(v4, indent=2) + "\n", encoding="utf-8", newline="\n")
    v4_sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    (PROTO_DIR / "protocol_v4_revision_amendment.sha256").write_text(
        f"{v4_sha}  protocol_v4_revision_amendment.json\n", encoding="utf-8", newline="\n"
    )
    print(f"Frozen protocol_v4_revision_amendment.json SHA-256: {v4_sha}")


if __name__ == "__main__":
    main()
