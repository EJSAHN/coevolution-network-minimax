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
    # Verify frozen v1 and v2 hashes remain untouched!
    v1_sha = hashlib.sha256((PROTO_DIR / "preanalysis_protocol.json").read_bytes()).hexdigest()
    assert v1_sha == (PROTO_DIR / "preanalysis_protocol.sha256").read_text(encoding="utf-8").split()[0]
    split_sha = hashlib.sha256((PROTO_DIR / "split_lock.json").read_bytes()).hexdigest()
    assert split_sha == (PROTO_DIR / "split_lock.sha256").read_text(encoding="utf-8").split()[0]
    v2_sha = hashlib.sha256((PROTO_DIR / "protocol_v2_revision_amendment.json").read_bytes()).hexdigest()
    assert v2_sha == (PROTO_DIR / "protocol_v2_revision_amendment.sha256").read_text(encoding="utf-8").split()[0]

    v3 = {
        "protocol_version": "v3.0_post_two_independent_audits_final_amendment",
        "amended_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v1_protocol_sha256": v1_sha,
        "split_lock_sha256": split_sha,
        "v2_amendment_sha256": v2_sha,
        "transparency_statement": (
            "Original v1 pre-analysis protocol and v2 amendment remain preserved unmodified on disk. "
            "This v3 amendment records all mathematical, statistical, provenance, and reproducibility corrections "
            "motivated by two independent post-v2 audits. All v2/v3 extensions are explicitly labeled post-audit "
            "or exploratory, distinct from pre-specified v1 held-out hypotheses."
        ),
        "v3_corrections": [
            "1. Replaced invalid parametric 3-link (linear/log/clipped-logit) 'scale-invariant specificity' claim with genuinely monotone-link-invariant exact 2x2 strict rank-reversal rates and nonparametric monotone-additive (ACE/PAVA) residual modularity Q_mono_z tested against refitted parametric-bootstrap permutation nulls (0% FPR verified across 7 noiseless + 5 noisy monotone links run through the identical pipeline). Retained linear/log/logit scores strictly as diagnostic comparators quantifying ~3-fold link-curvature inflation.",
            "2. Documented Podosphaera xanthii (moury_M10, moury_M11) provenance: zero strict 2x2 crossovers (0/55,575 and 0/79,515 tetrads), raw-scale logit interaction variance shares 3.25e-19 and 4.71e-19, absent from Moury Raw_Data_Plant_Parasite_Interactions.xlsx (indicating main-effect logistic-scale values rather than empirical GxG). Added explicit data_origin_type column for all 67 matrices.",
            "3. Recast Theorem 1 as Proposition 1, repaired Proposition 1c to require preservation of active-frontier non-dominance (m_cross_joint = 0, e.g., M_ij >= v_mono* on active worst-case strains j in J*(i*) for some i* in I*), added the exact 4x4 counterexample to UT4, and corrected v2's invalid bound chain into two separate exact upper bounds: (a) 0 <= delta_mix <= m_cross_joint <= m_cross_max and (b) 0 <= delta_mix <= ub_gamma_tight.",
            "4. Implemented symmetric two-stage lexicographic tie-breaking LP (Stage 1: min worst-case burden; Stage 2: min training mean burden within 1e-10) matching monoculture tie-breaking, and logged untied Stage-1 LP sensitivity.",
            "5. Added gold-standard biological replicate-split cross-validation (code/04b_replicate_split_validation.py) across all N=40 raw replicate-bearing plant matrices (K=14 parasite species), evaluating Half A -> Half B cross-replicate protection, simultaneous out-of-strain + out-of-replicate LOSO, split-half biological GxG reliability r(gamma_A, gamma_B), matched pure-additive + empirical-replicate-noise negative controls, and high-SNR (r_gAB >= 0.50) vs low-SNR (< 0.50) stratification.",
            "6. Eliminated full-matrix m_cross_joint -> LOSO circularity by evaluating strictly leakage-free training-only outer 50/50 split m_cross_joint(A_train) -> A_test worst-case gain and replicate-split m_cross_joint(Half A) -> Half B worst-case gain, while labeling full-matrix m_cross_joint vs LOSO transparently as post-hoc association.",
            "7. Renamed SD=0.05/0.10 perturbation checks accurately ('unperturbed observed-matrix gain under normalized-scale Gaussian perturbations'), dropped 'tight' from 'exact upper bound', and reported all borderline/non-significant results (M21 exclusion P=0.084, random-GxG null excess P=0.89, pooled replicate-split excess vs noise control) openly in Abstract and Results.",
            "8. Matched binary threshold Curveball compute budgets identically between observed and additive+noise null matrices (n_perm=200, n_restarts=4, burnin_mult=10, between_mult=4 on both); named WINE_tiebroken explicitly alongside literal bipartite::wine WINE_fillonly sensitivity; upgraded 2-host envelope evaluator to true worst-case O(P log P); added --from-processed offline entry point and exact package versions; eliminated hardcoded Figure 3B synthetic control; fixed Table 1 Moury cluster count (13) and bibliography details."
        ],
        "v3_parameters": {
            "modularity_null_permutations": 200,
            "monotone_link_invariant_permutations": 80,
            "binary_curveball_permutations_obs_and_null_matched": 200,
            "binary_threshold_noise_null_matrices": 8,
            "binary_curveball_restarts_obs_and_null_matched": 4,
            "binary_curveball_burnin_mult": 10,
            "binary_curveball_between_mult": 4,
            "virulence_cost_permutations": 200,
            "lexicographic_lp_stage2_tol": 1e-12,
            "oos_split50_reps": 40,
            "oos_noise_null_loso_reps": 15,
            "perturbation_noise_reps": 30,
            "replicate_split_reps": 30,
            "replicate_split_loso_reps": 10,
            "high_snr_split_half_threshold": 0.50,
            "unit_tests": "UT1-UT6 (including 7 noiseless + 5 noisy monotone-link FPR suite, Review 2 4x4 Prop 1c counterexample, literal vs tie-broken WINE check, O(P log P) exact 2-mix, and replicate-split pure-additive noise-free truth <= 0 check)"
        },
        "separate_exact_upper_bounds": {
            "frontier_bound": "0 <= delta_mix <= m_cross_joint <= m_cross_max (with delta_mix > 0 iff m_cross_joint > 0)",
            "additive_residual_bound": "0 <= delta_mix <= ub_gamma_tight <= ub_gamma_range",
            "note_correcting_v2": "m_cross_max <= ub_gamma_tight is NOT generally true (violated on moury_M04, caseys_glycine, dutta_zt_virulence, hillung_tev_logaccum); the two bounds are independent."
        }
    }

    out_json = PROTO_DIR / "protocol_v3_revision_amendment.json"
    out_json.write_text(json.dumps(v3, indent=2) + "\n", encoding="utf-8", newline="\n")
    v3_sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    (PROTO_DIR / "protocol_v3_revision_amendment.sha256").write_text(
        f"{v3_sha}  protocol_v3_revision_amendment.json\n", encoding="utf-8", newline="\n"
    )
    print(f"Frozen protocol_v3_revision_amendment.json SHA-256: {v3_sha}")


if __name__ == "__main__":
    main()
