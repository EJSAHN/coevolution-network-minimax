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
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
PROTO_DIR = ROOT / "protocol"


def main() -> None:
    # 1. Verify v1 locked files remain 100% untouched
    v1_proto_path = PROTO_DIR / "preanalysis_protocol.json"
    v1_proto_sha = hashlib.sha256(v1_proto_path.read_bytes()).hexdigest()
    assert v1_proto_sha == (PROTO_DIR / "preanalysis_protocol.sha256").read_text(encoding="utf-8").split()[0]

    split_path = PROTO_DIR / "split_lock.json"
    split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    assert split_sha == (PROTO_DIR / "split_lock.sha256").read_text(encoding="utf-8").split()[0]
    split_obj = json.loads(split_path.read_text(encoding="utf-8"))

    # 2. Apply EXACT original split assignment onto updated matrix_catalog.csv
    cat = pd.read_csv(PROC / "matrix_catalog.csv")
    pilot_clusters = set(split_obj["pilot_clusters"])
    heldout_clusters = set(split_obj["heldout_clusters"])

    def assign_split(row):
        if row["tier"] == "phage_auxiliary":
            return "auxiliary_phage"
        if row["parasite_cluster"] in pilot_clusters:
            return "pilot"
        if row["parasite_cluster"] in heldout_clusters:
            return "heldout"
        raise ValueError(f"Unassigned cluster: {row['parasite_cluster']}")

    cat["split"] = cat.apply(assign_split, axis=1)
    assert int((cat["split"] == "pilot").sum()) == 8
    assert int((cat["split"] == "heldout").sum()) == 41
    assert int((cat["split"] == "auxiliary_phage").sum()) == 18
    cat.to_csv(PROC / "matrix_catalog_locked.csv", index=False, lineterminator="\n")

    # 3. Freeze v2 Post-Audit Revision Amendment JSON (LF + SHA-256)
    amendment = {
        "amendment_version": "2.0.0",
        "status": "Post-audit methodological revision amendment (v1 preanalysis_protocol.json preserved verbatim for audit transparency; locally SHA-256 frozen, not externally registered on OSF).",
        "v1_protocol_sha256": v1_proto_sha,
        "split_lock_sha256": split_sha,
        "summary_of_v1_defects_corrected": [
            "1. Nestedness metric fidelity: separated standard Almeida-Neto & Ulrich (2011) WNODF (strictly decreasing fill) from WNODA (decreasing abundance/marginal sum, Pinheiro et al. 2019), and replaced Euclidean proxy with exact Galeano et al. (2009) bipartite::wine algorithm (relative weighted Manhattan distance, shuffle.equiprob, mpack).",
            "2. Invalid sign-flip tests removed: eliminated symmetric sign-flip and Wilcoxon-vs-zero p-values on mathematically non-negative quantities (delta_mix, rel_buffering, any_flip_rate, z_span); replaced with genuinely signed out-of-sample cross-validation (LOSO and 50/50 split-strain CV) and genuinely signed observed-minus-null-noise excess tests.",
            "3. Scale-invariant residual modularity: added log(M+0.05) and logit(clip(M,0.02,0.98)) residual modularity z-score tests to separate true biological GxG modularity from linear-scale curvature of monotone Rank-1/logistic main-effect models; explicitly report unsupported v1 H2 paired test (Q_signed_z vs Q_raw_z).",
            "4. Exact Farkas frontier theorem & bound: replaced post-hoc single-strain crossover correlation with proven exact joint frontier margin m_cross_joint satisfying 0 <= delta_mix <= m_cross_joint <= m_cross_max <= ub_gamma_tight and delta_mix > 0 iff m_cross_joint > 0, plus exact monotone-link vanishing for M_ij = f(a_i + b_j).",
            "5. Null-model clipping consistency: re-decompose clipped null matrices (M_null = clip(M_add + perm_g, 0, 1)) into exact (mu_n, alpha_n, beta_n, gamma_n), verify covariance identity error <= 1e-12 on every null draw, log clipping rates/margin drift, and include unclipped residual sensitivity checks; rename row-shuffled null honestly.",
            "6. Exact all-pairs 2-host mixture search across all H*(H-1)/2 pairs (replacing top-15 candidate heuristic) plus matched-subset normalized vs native non-negative buffering comparison.",
            "7. Threshold instability calibration: increased Curveball null draws to N=300 (burn-in 10*nr, between-draw 4*nr), report both empirical permutation tail p<=0.025/0.05 and z>1.96 regimes, add additive-plus-noise baseline for z-span/flip-rate, and replace 'phase transition' with 'threshold classification instability'.",
            "8. Taxonomy, provenance, and trait orientation fixes: corrected Gurney et al. (2017) host from P. fluorescens SBW25 to Pseudomonas aeruginosa PAO1 (framed honestly as a single-host bacteria-phage comparator with non-independent replicate/time-series aggregation); excluded 2 pilot Macrophomina phaseolina matrices from external_non_moury_heldout sensitivity; inverted Moury M21 (HR defense necrosis, r=-0.724 with M22 sporulation) via 4-M21 into HR-absence susceptibility with raw/excluded sensitivity check.",
        ],
        "revised_parameters": {
            "modularity_null_permutations": 200,
            "scale_transforms": ["linear", "log_eps005", "logit_clip002_098"],
            "binary_curveball_permutations": 300,
            "binary_curveball_burnin_mult": 10,
            "binary_curveball_between_mult": 4,
            "binary_tail_alpha_one_sided": 0.025,
            "binary_tail_alpha_nominal": 0.05,
            "virulence_cost_permutations": 200,
            "oos_split_strain_repeats": 40,
            "assay_noise_perturbation_sds": [0.05, 0.10],
            "assay_noise_repeats": 30,
        },
        "separation_of_confirmatory_vs_post_audit_analyses": {
            "v1_original_prespecified_retained": [
                "H1a (eta2_main vs raw quantitative nestedness across K=13)",
                "H2_paired (Q_signed_resid_z minus Q_raw_z across K=13 — explicitly reported as unsupported)",
                "H4b_global (eta2_gxg and Q_signed_resid_z vs delta_mix across K=13 — global modularity explicitly reported as unsupported)",
                "H5a (virulence-breadth covariance decomposition c_beta vs null-calibrated residual delta_r)",
            ],
            "v2_post_audit_revisions_and_exploratory_additions": [
                "Theorem 1 (Monotone-link vanishing, exact Farkas joint frontier condition m_cross_joint, and global-topology decoupling)",
                "Out-of-sample minimax generalization (Leave-One-Strain-Out CV & 50/50 Split-Strain CV worst-case gain vs mean-strain insurance premium vs noise-null OOS baseline)",
                "Assay measurement-noise perturbation robustness (5% and 10% Gaussian SD) of minimax vs monoculture",
                "Scale-invariant residual modularity on log and logit transforms (z_log, z_logit) plus exact Barber identity audit",
                "Signed observed-minus-noise-null excess tests for in-sample delta_mix, threshold flip rate, and z-span",
                "Exact all-pairs 2-host mixture capture (in-sample and LOSO out-of-sample)",
                "M21 trait-orientation sensitivity (4-M21 vs M21 excluded vs raw M21)",
            ],
        },
    }

    am_path = PROTO_DIR / "protocol_v2_revision_amendment.json"
    am_bytes = (json.dumps(amendment, indent=2) + "\n").encode("utf-8")
    am_path.write_bytes(am_bytes)
    am_sha = hashlib.sha256(am_bytes).hexdigest()
    (PROTO_DIR / "protocol_v2_revision_amendment.sha256").write_bytes(
        f"{am_sha}  protocol_v2_revision_amendment.json\n".encode("utf-8")
    )
    print(f"Updated matrix_catalog_locked.csv (pilot=8, heldout=41, phage=18; Paer PAO1 fixed)")
    print(f"Frozen protocol_v2_revision_amendment.json SHA-256: {am_sha}")


if __name__ == "__main__":
    main()
