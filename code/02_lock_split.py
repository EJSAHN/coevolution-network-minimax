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
PROC_DIR = ROOT / "data" / "processed"
PROTO_DIR = ROOT / "protocol"
PROTO_DIR.mkdir(parents=True, exist_ok=True)

# Outcome-blind stratified pilot calibration clusters (K_pilot = 4 distinct parasite species):
# Selected strictly prior to computing any network, ANOVA, or LP game metrics to span:
#   - Biotroph (Puccinia hordei), Hemibiotroph perennial (Venturia inaequalis),
#     Hemibiotroph oomycete (Phytophthora capsici), External necrotroph (Macrophomina phaseolina).
PILOT_PARASITE_CLUSTERS = [
    "Puccinia hordei",
    "Venturia inaequalis",
    "Phytophthora capsici",
    "Macrophomina phaseolina",
]


def main() -> None:
    cat = pd.read_csv(PROC_DIR / "matrix_catalog.csv")
    plant = cat[cat["tier"] == "plant_primary"].copy()
    phage = cat[cat["tier"] == "phage_auxiliary"].copy()

    all_clusters = sorted(plant["parasite_cluster"].unique().tolist())
    for c in PILOT_PARASITE_CLUSTERS:
        if c not in all_clusters:
            raise ValueError(f"Pilot cluster missing from catalog: {c}")

    heldout_clusters = [c for c in all_clusters if c not in PILOT_PARASITE_CLUSTERS]
    assert len(PILOT_PARASITE_CLUSTERS) == 4
    assert len(heldout_clusters) == 13
    assert set(PILOT_PARASITE_CLUSTERS).isdisjoint(set(heldout_clusters))

    split_map = {}
    for _, r in plant.iterrows():
        split_map[r["matrix_id"]] = "pilot" if r["parasite_cluster"] in PILOT_PARASITE_CLUSTERS else "heldout"
    for _, r in phage.iterrows():
        split_map[r["matrix_id"]] = "auxiliary_phage"

    cat["split"] = cat["matrix_id"].map(split_map)
    cat.to_csv(PROC_DIR / "matrix_catalog_locked.csv", index=False, lineterminator="\n")

    lock_obj = {
        "protocol_status": "local_sha256_frozen_not_osf_registered",
        "split_unit": "parasite_species_cluster",
        "selection_basis": "Outcome-blind stratification by pathogen taxon, trophic mode, host life history, and archive provenance prior to metric computation.",
        "n_pilot_clusters": len(PILOT_PARASITE_CLUSTERS),
        "n_heldout_clusters": len(heldout_clusters),
        "n_pilot_matrices": int((cat["split"] == "pilot").sum()),
        "n_heldout_matrices": int((cat["split"] == "heldout").sum()),
        "n_auxiliary_phage_matrices": int((cat["split"] == "auxiliary_phage").sum()),
        "pilot_clusters": PILOT_PARASITE_CLUSTERS,
        "heldout_clusters": heldout_clusters,
        "pilot_matrix_ids": sorted(cat.loc[cat["split"] == "pilot", "matrix_id"].tolist()),
        "heldout_matrix_ids": sorted(cat.loc[cat["split"] == "heldout", "matrix_id"].tolist()),
        "auxiliary_phage_matrix_ids": sorted(cat.loc[cat["split"] == "auxiliary_phage", "matrix_id"].tolist()),
    }

    lock_path = PROTO_DIR / "split_lock.json"
    text = json.dumps(lock_obj, indent=2) + "\n"
    lock_path.write_bytes(text.encode("utf-8"))
    sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    (PROTO_DIR / "split_lock.sha256").write_bytes(f"{sha}  split_lock.json\n".encode("utf-8"))
    print(f"Locked split_lock.json (LF): pilot={lock_obj['n_pilot_clusters']} clusters ({lock_obj['n_pilot_matrices']} matrices), heldout={lock_obj['n_heldout_clusters']} clusters ({lock_obj['n_heldout_matrices']} matrices), auxiliary_phage={lock_obj['n_auxiliary_phage_matrices']} matrices")
    print(f"split_lock.json SHA-256: {sha}")


if __name__ == "__main__":
    main()
