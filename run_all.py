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

import argparse
import gzip
import hashlib
import json
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify_protocol_hashes() -> None:
    """Verify LF line endings and SHA-256 checksums of all frozen protocol files (read-only; never overwrites)."""
    for rel, sha_rel in [
        ("protocol/split_lock.json", "protocol/split_lock.sha256"),
        ("protocol/preanalysis_protocol.json", "protocol/preanalysis_protocol.sha256"),
        ("protocol/protocol_v2_revision_amendment.json", "protocol/protocol_v2_revision_amendment.sha256"),
        ("protocol/protocol_v3_revision_amendment.json", "protocol/protocol_v3_revision_amendment.sha256"),
        ("protocol/protocol_v4_revision_amendment.json", "protocol/protocol_v4_revision_amendment.sha256"),
    ]:
        p = ROOT / rel
        sp = ROOT / sha_rel
        assert p.exists() and sp.exists(), f"Missing frozen protocol file: {rel}"
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"{rel} has CRLF line endings; expected LF."
        actual = hashlib.sha256(raw).hexdigest()
        expected = sp.read_text(encoding="utf-8").split()[0]
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        print(f"[VERIFIED] {rel}: {actual[:16]}...")


def verify_processed_matrices() -> None:
    """Verify SHA-256 checksums of all 67 harmonized CSV matrices and the N=40 long-form biological replicate dataset."""
    cat = pd.read_csv(ROOT / "data" / "processed" / "matrix_catalog_locked.csv")
    for _, row in cat.iterrows():
        mp = ROOT / "data" / "processed" / "matrices" / f"{row['matrix_id']}.csv"
        assert mp.exists(), f"Missing processed matrix CSV: {mp.name}"
        actual = hashlib.sha256(mp.read_bytes()).hexdigest()
        assert actual == row["matrix_sha256"], f"CSV SHA-256 mismatch for {row['matrix_id']}"
    print(f"[VERIFIED] All {len(cat)} harmonized CSV matrices match matrix_catalog_locked.csv.")

    rep_p = ROOT / "data" / "processed" / "replicate_observations_N40.csv.gz"
    rep_s = ROOT / "data" / "processed" / "replicate_observations_N40.sha256"
    assert rep_p.exists() and rep_s.exists(), "Missing offline replicate dataset replicate_observations_N40.csv.gz!"
    raw_gz = rep_p.read_bytes()
    actual_r = hashlib.sha256(raw_gz).hexdigest()
    expected_r = rep_s.read_text(encoding="utf-8").split()[0]
    assert actual_r == expected_r, f"SHA-256 mismatch for {rep_p.name}: {actual_r} != {expected_r}"
    hist_p = ROOT / "protocol" / "replicate_gzip_hash_history.json"
    if hist_p.exists():
        hist = json.loads(hist_p.read_text(encoding="utf-8"))
        assert actual_r == hist["current_deterministic_gzip_sha256"], "Deterministic gzip hash mismatch vs hash history!"
        decomp_sha = hashlib.sha256(gzip.decompress(raw_gz)).hexdigest()
        assert decomp_sha == hist["decompressed_csv_sha256"], f"Decompressed CSV SHA-256 mismatch: {decomp_sha}"
    print(f"[VERIFIED] {rep_p.name}: gz={actual_r[:16]}... | csv_payload={hashlib.sha256(gzip.decompress(raw_gz)).hexdigest()[:16]}...")


def run_step(rel_script: str) -> None:
    script = ROOT / rel_script
    print(f"\n>>> Running {rel_script} ...")
    proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"Step failed ({proc.returncode}): {rel_script}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce quantitative host-pathogen network, monotone-link specificity, biological replicate-split, and minimax diversity analyses."
    )
    parser.add_argument(
        "--from-processed",
        action="store_true",
        help="Offline entry point: verify all 67 processed CSVs, N=40 replicate observations, and frozen protocols, then recompute UT1-UT6, replicate-split CV, full validation, and figures without requiring raw archives.",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip downloading raw archives if data/raw is already populated (runs full harmonization + replicate-split CV + validation).",
    )
    parser.add_argument(
        "--with-manuscript",
        action="store_true",
        help="Also build manuscript DOCX/PDF and run 8-gate verification (if manuscript scripts are present).",
    )
    args = parser.parse_args()

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    verify_protocol_hashes()

    if args.from_processed:
        verify_processed_matrices()
        for step in cfg["scripts_from_processed"]:
            run_step(step)
    else:
        for step in cfg["scripts_core"]:
            if args.skip_fetch and step.endswith("00_fetch_sources.py"):
                continue
            run_step(step)

    if args.with_manuscript:
        for extra in ["code/07_build_manuscript.py", "code/08_verify_manuscript_8gates.py"]:
            if (ROOT / extra).exists():
                run_step(extra)

    verify_protocol_hashes()
    print("\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
