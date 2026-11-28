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
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "CoevolutionNetworkMinimax/1.0"}

CANONICAL_SOURCES = [
    {
        "source_id": "moury2021_zenodo",
        "filename": "moury2021_Uploaded_Zenodo_06_08_21.zip",
        "canonical_dataset_doi": "10.5281/zenodo.5167270",
        "primary_paper_doi": "10.24072/pcjournal.51",
        "download_url": "https://zenodo.org/api/records/5167270/files/Uploaded_Zenodo_06_08_21.zip/content",
        "license": "CC-BY-4.0",
        "citation": "Moury et al. (2021) Peer Community Journal 1:e44",
    },
    {
        "source_id": "caseys2021_dryad",
        "filename": "caseys2021_Caseys_2021.zip",
        "canonical_dataset_doi": "10.25338/B8Z91N",
        "primary_paper_doi": "10.1093/g3journal/jkab175",
        "download_url": "https://zenodo.org/api/records/4768042/files/Caseys_2021.zip/content",
        "license": "CC0-1.0",
        "citation": "Caseys et al. (2021) G3 Genes|Genomes|Genetics 11:jkab175",
    },
    {
        "source_id": "dutta2021_dryad",
        "filename": "dutta2020_Dutta_et_al_2020_phenotypic_Dataset.csv",
        "canonical_dataset_doi": "10.5061/dryad.j3tx95x9m",
        "primary_paper_doi": "10.1111/eva.13117",
        "download_url": "https://zenodo.org/api/records/4110942/files/Dutta_et_al_2020_phenotypic_Dataset.csv/content",
        "license": "CC0-1.0",
        "citation": "Dutta et al. (2021) Evolutionary Applications 14:335-347",
    },
    {
        "source_id": "usda_adc_macrophomina",
        "filename": "usda_adc_macrophomina_data2023-04-18.xlsx",
        "canonical_dataset_doi": "10.15482/USDA.ADC/28347167.v1",
        "primary_paper_doi": "10.1094/PDIS-10-24-2230-RE",
        "download_url": "https://ndownloader.figshare.com/files/53615105",
        "license": "CC0-1.0",
        "citation": "Mengistu et al. (2025) Plant Disease 109:2102-2113",
    },
    {
        "source_id": "blatnik2022_zenodo",
        "filename": "blatnik2022_WP3_Plants_11_1319.xlsx",
        "canonical_dataset_doi": "10.5281/zenodo.5521310",
        "primary_paper_doi": "10.3390/plants11101319",
        "download_url": "https://zenodo.org/api/records/5521310/files/WP3%20Blatnik%20et%20al%202022_Plants%2011_1319.xlsx/content",
        "license": "CC-BY-4.0",
        "citation": "Blatnik et al. (2022) Plants 11:1319",
    },
    {
        "source_id": "laine2018_dryad",
        "filename": "laine_gh337n5_EvolLett.xlsx",
        "canonical_dataset_doi": "10.5061/dryad.gh337n5",
        "primary_paper_doi": "10.1002/evl3.48",
        "download_url": "https://zenodo.org/api/records/5012428/files/Laine&Makinen_EvolLett_Data.xlsx/content",
        "license": "CC0-1.0",
        "citation": "Laine & Makinen (2018) Evolution Letters 2:126-133",
    },
    {
        "source_id": "ruud2019_dryad",
        "filename": "parastag_307cm0h_Phenotype_data.xlsx",
        "canonical_dataset_doi": "10.5061/dryad.307cm0h",
        "primary_paper_doi": "10.3835/plantgenome2018.12.0105",
        "download_url": "https://zenodo.org/api/records/3875480/files/Ruud%20et%20al%20GWAS%20-%20Phenotype%20data.xlsx/content",
        "license": "CC0-1.0",
        "citation": "Ruud et al. (2019) The Plant Genome 12:180105",
    },
    {
        "source_id": "hillung2014_dryad",
        "filename": "tev_h443d_Raw_fitness_data.xlsx",
        "canonical_dataset_doi": "10.5061/dryad.h443d",
        "primary_paper_doi": "10.1111/evo.12458",
        "download_url": "https://zenodo.org/api/records/4958372/files/Raw%20fitness%20data.xlsx/content",
        "license": "CC0-1.0",
        "citation": "Hillung et al. (2014) Evolution 68:2467-2480",
    },
    {
        "source_id": "gurney2017_dryad",
        "filename": "phage_5dk27_Matrix_data_and_code.zip",
        "canonical_dataset_doi": "10.5061/dryad.5dk27",
        "primary_paper_doi": "10.1111/mec.14008",
        "download_url": "https://zenodo.org/api/records/4991777/files/Matrix_data_and_code.zip/content",
        "license": "CC0-1.0",
        "citation": "Gurney et al. (2017) Molecular Ecology 26:1764-1777",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    expected_path = RAW_DIR / "expected_sha256.json"
    expected = {}
    if expected_path.exists():
        expected = json.loads(expected_path.read_text(encoding="utf-8"))

    # Remove stale non-canonical scout files if present in raw dir
    keep_names = {s["filename"] for s in CANONICAL_SOURCES} | {"expected_sha256.json", "source_manifest.json"}
    for p in RAW_DIR.iterdir():
        if p.is_file() and p.name not in keep_names:
            p.unlink()

    manifest = []
    sha_map = {}
    total_bytes = 0
    for src in CANONICAL_SOURCES:
        dest = RAW_DIR / src["filename"]
        if not dest.exists() or dest.stat().st_size == 0:
            resp = requests.get(src["download_url"], headers=HEADERS, timeout=90, allow_redirects=True)
            if resp.status_code != 200 or len(resp.content) == 0:
                raise RuntimeError(f"Failed download for {src['source_id']}: HTTP {resp.status_code}")
            dest.write_bytes(resp.content)
        digest = sha256_file(dest)
        if src["filename"] in expected and expected[src["filename"]] != digest:
            raise ValueError(f"SHA-256 mismatch for {src['filename']}: got {digest}, expected {expected[src['filename']]}")
        sha_map[src["filename"]] = digest
        sz = dest.stat().st_size
        total_bytes += sz
        manifest.append({**src, "bytes": sz, "sha256": digest})
        print(f"[OK] {src['source_id']:24s} | {sz:10d} bytes | {digest[:16]}...")

    if not expected_path.exists():
        expected_path.write_text(json.dumps(sha_map, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (RAW_DIR / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Verified {len(manifest)} canonical archives ({total_bytes / (1024*1024):.2f} MB total).")


if __name__ == "__main__":
    main()
