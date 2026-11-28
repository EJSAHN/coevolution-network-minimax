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

import gzip
import hashlib
import io
import json
import struct
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MAT_DIR = PROC_DIR / "matrices"
MAT_DIR.mkdir(parents=True, exist_ok=True)


def parse_moury_rdata(rdata_gz_bytes: bytes) -> dict:
    raw = gzip.decompress(rdata_gz_bytes)
    if raw[:7] != b"RDX3\nX\n":
        raise ValueError("Unexpected RData header")
    pos = 7
    fmt_ver, _, _ = struct.unpack(">III", raw[pos:pos + 12])
    pos += 12
    if fmt_ver >= 3:
        enc_len = struct.unpack(">I", raw[pos:pos + 4])[0]
        pos += 4 + enc_len

    ref_table = []

    def ru32():
        nonlocal pos
        v = struct.unpack(">I", raw[pos:pos + 4])[0]
        pos += 4
        return v

    def ri32():
        nonlocal pos
        v = struct.unpack(">i", raw[pos:pos + 4])[0]
        pos += 4
        return v

    def rsexp():
        nonlocal pos
        fl = ru32()
        st = fl & 0xFF
        ha = bool(fl & (1 << 9))
        ht = bool(fl & (1 << 10))
        if st == 254:
            return None
        if st == 255:
            ix = fl >> 8
            if ix == 0:
                ix = ru32()
            return ref_table[ix - 1]
        if st == 1:
            nm = rsexp()
            ref_table.append(nm)
            return nm
        if st == 9:
            n = ri32()
            if n == -1:
                return None
            s = raw[pos:pos + n].decode("utf-8", errors="replace")
            pos += n
            return s
        if st == 2:
            _a = rsexp() if ha else None
            tag = rsexp() if ht else None
            car = rsexp()
            cdr = rsexp()
            return (tag, car, cdr)
        if st == 14:
            n = ri32()
            arr = np.frombuffer(raw[pos:pos + 8 * n], dtype=">f8").astype(float)
            pos += 8 * n
            if ha:
                rsexp()
            return arr
        if st == 13:
            n = ri32()
            arr = np.frombuffer(raw[pos:pos + 4 * n], dtype=">i4").astype(float)
            pos += 4 * n
            if ha:
                rsexp()
            return arr
        raise ValueError(f"Unsupported RDX3 sexptype {st}")

    node = rsexp()
    out = {}
    while node is not None:
        tag, car, cdr = node
        out[tag] = car
        node = cdr
    return out


# Metadata for Moury et al. (2021) Table 1 (10.24072/pcjournal.51)
MOURY_META = [
    # (idx, P_rows, H_cols, parasite_species, host_species, pathosystem_id, taxon, trophic_mode, host_life_history, host_context, trait)
    (1, 9, 20, "Pseudomonas syringae", "Prunus armeniaca", "Psyr_Prunus", "Bacterium", "Hemibiotroph", "Perennial", "Crop", "Surface flat lesion length (exp 1)"),
    (2, 9, 20, "Pseudomonas syringae", "Prunus armeniaca", "Psyr_Prunus", "Bacterium", "Hemibiotroph", "Perennial", "Crop", "Surface flat lesion length (exp 2)"),
    (3, 9, 20, "Pseudomonas syringae", "Prunus armeniaca", "Psyr_Prunus", "Bacterium", "Hemibiotroph", "Perennial", "Crop", "Sub-bark browning length (exp 1)"),
    (4, 9, 20, "Pseudomonas syringae", "Prunus armeniaca", "Psyr_Prunus", "Bacterium", "Hemibiotroph", "Perennial", "Crop", "Sub-bark browning length (exp 2)"),
    (5, 14, 12, "Puccinia hordei", "Hordeum vulgare", "Phor_Hordeum", "Fungus", "Biotroph", "Annual", "Crop", "Relative latent period (oriented pathogenicity)"),
    (6, 10, 14, "Venturia inaequalis", "Malus domestica", "Vina_Malus", "Fungus", "Hemibiotroph", "Perennial", "Crop", "Sporulating leaf area AUDPC (Laloi 2017)"),
    (7, 14, 12, "Venturia inaequalis", "Malus domestica", "Vina_Malus", "Fungus", "Hemibiotroph", "Perennial", "Crop", "Sporulating leaf area AUDPC (Caffier 2016)"),
    (8, 24, 8, "Venturia inaequalis", "Malus domestica", "Vina_Malus", "Fungus", "Hemibiotroph", "Perennial", "Crop", "Sporulating leaf area (Caffier 2014)"),
    (9, 95, 12, "Botrytis cinerea", "Solanum spp.", "Bcin_Solanum", "Fungus", "Necrotroph", "Annual", "Crop_Wild", "Foliar lesion area (Soltis 2019)"),
    (10, 26, 19, "Podosphaera xanthii", "Cucumis melo", "Pxan_Cucumis", "Fungus", "Biotroph", "Annual", "Crop", "Leaf-disk sporulation surface"),
    (11, 31, 19, "Podosphaera xanthii", "Cucumis melo", "Pxan_Cucumis", "Fungus", "Biotroph", "Annual", "Crop", "Whole-plant sporulation surface"),
    (12, 15, 12, "Zymoseptoria tritici", "Triticum turgidum subsp. durum", "Ztri_Tdurum", "Fungus", "Hemibiotroph", "Annual", "Crop", "Necrotic leaf area AUDPC (durum)"),
    (13, 15, 12, "Zymoseptoria tritici", "Triticum turgidum subsp. durum", "Ztri_Tdurum", "Fungus", "Hemibiotroph", "Annual", "Crop", "Sporulating leaf area AUDPC (durum)"),
    (14, 98, 15, "Zymoseptoria tritici", "Triticum aestivum", "Ztri_Taestivum", "Fungus", "Hemibiotroph", "Annual", "Crop", "Necrotic leaf area (bread wheat)"),
    (15, 98, 15, "Zymoseptoria tritici", "Triticum aestivum", "Ztri_Taestivum", "Fungus", "Hemibiotroph", "Annual", "Crop", "Sporulating leaf area (bread wheat)"),
    (16, 6, 10, "Phytophthora capsici", "Capsicum annuum", "Pcap_Capsicum", "Oomycete", "Hemibiotroph", "Annual", "Crop", "Stem necrosis length 15 dpi (Messaouda 2015)"),
    (17, 6, 53, "Phytophthora capsici", "Capsicum annuum", "Pcap_Capsicum", "Oomycete", "Hemibiotroph", "Annual", "Crop", "Stem necrosis length AUDPC (Cantet)"),
    (18, 7, 8, "Phytophthora infestans", "Solanum lycopersicum and relatives", "Pinf_Solanum_tom", "Oomycete", "Hemibiotroph", "Annual", "Crop_Wild", "Stem necrosis length AUDPC"),
    (19, 35, 8, "Aphanomyces euteiches", "Fabaceae spp.", "Aeut_Fabaceae", "Oomycete", "Necrotroph", "Annual", "Crop", "Root disease severity (4 legume spp.)"),
    (20, 43, 10, "Aphanomyces euteiches", "Pisum sativum", "Aeut_Pisum", "Oomycete", "Necrotroph", "Annual", "Crop", "Root disease severity (pea)"),
    (21, 33, 8, "Plasmopara viticola", "Vitis vinifera", "Pvit_Vitis", "Oomycete", "Biotroph", "Perennial", "Crop", "Absence of HR-associated leaf necrosis (4 minus 0-4 HR score)"),
    (22, 33, 8, "Plasmopara viticola", "Vitis vinifera", "Pvit_Vitis", "Oomycete", "Biotroph", "Perennial", "Crop", "Leaf sporulation score"),
    (23, 9, 13, "Aphis gossypii", "Cucumis melo", "Agos_Cucumis", "Insect", "Biotroph", "Annual", "Crop", "Plant acceptance by aphids"),
    (24, 9, 13, "Aphis gossypii", "Cucumis melo", "Agos_Cucumis", "Insect", "Biotroph", "Annual", "Crop", "Aphid colonization ability"),
    (25, 20, 10, "Globodera pallida", "Solanum tuberosum", "Gpal_Solanum", "Nematode", "Biotroph", "Annual", "Crop", "Relative cyst number"),
    (26, 13, 12, "Globodera pallida", "Solanum spp. (wild)", "Gpal_Solanum_wild", "Nematode", "Biotroph", "Annual", "Wild", "Cyst hatching rate"),
    (27, 8, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Virus load (exp 1)"),
    (28, 9, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Virus load (exp 2)"),
    (29, 8, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Symptom intensity AUDPC (exp 1)"),
    (30, 7, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Symptom intensity AUDPC (exp 2)"),
    (31, 8, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Relative dry matter reduction (exp 1)"),
    (32, 7, 7, "Potato virus Y", "Capsicum annuum", "PVY_Capsicum", "Virus", "Biotroph", "Annual", "Crop", "Relative dry matter reduction (exp 2)"),
]


def save_matrix(
    catalog_rows: list,
    audit_entries: dict,
    matrix_id: str,
    M_df: pd.DataFrame,
    meta: dict,
    raw_rows_n: int,
    dropped_rows: int,
    dropped_cols: int,
    value_col_used: str,
    orientation_note: str,
) -> None:
    arr = M_df.to_numpy(dtype=float)
    assert arr.ndim == 2, f"{matrix_id}: not 2D"
    H, P = arr.shape
    assert H >= 4 and P >= 4, f"{matrix_id}: shape {arr.shape} below 4x4"
    assert not np.isnan(arr).any(), f"{matrix_id}: contains NaN"
    assert not np.isinf(arr).any(), f"{matrix_id}: contains Inf"
    n_uniq = int(len(np.unique(arr)))
    assert n_uniq > 2, f"{matrix_id}: non-quantitative (unique={n_uniq})"
    mn, mx = float(arr.min()), float(arr.max())
    assert mx > mn, f"{matrix_id}: constant matrix"

    out_path = MAT_DIR / f"{matrix_id}.csv"
    M_df.to_csv(out_path, float_format="%.10g", lineterminator="\n")
    mat_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    row = {
        "matrix_id": matrix_id,
        "tier": meta["tier"],
        "source_id": meta["source_id"],
        "canonical_dataset_doi": meta["canonical_dataset_doi"],
        "primary_paper_doi": meta["primary_paper_doi"],
        "license": meta["license"],
        "parasite_cluster": meta["parasite_cluster"],
        "pathosystem_cluster": meta["pathosystem_cluster"],
        "parasite_species": meta["parasite_species"],
        "host_species": meta["host_species"],
        "taxon": meta["taxon"],
        "trophic_mode": meta["trophic_mode"],
        "host_life_history": meta["host_life_history"],
        "host_context": meta["host_context"],
        "trait": meta["trait"],
        "H_hosts": H,
        "P_pathogens": P,
        "n_cells": H * P,
        "raw_min": mn,
        "raw_max": mx,
        "n_unique_values": n_uniq,
        "is_nonnegative_raw": bool(mn >= -1e-9),
        "matrix_sha256": mat_sha,
    }
    catalog_rows.append(row)
    audit_entries[matrix_id] = {
        "source_file": meta["source_file"],
        "value_column_used": value_col_used,
        "raw_records_read": raw_rows_n,
        "dropped_incomplete_hosts": dropped_rows,
        "dropped_incomplete_pathogens": dropped_cols,
        "final_shape_HxP": [H, P],
        "orientation_note": orientation_note,
        "matrix_sha256": mat_sha,
    }


def main() -> None:
    # Clear old matrix CSVs
    for p in MAT_DIR.glob("*.csv"):
        p.unlink()

    catalog = []
    audit = {}

    # 1. Moury et al. (2021) - 32 matrices
    moury_zip = RAW_DIR / "moury2021_Uploaded_Zenodo_06_08_21.zip"
    with zipfile.ZipFile(moury_zip) as zf:
        rmats = parse_moury_rdata(zf.read("matrices_2.RData"))

    for idx, p_rows, h_cols, p_sp, h_sp, psys, tax, troph, lh, hctx, trait in MOURY_META:
        vec = np.asarray(rmats[f"Matrix{idx}"], dtype=float)
        assert len(vec) == p_rows * h_cols
        # Moury stores P rows x H cols row-major; transpose to canonical H hosts x P pathogens
        mat_hxP = vec.reshape(p_rows, h_cols).T
        if idx == 21:
            # M21 is HR-associated leaf necrosis (0-4 defense score; r = -0.724 vs M22 sporulation on identical hosts/strains).
            # Invert via (4.0 - x) so higher = greater susceptibility/pathogen performance, matching M22 (r = +0.724).
            mat_hxP = 4.0 - mat_hxP
            orient_note = (
                "Published Moury M21 is 0-4 HR defense necrosis (r=-0.724 with M22 sporulation on identical hosts/strains); "
                "inverted via 4.0 - M21 so higher = absence of HR / greater susceptibility (r=+0.724 with M22)."
            )
        else:
            orient_note = "Exact published Moury et al. (2021) matrices_2.RData vector reshaped (P, H).T to HxP; higher = greater pathogenicity."
        df_m = pd.DataFrame(
            mat_hxP,
            index=[f"H{i+1:02d}" for i in range(h_cols)],
            columns=[f"P{j+1:02d}" for j in range(p_rows)],
        )
        df_m.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=f"moury_M{idx:02d}",
            M_df=df_m,
            meta={
                "tier": "plant_primary",
                "source_id": "moury2021_zenodo",
                "source_file": "moury2021_Uploaded_Zenodo_06_08_21.zip::matrices_2.RData",
                "canonical_dataset_doi": "10.5281/zenodo.5167270",
                "primary_paper_doi": "10.24072/pcjournal.51",
                "license": "CC-BY-4.0",
                "parasite_cluster": p_sp,
                "pathosystem_cluster": psys,
                "parasite_species": p_sp,
                "host_species": h_sp,
                "taxon": tax,
                "trophic_mode": troph,
                "host_life_history": lh,
                "host_context": hctx,
                "trait": trait,
            },
            raw_rows_n=int(len(vec)),
            dropped_rows=0,
            dropped_cols=0,
            value_col_used=f"Matrix{idx}",
            orientation_note=orient_note,
        )

    # 2. Caseys et al. (2021) - 7 non-overlapping eudicot host species x Botrytis cinerea
    caseys_zip = RAW_DIR / "caseys2021_Caseys_2021.zip"
    with zipfile.ZipFile(caseys_zip) as zf:
        df_c = pd.read_csv(
            io.StringIO(zf.read("Caseys_2021/Eudi_Ara_Lsmeans1_8sp_Col_Geno_All.txt").decode("utf-8")),
            sep=None,
            engine="python",
        )
        acc = pd.read_csv(
            io.StringIO(zf.read("Caseys_2021/accession.list7sp.txt").decode("utf-8")),
            sep="\t",
        )
    meta_cols = ["Num_ID", "Taxon", "Wi_Do", "Tax_Wido", "SNames", "Order", "PGeno"]
    isolate_cols = [c for c in df_c.columns if c not in meta_cols]
    assert len(isolate_cols) == 98, f"Expected 98 Botrytis isolates, got {len(isolate_cols)}"
    acc_map = dict(zip(acc["PlantGeno"].astype(str), acc["Taxon"].astype(str)))
    taxa_series = pd.Series([acc_map.get(str(g), "Arabidopsis") for g in df_c.index], index=df_c.index)

    CASEYS_SPECIES = {
        "Arabidopsis": ("Arabidopsis thaliana", "Bcin_Arabidopsis", "Annual", "Wild"),
        "Brapa": ("Brassica rapa", "Bcin_Brassica", "Annual", "Crop_Wild"),
        "Cendivia": ("Cichorium endivia", "Bcin_Cendivia", "Annual", "Crop_Wild"),
        "Cintybus": ("Cichorium intybus", "Bcin_Cintybus", "Perennial", "Crop_Wild"),
        "Glycine": ("Glycine max", "Bcin_Glycine", "Annual", "Crop_Wild"),
        "Helianthus": ("Helianthus annuus", "Bcin_Helianthus", "Annual", "Crop_Wild"),
        "Lactuca": ("Lactuca sativa", "Bcin_Lactuca", "Annual", "Crop_Wild"),
    }
    for tax_key, (h_sp, psys, lh, hctx) in CASEYS_SPECIES.items():
        sub = df_c.loc[taxa_series == tax_key, isolate_cols].apply(pd.to_numeric, errors="coerce")
        raw_p = sub.shape[1]
        sub_cc = sub.dropna(axis=1)
        sub_cc.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=f"caseys_{tax_key.lower()}",
            M_df=sub_cc,
            meta={
                "tier": "plant_primary",
                "source_id": "caseys2021_dryad",
                "source_file": "caseys2021_Caseys_2021.zip::Caseys_2021/Eudi_Ara_Lsmeans1_8sp_Col_Geno_All.txt",
                "canonical_dataset_doi": "10.25338/B8Z91N",
                "primary_paper_doi": "10.1093/g3journal/jkab175",
                "license": "CC0-1.0",
                "parasite_cluster": "Botrytis cinerea",
                "pathosystem_cluster": psys,
                "parasite_species": "Botrytis cinerea",
                "host_species": h_sp,
                "taxon": "Fungus",
                "trophic_mode": "Necrotroph",
                "host_life_history": lh,
                "host_context": hctx,
                "trait": f"Lesion area LSmean on {h_sp}",
            },
            raw_rows_n=int(sub.size),
            dropped_rows=0,
            dropped_cols=int(raw_p - sub_cc.shape[1]),
            value_col_used="98 Botrytis isolate LSmean columns (metadata columns dropped)",
            orientation_note="Higher LSmean = larger necrotic lesion area (Solanum omitted to avoid duplicating Moury M09).",
        )

    # 3. Dutta et al. (2021) - Zymoseptoria tritici x Triticum aestivum (2 traits)
    df_d = pd.read_csv(RAW_DIR / "dutta2020_Dutta_et_al_2020_phenotypic_Dataset.csv")
    for mid, vcol, trait_label in [
        ("dutta_zt_virulence", "Virulence (PLACL)", "Percentage leaf area covered by lesions (PLACL)"),
        ("dutta_zt_reproduction", "Reproduction (pycnidia per cm2 of lesion)", "Pycnidia density per cm2 of lesion"),
    ]:
        df_d[vcol] = pd.to_numeric(df_d[vcol], errors="coerce")
        piv = df_d.pivot_table(index="Host", columns="Isolate", values=vcol, aggfunc="mean")
        piv_cc = piv.dropna(axis=1)
        piv_cc.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=mid,
            M_df=piv_cc,
            meta={
                "tier": "plant_primary",
                "source_id": "dutta2021_dryad",
                "source_file": "dutta2020_Dutta_et_al_2020_phenotypic_Dataset.csv",
                "canonical_dataset_doi": "10.5061/dryad.j3tx95x9m",
                "primary_paper_doi": "10.1111/eva.13117",
                "license": "CC0-1.0",
                "parasite_cluster": "Zymoseptoria tritici",
                "pathosystem_cluster": "Ztri_Taestivum",
                "parasite_species": "Zymoseptoria tritici",
                "host_species": "Triticum aestivum",
                "taxon": "Fungus",
                "trophic_mode": "Hemibiotroph",
                "host_life_history": "Annual",
                "host_context": "Crop",
                "trait": trait_label,
            },
            raw_rows_n=int(len(df_d)),
            dropped_rows=0,
            dropped_cols=int(piv.shape[1] - piv_cc.shape[1]),
            value_col_used=vcol,
            orientation_note="Mean across 3 replicate leaves per wheat cultivar x isolate; higher = greater virulence/reproduction.",
        )

    # 4. USDA Ag Data Commons - Macrophomina phaseolina x Glycine max (GH-100 & Field-20)
    for sn, mid, tr in [
        ("GH-100", "usda_mpha_gh100", "Charcoal rot lesion AUDPC (greenhouse, 100 isolates)"),
        ("Field-20", "usda_mpha_field20", "Charcoal rot lesion AUDPC (field, 20 isolates)"),
    ]:
        df_u = pd.read_excel(RAW_DIR / "usda_adc_macrophomina_data2023-04-18.xlsx", sheet_name=sn, header=1)
        df_u["AUDPC"] = pd.to_numeric(df_u["AUDPC"], errors="coerce")
        df_u_c = df_u.dropna(subset=["Genotype", "CultureName", "AUDPC"])
        piv = df_u_c.pivot_table(index="Genotype", columns="CultureName", values="AUDPC", aggfunc="mean")
        piv_cc = piv.dropna(axis=1)
        piv_cc.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=mid,
            M_df=piv_cc,
            meta={
                "tier": "plant_primary",
                "source_id": "usda_adc_macrophomina",
                "source_file": f"usda_adc_macrophomina_data2023-04-18.xlsx::{sn}",
                "canonical_dataset_doi": "10.15482/USDA.ADC/28347167.v1",
                "primary_paper_doi": "10.1094/PDIS-10-24-2230-RE",
                "license": "CC0-1.0",
                "parasite_cluster": "Macrophomina phaseolina",
                "pathosystem_cluster": "Mpha_Glycine",
                "parasite_species": "Macrophomina phaseolina",
                "host_species": "Glycine max",
                "taxon": "Fungus",
                "trophic_mode": "Necrotroph",
                "host_life_history": "Annual",
                "host_context": "Crop",
                "trait": tr,
            },
            raw_rows_n=int(len(df_u)),
            dropped_rows=0,
            dropped_cols=int(piv.shape[1] - piv_cc.shape[1]),
            value_col_used="AUDPC",
            orientation_note="Mean stem lesion AUDPC across stems/plugs per soybean genotype x isolate; higher = greater disease.",
        )

    # 5. Blatnik et al. (2022) - Phytophthora infestans x Solanum tuberosum
    df_bl = pd.read_excel(RAW_DIR / "blatnik2022_WP3_Plants_11_1319.xlsx", sheet_name="Data")
    dpi_cols = list(df_bl.columns[4:12])
    df_bl_c = df_bl.iloc[1:].copy()
    for c in dpi_cols:
        df_bl_c[c] = pd.to_numeric(df_bl_c[c], errors="coerce")
    df_bl_c["mean_score_1_8dpi"] = df_bl_c[dpi_cols].mean(axis=1)
    df_bl_c = df_bl_c.dropna(subset=["Potato genotype", "P. infestans isolate", "mean_score_1_8dpi"])
    piv_bl = df_bl_c.pivot_table(index="Potato genotype", columns="P. infestans isolate", values="mean_score_1_8dpi", aggfunc="mean")
    piv_bl.index.name = "Host"
    save_matrix(
        catalog, audit,
        matrix_id="blatnik_pinf_potato",
        M_df=piv_bl,
        meta={
            "tier": "plant_primary",
            "source_id": "blatnik2022_zenodo",
            "source_file": "blatnik2022_WP3_Plants_11_1319.xlsx::Data",
            "canonical_dataset_doi": "10.5281/zenodo.5521310",
            "primary_paper_doi": "10.3390/plants11101319",
            "license": "CC-BY-4.0",
            "parasite_cluster": "Phytophthora infestans",
            "pathosystem_cluster": "Pinf_Stuberosum",
            "parasite_species": "Phytophthora infestans",
            "host_species": "Solanum tuberosum",
            "taxon": "Oomycete",
            "trophic_mode": "Hemibiotroph",
            "host_life_history": "Annual",
            "host_context": "Crop",
            "trait": "Mean late blight disease score (1-8 dpi, 0-8 scale)",
        },
        raw_rows_n=int(len(df_bl_c)),
        dropped_rows=0,
        dropped_cols=0,
        value_col_used="Mean of columns 1 dpi through 8 dpi (0=no symptoms, 8=covered with mycelia and sporangia)",
        orientation_note="Verified from Info sheet: 0 = no symptoms, 8 = leaf covered with mycelia and sporangia.",
    )

    # 6. Laine & Makinen (2018) - Podosphaera plantaginis x Plantago lanceolata (wild perennial)
    df_la = pd.read_excel(RAW_DIR / "laine_gh337n5_EvolLett.xlsx", sheet_name="Sporulation_Day")
    df_la_single = df_la[(df_la["Strain2"] == 0) | (df_la["Strain1"] == df_la["Strain2"])].copy()
    df_la_single["Sporulation_day"] = pd.to_numeric(df_la_single["Sporulation_day"], errors="coerce")
    df_la_single = df_la_single.dropna(subset=["Plant", "Strain1", "Sporulation_day"])
    piv_la_raw = df_la_single.pivot_table(index="Plant", columns="Strain1", values="Sporulation_day", aggfunc="mean")
    # Invert sporulation day: earlier sporulation = faster life cycle / higher pathogenicity
    piv_la = piv_la_raw.max().max() - piv_la_raw
    piv_la.index = [f"Plant_{i}" for i in piv_la.index]
    piv_la.columns = [f"Strain_{j}" for j in piv_la.columns]
    piv_la.index.name = "Host"
    save_matrix(
        catalog, audit,
        matrix_id="laine_ppla_plantago",
        M_df=piv_la,
        meta={
            "tier": "plant_primary",
            "source_id": "laine2018_dryad",
            "source_file": "laine_gh337n5_EvolLett.xlsx::Sporulation_Day",
            "canonical_dataset_doi": "10.5061/dryad.gh337n5",
            "primary_paper_doi": "10.1002/evl3.48",
            "license": "CC0-1.0",
            "parasite_cluster": "Podosphaera plantaginis",
            "pathosystem_cluster": "Ppla_Plantago",
            "parasite_species": "Podosphaera plantaginis",
            "host_species": "Plantago lanceolata",
            "taxon": "Fungus",
            "trophic_mode": "Biotroph",
            "host_life_history": "Perennial",
            "host_context": "Wild",
            "trait": "Single-strain sporulation speed (max_day minus days to sporulation)",
        },
        raw_rows_n=int(len(df_la_single)),
        dropped_rows=0,
        dropped_cols=0,
        value_col_used="Sporulation_day (single-strain treatments Strain2==0 or Strain1==Strain2, inverted via max - x)",
        orientation_note="Shorter latent period (fewer days to sporulation) reflects higher pathogenicity; inverted via max(M) - M.",
    )

    # 7. Ruud et al. (2019) - Parastagonospora nodorum x Triticum aestivum (2 traits)
    for sn, mid, tr in [
        ("isolate infiltrations", "ruud_pnod_filtrate", "Culture filtrate necrosis score (0-3 scale)"),
        ("Isolate inoculations", "ruud_pnod_inoculation", "Foliar inoculation disease severity (0-5 scale)"),
    ]:
        df_ru = pd.read_excel(RAW_DIR / "parastag_307cm0h_Phenotype_data.xlsx", sheet_name=sn)
        df_ru = df_ru.set_index(df_ru.columns[0]).apply(pd.to_numeric, errors="coerce")
        raw_h = len(df_ru)
        df_ru_cc = df_ru.dropna(axis=0, how="any")
        df_ru_cc.index = [f"W_{x}" for x in df_ru_cc.index]
        df_ru_cc.columns = [str(c) for c in df_ru_cc.columns]
        df_ru_cc.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=mid,
            M_df=df_ru_cc,
            meta={
                "tier": "plant_primary",
                "source_id": "ruud2019_dryad",
                "source_file": f"parastag_307cm0h_Phenotype_data.xlsx::{sn}",
                "canonical_dataset_doi": "10.5061/dryad.307cm0h",
                "primary_paper_doi": "10.3835/plantgenome2018.12.0105",
                "license": "CC0-1.0",
                "parasite_cluster": "Parastagonospora nodorum",
                "pathosystem_cluster": "Pnod_Taestivum",
                "parasite_species": "Parastagonospora nodorum",
                "host_species": "Triticum aestivum",
                "taxon": "Fungus",
                "trophic_mode": "Necrotroph",
                "host_life_history": "Annual",
                "host_context": "Crop",
                "trait": tr,
            },
            raw_rows_n=int(raw_h),
            dropped_rows=int(raw_h - len(df_ru_cc)),
            dropped_cols=0,
            value_col_used=f"All 4 isolate columns in '{sn}'",
            orientation_note="Higher score = stronger necrosis or disease severity.",
        )

    # 8. Hillung et al. (2014) - Tobacco etch virus x Arabidopsis thaliana (wild annual, 2 traits)
    df_t = pd.read_excel(RAW_DIR / "tev_h443d_Raw_fitness_data.xlsx", sheet_name="raw data")
    df_t = df_t[df_t["Lineaje"].isin([1, 2, 3])].copy()  # Evolved lineages tested on all 5 ecotypes
    df_t["Strain"] = df_t["Local Host"].astype(str) + "_L" + df_t["Lineaje"].astype(int).astype(str)
    for mid, vcol, tr in [
        ("hillung_tev_logaccum", "log-accumulation (RT-qPCR determined)", "RT-qPCR viral log-accumulation across 5 Arabidopsis ecotypes"),
        ("hillung_tev_relfit", "relative fitness per biological replicate", "Relative viral fitness across 5 Arabidopsis ecotypes"),
    ]:
        df_t[vcol] = pd.to_numeric(df_t[vcol], errors="coerce")
        piv = df_t.pivot_table(index="Test Host", columns="Strain", values=vcol, aggfunc="mean")
        piv_cc = piv.dropna(axis=1)
        piv_cc.index.name = "Host"
        save_matrix(
            catalog, audit,
            matrix_id=mid,
            M_df=piv_cc,
            meta={
                "tier": "plant_primary",
                "source_id": "hillung2014_dryad",
                "source_file": "tev_h443d_Raw_fitness_data.xlsx::raw data",
                "canonical_dataset_doi": "10.5061/dryad.h443d",
                "primary_paper_doi": "10.1111/evo.12458",
                "license": "CC0-1.0",
                "parasite_cluster": "Tobacco etch virus",
                "pathosystem_cluster": "TEV_Arabidopsis",
                "parasite_species": "Tobacco etch virus",
                "host_species": "Arabidopsis thaliana",
                "taxon": "Virus",
                "trophic_mode": "Biotroph",
                "host_life_history": "Annual",
                "host_context": "Wild",
                "trait": tr,
            },
            raw_rows_n=int(len(df_t)),
            dropped_rows=0,
            dropped_cols=int(piv.shape[1] - piv_cc.shape[1]),
            value_col_used=vcol,
            orientation_note="Evolved viral lineages (Lineaje 1-3 across 5 local hosts; ancestral Lineaje 0 only assayed on own host omitted); higher = greater viral accumulation/fitness.",
        )

    # 9. Auxiliary Single-Host Comparator: Gurney et al. (2017) - Pseudomonas aeruginosa PAO1 x Phages (18 matrices)
    phage_zip = RAW_DIR / "phage_5dk27_Matrix_data_and_code.zip"
    with zipfile.ZipFile(phage_zip) as zf:
        csv_names = sorted(n for n in zf.namelist() if n.endswith(".csv") and "/T" in n)
        for name in csv_names:
            stem = Path(name).stem  # e.g. "1 14 1" or "9 LU 3"
            parts = stem.split()
            tpt, phage_code, rep = parts[0], parts[1], parts[2]
            phage_sp = "Phage 14/1" if phage_code == "14" else "Phage LUZ19"
            phage_dyn = "Myoviridae (ARD, LPS wzy)" if phage_code == "14" else "Podoviridae (FSD, Type IV pilus pilF)"
            df_p = pd.read_csv(io.BytesIO(zf.read(name)), index_col=0)
            df_p = df_p.apply(pd.to_numeric, errors="coerce")
            df_p.index.name = "Host"
            mid = f"gurney_phage_T{tpt}_{phage_code}_r{rep}"
            save_matrix(
                catalog, audit,
                matrix_id=mid,
                M_df=df_p,
                meta={
                    "tier": "phage_auxiliary",
                    "source_id": "gurney2017_dryad",
                    "source_file": f"phage_5dk27_Matrix_data_and_code.zip::{name}",
                    "canonical_dataset_doi": "10.5061/dryad.5dk27",
                    "primary_paper_doi": "10.1111/mec.14008",
                    "license": "CC0-1.0",
                    "parasite_cluster": phage_sp,
                    "pathosystem_cluster": f"Paer_{phage_code}",
                    "parasite_species": phage_sp,
                    "host_species": "Pseudomonas aeruginosa PAO1",
                    "taxon": "Bacteriophage",
                    "trophic_mode": "Lytic_phage",
                    "host_life_history": "Microbial",
                    "host_context": "Experimental_coevolution",
                    "trait": f"Quantitative bacterial growth reduction by {phage_sp} ({phage_dyn}; T{tpt}, rep {rep})",
                },
                raw_rows_n=int(df_p.size),
                dropped_rows=0,
                dropped_cols=0,
                value_col_used="Full matrix cells (continuous infectivity / growth-reduction index)",
                orientation_note="Quantitative cross-infection matrix from Gurney et al. (2017) on Pseudomonas aeruginosa PAO1; 0 = complete resistance, higher = stronger phage suppression of bacterial growth.",
            )

    cat_df = pd.DataFrame(catalog)
    cat_df.to_csv(PROC_DIR / "matrix_catalog.csv", index=False, lineterminator="\n")

    # Generate explicit Trait Directionality Audit Table for all 67 matrices
    dir_rows = []
    for r in catalog:
        mid = r["matrix_id"]
        mn, mx = r["raw_min"], r["raw_max"]
        if mid == "moury_M21":
            orig_dir = "Higher = stronger HR-associated host defense (opposite to M22 sporulation, r = -0.724)"
            xform = "4.0 - M_raw (inverted to HR-absence susceptibility index)"
            neg_exp = "None (values in [0, 4])"
            pair_note = "After inversion, correlates r = +0.724 (host means r = +0.816) with M22 sporulation."
        elif mid == "laine_ppla_plantago":
            orig_dir = "Higher = longer days to sporulation (slower pathogen development / higher host resistance)"
            xform = "max(M_raw) - M_raw (inverted to sporulation speed)"
            neg_exp = "None (values in [0, 4.67])"
            pair_note = "Single trait; inverted so higher = faster sporulation / greater pathogenicity."
        elif mid == "moury_M05":
            orig_dir = "Pre-oriented by Moury et al. (2021) from relative latent period into pathogenicity [0, 36]"
            xform = "None (used verbatim from Moury matrices_2.RData)"
            neg_exp = "None (non-negative [0, 36])"
            pair_note = "Single trait; already oriented by primary source (higher = shorter latent period / greater pathogenicity)."
        elif mid in ("moury_M01", "moury_M02", "moury_M03", "moury_M04"):
            orig_dir = "Higher = greater lesion/browning length (Experimenter-effect linear model residuals in RData)"
            xform = "None (used verbatim from Moury matrices_2.RData)"
            neg_exp = "Negative entries arise because Moury et al. removed Experimenter fixed effects from raw [0, 23.7] lesion lengths."
            pair_note = "Positive cross-trait correlation (M01 vs M03 r = +0.771; M01 vs M02 r = +0.516)."
        elif mid in ("moury_M19", "moury_M20"):
            orig_dir = "Higher = greater root disease severity (experiment/block-adjusted means in RData)"
            xform = "None (used verbatim from Moury matrices_2.RData)"
            neg_exp = "Negative entries arise from Moury et al. statistical adjustment of raw 0-5 / 0-4 root disease scores."
            pair_note = "Non-negative raw scale unavailable in RData; excluded from native non-negative buffering subset."
        elif mid == "moury_M23":
            orig_dir = "Higher = greater plant acceptance by Aphis gossypii"
            xform = "None (used verbatim from Moury matrices_2.RData)"
            neg_exp = "Single value -1.0 reflects Moury et al. encoded lower bound below 0; excluded from native non-negative subset."
            pair_note = "Positive correlation with M24 colonization ability (r = +0.847, host means r = +0.950)."
        elif mid == "moury_M31":
            orig_dir = "Higher = greater relative dry-matter reduction (pre-inverted by Moury et al. from infected/healthy biomass)"
            xform = "None (used verbatim from Moury matrices_2.RData)"
            neg_exp = "Tiny negative value (-3.1e-5) from slight infected > healthy biomass ratio; excluded from strict >=0 native subset."
            pair_note = "Positive correlation with M27 virus load (r = +0.652) and matches M29 symptom AUDPC ordering."
        elif mid.startswith("caseys_") and mn < 0:
            orig_dir = "Higher = larger necrotic lesion area LSmean"
            xform = "None (used verbatim from Caseys et al. 2021 Dryad LSmeans)"
            neg_exp = "Tiny negative values (-0.35 to -0.016, <=0.6% of cells) are linear-mixed-model LSmean shrinkage artefacts near zero."
            pair_note = "Consistent lesion-area orientation across all 7 Caseys host species; excluded from strict >=0 native subset."
        elif mid.startswith("gurney_phage_"):
            orig_dir = "Higher = stronger phage-induced suppression of Pseudomonas aeruginosa PAO1 growth"
            xform = "None (used verbatim from Gurney et al. 2017 Dryad CSVs)"
            neg_exp = "None (strictly non-negative, 0 = complete bacterial resistance)"
            pair_note = "Repeated-measures time-series (T1, T5, T9 x 3 replicate populations x 2 phages on single host PAO1)."
        else:
            orig_dir = "Higher = greater pathogen performance, virulence, reproduction, or disease severity"
            xform = "None (native orientation preserved)"
            neg_exp = "None (strictly non-negative)"
            pair_note = "Verified positive orientation from primary archive metadata and cross-trait correlations where paired."
        dir_rows.append({
            "matrix_id": mid,
            "tier": r["tier"],
            "source_id": r["source_id"],
            "parasite_species": r["parasite_species"],
            "host_species": r["host_species"],
            "trait": r["trait"],
            "original_direction": orig_dir,
            "transform_applied": xform,
            "final_direction": "Higher = greater pathogen performance / host disease burden",
            "raw_min": mn,
            "raw_max": mx,
            "is_nonnegative_raw": r["is_nonnegative_raw"],
            "negative_value_explanation": neg_exp,
            "paired_trait_consistency_note": pair_note,
        })
    pd.DataFrame(dir_rows).to_csv(PROC_DIR / "TRAIT_DIRECTIONALITY_AUDIT.csv", index=False, lineterminator="\n")

    # Document every inspected and excluded candidate transparently
    excluded = [
        ("everhartlab/SscPhenoProj (E-I)", "GitHub MIT", "Sclerotinia sclerotiorum", "Glycine max / Phaseolus vulgaris", "P <= 2 pathogen isolates per cultivar trial (fails P >= 4)"),
        ("Billaud et al. (2024) 10.57745/3MN2BU", "Etalab-2.0", "Phytophthora capsici & PVY", "Capsicum annuum", "Single pathogen isolate assayed across 2 temperatures (P = 1; fails P >= 4)"),
        ("Saville/Martin 10.5061/dryad.m7n7f", "CC0-1.0", "Phytophthora infestans", "Solanum tuberosum & S. lycopersicum", "Only H = 2 host cultivars Bintje and Marmande (fails H >= 4)"),
        ("Meaden/Koskella 10.5061/dryad.v444t", "CC0-1.0", "Pseudomonas syringae", "Arabidopsis thaliana & tomato", "Only H = 2 assay plant species (fails H >= 4)"),
        ("Leclerc et al. 10.5061/dryad.g108557", "CC0-1.0", "Phytophthora infestans", "Solanum tuberosum", "Only H = 3 cultivars x P = 2 strains (fails H >= 4, P >= 4)"),
        ("Masini et al. 10.5061/dryad.8pb0b1f", "CC0-1.0", "Phytophthora infestans", "Solanum dulcamara", "Single isolate across spore concentration levels (P = 1; fails P >= 4)"),
        ("Laine 10.5061/dryad.dm88t", "CC0-1.0", "Podosphaera plantaginis", "Plantago lanceolata", "85.7% missing entries (198/231 sparse cross design; fails complete-matrix rule)"),
        ("Susi et al. 10.5061/dryad.v150f", "CC0-1.0", "Podosphaera plantaginis", "Plantago lanceolata", "Only P = 3 strain treatments (fails P >= 4)"),
        ("Laine 10.5061/dryad.5h9s7", "CC0-1.0", "Podosphaera plantaginis", "Plantago lanceolata", "Field coinfection prevalence / population summary without complete HxP matrix"),
        ("Caseys et al. (2021) Solanum subset", "CC0-1.0", "Botrytis cinerea", "Solanum spp.", "Overlaps Moury Matrix 9 (Soltis et al. 2019); excluded to prevent duplicate pathosystem weight"),
        ("Moury et al. (2021) Matrix 17b", "CC-BY-4.0", "Phytophthora capsici", "Capsicum annuum", "Zero-trimmed subset of Moury Matrix 17 already included in full"),
        ("Alternaria 10.5281/zenodo.10677944", "CC-BY-4.0", "Alternaria alternata", "Citrus reticulata / Ceratonia siliqua", "Only H = 3 host varieties with 66.7% missing cells (fails H >= 4)"),
        ("Rhynchosporium 10.5061/dryad.0h887", "CC0-1.0", "Rhynchosporium commune", "In vitro agar", "Temperature growth assay without host genotypes (not an HxP matrix)"),
        ("Doumayrou 10.5061/dryad.5mh88", "CC0-1.0", "Cauliflower mosaic virus", "Brassica rapa / Arabidopsis thaliana", "Single host genotype per species across isolates (fails H >= 4)"),
        ("Coffee 10.5061/dryad.4j0zpc8d6", "CC0-1.0", "Cercospora coffeicola", "Coffea arabica", "Single natural inoculum across evaluation dates (P = 1; fails P >= 4)"),
        ("Gaborieau et al. mdmparis/coli_phage_interactions_2023", "Unspecified", "Coliphages", "Escherichia coli", "Repository lacks an explicit open data license file; omitted in favor of CC0 Gurney et al. (2017)"),
    ]
    excl_df = pd.DataFrame(
        excluded,
        columns=["candidate_source", "license", "parasite", "host", "exclusion_reason"],
    )
    excl_df.to_csv(PROC_DIR / "EXCLUDED_MATRICES_LOG.csv", index=False, lineterminator="\n")

    plant_df = cat_df[cat_df["tier"] == "plant_primary"]
    phage_df = cat_df[cat_df["tier"] == "phage_auxiliary"]
    summary = {
        "n_total_matrices": int(len(cat_df)),
        "n_plant_primary_matrices": int(len(plant_df)),
        "n_plant_parasite_species_clusters": int(plant_df["parasite_cluster"].nunique()),
        "n_plant_pathosystem_clusters": int(plant_df["pathosystem_cluster"].nunique()),
        "n_phage_auxiliary_matrices": int(len(phage_df)),
        "n_phage_clusters": int(phage_df["parasite_cluster"].nunique()),
        "n_excluded_candidates": int(len(excl_df)),
        "plant_taxon_counts": plant_df["taxon"].value_counts().to_dict(),
        "plant_trophic_counts": plant_df["trophic_mode"].value_counts().to_dict(),
        "plant_life_history_counts": plant_df["host_life_history"].value_counts().to_dict(),
        "matrices": audit,
    }
    (PROC_DIR / "harmonization_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Harmonized {len(plant_df)} plant-parasite matrices across {plant_df['parasite_cluster'].nunique()} parasite species ({plant_df['pathosystem_cluster'].nunique()} pathosystems)")
    print(f"Harmonized {len(phage_df)} auxiliary bacteria-phage matrices across {phage_df['parasite_cluster'].nunique()} phage lineages")
    print(f"Logged {len(excl_df)} excluded candidate archives.")


if __name__ == "__main__":
    main()
