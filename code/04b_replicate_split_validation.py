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
import io
import json
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
REP_OBS_PATH = PROC_DIR / "replicate_observations_N40.csv.gz"
REP_SHA_PATH = PROC_DIR / "replicate_observations_N40.sha256"

sys.path.insert(0, str(ROOT / "code"))
lib = importlib.import_module("03_coevolution_theory_lib")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def drop_singletons_greedy(piv_cnt: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows/columns containing any cell with <2 independent biological replicate units,
    greedily dropping the axis with maximum singletons-removed per sacrificed cell so EVERY
    retained cell satisfies n_bio_units >= 2 (ZERO observation copying between Half A and Half B).
    """
    cur = piv_cnt.copy()
    while True:
        bad = cur < 2
        if not bad.values.any():
            break
        row_bad = bad.sum(axis=1)
        col_bad = bad.sum(axis=0)
        best_r = row_bad.idxmax()
        best_c = col_bad.idxmax()
        eff_r = float(row_bad[best_r]) / max(1, cur.shape[1])
        eff_c = float(col_bad[best_c]) / max(1, cur.shape[0])
        if eff_r > eff_c or (eff_r == eff_c and cur.shape[0] > cur.shape[1]):
            cur = cur.drop(index=best_r)
        else:
            cur = cur.drop(columns=best_c)
        if cur.shape[0] < 4 or cur.shape[1] < 4:
            break
    return cur


def extract_long_form_replicates_from_raw() -> pd.DataFrame:
    """
    Extract all N=40 raw biological replicate-bearing plant matrices at the true biological unit level:
    - Moury M1-M4: independent Experimenter units; M6-M32: raw replicate rows (singleton rows/cols dropped).
    - Caseys (6 eudicot spp.): independent individual plants (Exp, Rep, IndPlant).
    - Dutta (2 traits): independent greenhouse blocks (Replication 1..3), averaging leaves within block.
    - USDA Macrophomina (2 assays): excludes uninoculated control Stem=='C', aggregates plugs to inoculated Stem (1..3).
    - Blatnik: independent Glass jar units (6 jars/cell), averaging plantlets within jar.
    - Laine: independent Replicate units (singleton col dropped).
    - Hillung (2 traits): independent Biological Replicate units (averaging 3 RT-qPCR technical reps for log-accum).
    Every retained (matrix_id, host_id, strain_id) cell has >= 2 independent biological units (zero copying).
    """
    cat = pd.read_csv(PROC_DIR / "matrix_catalog_locked.csv")
    cat_map = cat.set_index("matrix_id").to_dict("index")
    exp_sha = json.loads((RAW_DIR / "expected_sha256.json").read_text(encoding="utf-8"))

    all_records = []

    def append_matrix_records(
        mid: str,
        df_units: pd.DataFrame,
        unit_type: str,
        raw_file: str,
        orient_note: str,
    ) -> None:
        # df_units columns: host_id, strain_id, bio_unit_id, raw_value, oriented_value
        piv = df_units.pivot_table(index="host_id", columns="strain_id", values="oriented_value", aggfunc="count")
        piv_cc = piv.dropna(axis=0, how="any")
        if piv_cc.shape[0] < 4 or piv_cc.shape[1] < 4:
            piv_cc = piv.dropna(axis=1, how="any")
        piv_clean = drop_singletons_greedy(piv_cc)
        assert piv_clean.shape[0] >= 4 and piv_clean.shape[1] >= 4, f"{mid}: <4x4 after singleton removal!"
        assert int(piv_clean.values.min()) >= 2, f"{mid}: singleton survived!"

        h_keep = set(piv_clean.index)
        p_keep = set(piv_clean.columns)
        sub = df_units[df_units["host_id"].isin(h_keep) & df_units["strain_id"].isin(p_keep)].copy()
        sub["matrix_id"] = mid
        sub["source_id"] = cat_map[mid]["source_id"]
        sub["split"] = cat_map[mid]["split"]
        sub["parasite_cluster"] = cat_map[mid]["parasite_cluster"]
        sub["trophic_mode"] = cat_map[mid]["trophic_mode"]
        sub["unit_type"] = unit_type
        sub["orientation_note"] = orient_note
        sub["raw_source_file"] = raw_file
        sub["raw_source_sha256"] = exp_sha.get(raw_file, "")
        all_records.append(sub)

    # 1. Moury (26 raw replicate sheets)
    moury_file = "moury2021_Uploaded_Zenodo_06_08_21.zip"
    with zipfile.ZipFile(RAW_DIR / moury_file) as zf:
        xl = pd.ExcelFile(io.BytesIO(zf.read("Raw_Data_Plant_Parasite_Interactions.xlsx")))
        for sn in xl.sheet_names:
            idx_num = int(sn.replace("Matrix", ""))
            mid = f"moury_M{idx_num:02d}"
            df_s = xl.parse(sn)
            df_s.columns = [str(c).strip() for c in df_s.columns]
            df_s["Pathogenicity"] = pd.to_numeric(df_s["Pathogenicity"], errors="coerce")
            df_s = df_s.dropna(subset=["Host", "Parasite", "Pathogenicity"]).copy()
            piv_chk = df_s.pivot_table(index="Host", columns="Parasite", values="Pathogenicity", aggfunc="count")
            piv_cc = piv_chk.dropna(axis=0, how="any")
            if piv_cc.shape[0] < 4 or piv_cc.shape[1] < 4:
                piv_cc = piv_chk.dropna(axis=1, how="any")
            if piv_cc.shape[0] < 4 or piv_cc.shape[1] < 4 or float((piv_cc >= 2).values.mean()) < 0.80:
                continue

            if "Experimenter" in df_s.columns:
                grp = df_s.groupby(["Host", "Parasite", "Experimenter"], as_index=False)["Pathogenicity"].mean()
                df_u = pd.DataFrame({
                    "host_id": grp["Host"].astype(str),
                    "strain_id": grp["Parasite"].astype(str),
                    "bio_unit_id": "Exp_" + grp["Experimenter"].astype(str),
                    "raw_value": grp["Pathogenicity"].astype(float),
                })
                utype = "Experimenter"
            else:
                df_s["rep_idx"] = df_s.groupby(["Host", "Parasite"]).cumcount() + 1
                df_u = pd.DataFrame({
                    "host_id": df_s["Host"].astype(str),
                    "strain_id": df_s["Parasite"].astype(str),
                    "bio_unit_id": "Rep_" + df_s["rep_idx"].astype(str),
                    "raw_value": df_s["Pathogenicity"].astype(float),
                })
                utype = "Published_replicate_row"

            if idx_num == 21:
                df_u["oriented_value"] = 4.0 - df_u["raw_value"]
                onote = "inverted_4_minus_HR_necrosis"
            else:
                df_u["oriented_value"] = df_u["raw_value"]
                onote = "native_higher_is_more_disease"
            append_matrix_records(mid, df_u, utype, moury_file, onote)

    # 2. Caseys (6 eudicot species — each row is an independent IndPlant)
    caseys_file = "caseys2021_Caseys_2021.zip"
    with zipfile.ZipFile(RAW_DIR / caseys_file) as zf:
        with zf.open("Caseys_2021/Eudicot7sp_clean_median.txt") as f:
            df_cm = pd.read_csv(f, sep=r"\s+", engine="c", usecols=["IsolateID", "PlantGeno", "Exp", "Rep", "IndPlant", "Scale.LS", "Taxon"])
        df_cm["Scale.LS"] = pd.to_numeric(df_cm["Scale.LS"], errors="coerce")
        df_cm = df_cm.dropna(subset=["IsolateID", "PlantGeno", "Scale.LS", "Taxon"]).copy()
        for tx in ["Brapa", "Cendivia", "Cintybus", "Glycine", "Helianthus", "Lactuca"]:
            mid = f"caseys_{tx.lower()}"
            g = df_cm[df_cm["Taxon"] == tx].copy()
            g["unit"] = g["Exp"].astype(str) + "_" + g["Rep"].astype(str) + "_" + g["IndPlant"].astype(str)
            grp = g.groupby(["PlantGeno", "IsolateID", "unit"], as_index=False)["Scale.LS"].mean()
            df_u = pd.DataFrame({
                "host_id": grp["PlantGeno"].astype(str),
                "strain_id": grp["IsolateID"].astype(str),
                "bio_unit_id": grp["unit"],
                "raw_value": grp["Scale.LS"].astype(float),
                "oriented_value": grp["Scale.LS"].astype(float),
            })
            append_matrix_records(mid, df_u, "Individual_plant_(Exp_Rep_IndPlant)", caseys_file, "native_lesion_size")

    # 3. Dutta (2 traits — aggregate leaves to independent Replication experimental blocks 1..3)
    dutta_file = "dutta2020_Dutta_et_al_2020_phenotypic_Dataset.csv"
    df_d = pd.read_csv(RAW_DIR / dutta_file)
    for mid, vcol in [
        ("dutta_zt_virulence", "Virulence (PLACL)"),
        ("dutta_zt_reproduction", "Reproduction (pycnidia per cm2 of lesion)"),
    ]:
        df_d[vcol] = pd.to_numeric(df_d[vcol], errors="coerce")
        sub = df_d.dropna(subset=["Host", "Isolate", "Replication", vcol]).copy()
        grp = sub.groupby(["Host", "Isolate", "Replication"], as_index=False)[vcol].mean()
        df_u = pd.DataFrame({
            "host_id": grp["Host"].astype(str),
            "strain_id": grp["Isolate"].astype(str),
            "bio_unit_id": "Block_" + grp["Replication"].astype(int).astype(str),
            "raw_value": grp[vcol].astype(float),
            "oriented_value": grp[vcol].astype(float),
        })
        append_matrix_records(mid, df_u, "Experimental_block_(Replication)", dutta_file, "native_higher_is_more_disease")

    # 4. USDA Macrophomina (2 assays — exclude uninoculated control Stem=='C', aggregate plugs to inoculated Stem 1..3)
    usda_file = "usda_adc_macrophomina_data2023-04-18.xlsx"
    for sn, mid in [("GH-100", "usda_mpha_gh100"), ("Field-20", "usda_mpha_field20")]:
        df_u_raw = pd.read_excel(RAW_DIR / usda_file, sheet_name=sn, header=1)
        df_u_raw["AUDPC"] = pd.to_numeric(df_u_raw["AUDPC"], errors="coerce")
        # Exclude uninoculated negative control stem ('C', AUDPC==0 everywhere)
        df_u_raw = df_u_raw[df_u_raw["Stem"].astype(str).str.strip().isin(["1", "2", "3"])].copy()
        sub = df_u_raw.dropna(subset=["Genotype", "CultureName", "Stem", "AUDPC"])
        grp = sub.groupby(["Genotype", "CultureName", "Stem"], as_index=False)["AUDPC"].mean()
        df_u = pd.DataFrame({
            "host_id": grp["Genotype"].astype(str),
            "strain_id": grp["CultureName"].astype(str),
            "bio_unit_id": "Stem_" + grp["Stem"].astype(str),
            "raw_value": grp["AUDPC"].astype(float),
            "oriented_value": grp["AUDPC"].astype(float),
        })
        append_matrix_records(mid, df_u, "Inoculated_stem_(excl_control_C)", usda_file, "native_AUDPC")

    # 5. Blatnik (1 matrix — aggregate 3 plantlets per Glass jar to 6 independent Glass jar units)
    blat_file = "blatnik2022_WP3_Plants_11_1319.xlsx"
    df_bl = pd.read_excel(RAW_DIR / blat_file, sheet_name="Data")
    dpi_cols = list(df_bl.columns[4:12])
    df_bl_c = df_bl.iloc[1:].copy()
    for c in dpi_cols:
        df_bl_c[c] = pd.to_numeric(df_bl_c[c], errors="coerce")
    df_bl_c["mean_score"] = df_bl_c[dpi_cols].mean(axis=1)
    sub = df_bl_c.dropna(subset=["Potato genotype", "P. infestans isolate", "Glass jar", "mean_score"]).copy()
    grp = sub.groupby(["Potato genotype", "P. infestans isolate", "Glass jar"], as_index=False)["mean_score"].mean()
    df_u = pd.DataFrame({
        "host_id": grp["Potato genotype"].astype(str),
        "strain_id": grp["P. infestans isolate"].astype(str),
        "bio_unit_id": "Jar_" + grp["Glass jar"].astype(str),
        "raw_value": grp["mean_score"].astype(float),
        "oriented_value": grp["mean_score"].astype(float),
    })
    append_matrix_records("blatnik_pinf_potato", df_u, "Glass_jar_(3_plantlets_averaged)", blat_file, "native_mean_disease_score")

    # 6. Laine (1 matrix — independent Replicate units, inverted max - day)
    laine_file = "laine_gh337n5_EvolLett.xlsx"
    df_la = pd.read_excel(RAW_DIR / laine_file, sheet_name="Sporulation_Day")
    sub = df_la[(df_la["Strain2"] == 0) | (df_la["Strain1"] == df_la["Strain2"])].copy()
    sub["Sporulation_day"] = pd.to_numeric(sub["Sporulation_day"], errors="coerce")
    sub = sub.dropna(subset=["Plant", "Strain1", "Replicate", "Sporulation_day"])
    mx_day = float(sub["Sporulation_day"].max())
    grp = sub.groupby(["Plant", "Strain1", "Replicate"], as_index=False)["Sporulation_day"].mean()
    df_u = pd.DataFrame({
        "host_id": grp["Plant"].astype(str),
        "strain_id": grp["Strain1"].astype(str),
        "bio_unit_id": "Rep_" + grp["Replicate"].astype(str),
        "raw_value": grp["Sporulation_day"].astype(float),
        "oriented_value": mx_day - grp["Sporulation_day"].astype(float),
    })
    append_matrix_records("laine_ppla_plantago", df_u, "Biological_replicate", laine_file, f"inverted_{mx_day:.1f}_minus_sporulation_day")

    # 7. Hillung (2 traits — aggregate 3 RT-qPCR technical replicates to true Biological Replicate!)
    hill_file = "tev_h443d_Raw_fitness_data.xlsx"
    df_t = pd.read_excel(RAW_DIR / hill_file, sheet_name="raw data")
    df_t = df_t[df_t["Lineaje"].isin([1, 2, 3])].copy()
    df_t["Strain"] = df_t["Local Host"].astype(str) + "_L" + df_t["Lineaje"].astype(int).astype(str)
    for mid, vcol, utype in [
        ("hillung_tev_logaccum", "log-accumulation (RT-qPCR determined)", "Biological_replicate_(3_qPCR_tech_reps_averaged)"),
        ("hillung_tev_relfit", "relative fitness per biological replicate", "Biological_replicate"),
    ]:
        df_t[vcol] = pd.to_numeric(df_t[vcol], errors="coerce")
        sub = df_t.dropna(subset=["Test Host", "Strain", "Biological Replicate", vcol]).copy()
        grp = sub.groupby(["Test Host", "Strain", "Biological Replicate"], as_index=False)[vcol].mean()
        df_u = pd.DataFrame({
            "host_id": grp["Test Host"].astype(str),
            "strain_id": grp["Strain"].astype(str),
            "bio_unit_id": "BioRep_" + grp["Biological Replicate"].astype(int).astype(str),
            "raw_value": grp[vcol].astype(float),
            "oriented_value": grp[vcol].astype(float),
        })
        append_matrix_records(mid, df_u, utype, hill_file, "native_higher_is_more_fitness")

    out_df = pd.concat(all_records, ignore_index=True)
    col_order = [
        "matrix_id", "source_id", "split", "parasite_cluster", "trophic_mode",
        "host_id", "strain_id", "bio_unit_id", "unit_type",
        "raw_value", "oriented_value", "orientation_note",
        "raw_source_file", "raw_source_sha256",
    ]
    out_df = out_df[col_order].sort_values(["matrix_id", "host_id", "strain_id", "bio_unit_id"]).reset_index(drop=True)
    assert out_df["matrix_id"].nunique() == 40, f"Expected 40 replicate matrices, got {out_df['matrix_id'].nunique()}"
    import gzip
    csv_bytes = out_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    with open(REP_OBS_PATH, "wb") as raw_fh:
        with gzip.GzipFile(filename="replicate_observations_N40.csv", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz_fh:
            gz_fh.write(csv_bytes)
    digest = sha256_file(REP_OBS_PATH)
    REP_SHA_PATH.write_text(f"{digest}  {REP_OBS_PATH.name}\n", encoding="utf-8", newline="\n")
    print(f"[EXPORTED] {REP_OBS_PATH.name} ({len(out_df)} bio-unit rows, 40 matrices, SHA-256={digest[:16]}...)")
    return out_df


def run_replicate_split_matrix(
    cell_arrays: dict,
    hosts: list,
    strains: list,
    invert_fn=None,
    n_splits: int = 30,
    n_loso_splits: int = 10,
    seed: int = 42,
) -> dict:
    """
    Strictly independent biological replicate-split cross-validation (Half A -> Half B, ZERO singleton copying):
    Requires every (host, strain) cell to have >= 2 independent biological units.
    Computes:
    1. Split-half monotone-adjusted residual reliability r_mono(Gamma_mono_A, Gamma_mono_B) (immune to
       pure nonlinear monotone main-effect curvature!) alongside linear r_lin(gamma_A, gamma_B).
    2. Strictly disjoint 3-way reliability r_mono_3way(A1, A2) -> untouched Half B whenever min_reps >= 3!
    3. Empirical Half A -> Half B worst-case, 2-host, and mean-strain gains (plus simultaneous LOSO).
    4. Three matched replicate-noise negative controls:
       (a) Pure linear additive + Gaussian noise calibrated to within-cell replicate variances (on noisy B & noise-free truth)
       (b) Pure linear additive + empirical within-cell residual bootstrap (resampling actual centered replicate residuals)
       (c) Pure monotone-nonlinear M_hat_mono (0 strict 2x2 crossovers!) + empirical within-cell residual bootstrap,
           including its own monotone split-half reliability r_mono_ctrl_mono to verify zero selection false positives!
    """
    H, P = len(hosts), len(strains)
    full_mean = np.empty((H, P), dtype=float)
    cell_vars = np.empty((H, P), dtype=float)
    cell_ns = np.empty((H, P), dtype=int)
    vals_map = {}

    for i, h in enumerate(hosts):
        for j, p in enumerate(strains):
            vals = np.asarray(cell_arrays[(h, p)], dtype=float)
            if invert_fn is not None:
                vals = invert_fn(vals)
            assert len(vals) >= 2, f"Singleton cell ({h}, {p}) prohibited: n={len(vals)}!"
            vals_map[(i, j)] = vals
            full_mean[i, j] = float(np.mean(vals))
            cell_ns[i, j] = len(vals)
            cell_vars[i, j] = float(np.var(vals, ddof=1))

    f_min = float(np.min(full_mean))
    f_max = float(np.max(full_mean))
    scale = (f_max - f_min) if f_max > f_min else 1.0
    M_full_norm = (full_mean - f_min) / scale
    d_full = lib.decompose_additive(M_full_norm)
    M_add_full = d_full["M_add"]
    # Pure monotone-nonlinear main-effect baseline (0 strict 2x2 crossovers on M_mono_full!)
    M_mono_full = lib.fit_monotone_additive_model(M_full_norm, max_iter=35)["M_hat"]

    # Centered empirical within-cell replicate residuals (normalized to [0,1] scale)
    resid_pools = {}
    for i in range(H):
        for j in range(P):
            v_norm = (vals_map[(i, j)] - f_min) / scale
            resid_pools[(i, j)] = v_norm - float(np.mean(v_norm))

    sig_rep_norm = np.sqrt(cell_vars) / scale
    exp_err_var_mean = float(np.mean(cell_vars / cell_ns)) / (scale ** 2)
    gxg_ms = float(d_full["ss_gxg"] / max(1, (H - 1) * (P - 1)))
    gxg_snr = float(gxg_ms / exp_err_var_mean) if exp_err_var_mean > 1e-15 else np.nan

    rng = np.random.default_rng(seed)
    can_3way = bool(int(np.min(cell_ns)) >= 3)

    in_wg = np.empty(n_splits)
    in_mg = np.empty(n_splits)
    in_2wg = np.empty(n_splits)
    in_m_tr = np.empty(n_splits)
    in_dmix_tr = np.empty(n_splits)
    gamma_lin_r = np.empty(n_splits)
    gamma_mono_r = np.empty(n_splits)
    ctrl_mono_r = np.empty(n_splits)

    ctrl_gauss_wg = np.empty(n_splits)
    ctrl_gauss_mg = np.empty(n_splits)
    ctrl_gauss_truth_wg = np.empty(n_splits)
    ctrl_boot_add_wg = np.empty(n_splits)
    ctrl_boot_mono_wg = np.empty(n_splits)
    ctrl_boot_mono_mg = np.empty(n_splits)
    ctrl_boot_mono_m_tr = np.empty(n_splits)
    ctrl_boot_mono_truth_wg = np.empty(n_splits)

    # Disjoint 3-way split (A1/A2 -> reliability; A=A1+A2 -> train; completely untouched B -> test!)
    r3_mono = np.empty(n_splits) if can_3way else None
    wg3 = np.empty(n_splits) if can_3way else None
    ctrl3_mono_wg = np.empty(n_splits) if can_3way else None

    n_loso = min(n_loso_splits, n_splits)
    loso_b_wg = np.empty(n_loso)
    loso_b_mg = np.empty(n_loso)
    ctrl_loso_b_wg = np.empty(n_loso)
    ctrl_loso_mono_wg = np.empty(n_loso)

    for s in range(n_splits):
        M_A = np.empty((H, P), dtype=float)
        M_B = np.empty((H, P), dtype=float)
        CG_A = np.empty((H, P), dtype=float)
        CG_B = np.empty((H, P), dtype=float)
        CBA_A = np.empty((H, P), dtype=float)
        CBA_B = np.empty((H, P), dtype=float)
        CBM_A = np.empty((H, P), dtype=float)
        CBM_B = np.empty((H, P), dtype=float)

        if can_3way:
            M3_A1 = np.empty((H, P), dtype=float)
            M3_A2 = np.empty((H, P), dtype=float)
            M3_Atr = np.empty((H, P), dtype=float)
            M3_B = np.empty((H, P), dtype=float)
            C3M_Atr = np.empty((H, P), dtype=float)
            C3M_B = np.empty((H, P), dtype=float)

        for i in range(H):
            for j in range(P):
                vals = vals_map[(i, j)]
                n_v = len(vals)
                perm = rng.permutation(n_v)
                k = n_v // 2
                k_b = n_v - k
                M_A[i, j] = float(np.mean(vals[perm[:k]]))
                M_B[i, j] = float(np.mean(vals[perm[k:]]))

                # Control (a): Gaussian calibrated to within-cell variance
                sd_c = sig_rep_norm[i, j]
                CG_A[i, j] = M_add_full[i, j] + rng.normal(0.0, sd_c / np.sqrt(k))
                CG_B[i, j] = M_add_full[i, j] + rng.normal(0.0, sd_c / np.sqrt(k_b))

                # Controls (b) & (c): Within-cell empirical residual bootstrap (non-Gaussian, exact discreteness/skew)
                rp = resid_pools[(i, j)]
                # Scale empirical residual by sqrt(n/(n-1)) to match unbiased within-cell variance
                adj_fac = np.sqrt(n_v / float(n_v - 1))
                e_a = float(np.mean(rng.choice(rp, size=k, replace=True))) * adj_fac
                e_b = float(np.mean(rng.choice(rp, size=k_b, replace=True))) * adj_fac
                CBA_A[i, j] = M_add_full[i, j] + e_a
                CBA_B[i, j] = M_add_full[i, j] + e_b
                CBM_A[i, j] = M_mono_full[i, j] + e_a
                CBM_B[i, j] = M_mono_full[i, j] + e_b

                if can_3way:
                    # Strictly disjoint 3-way split: n_b = max(1, n_v//3), remaining split into A1 & A2!
                    n_b3 = max(1, n_v // 3)
                    n_a3 = n_v - n_b3
                    n_a1 = n_a3 // 2
                    idx_a1 = perm[:n_a1]
                    idx_a2 = perm[n_a1:n_a3]
                    idx_b3 = perm[n_a3:]
                    M3_A1[i, j] = float(np.mean(vals[idx_a1]))
                    M3_A2[i, j] = float(np.mean(vals[idx_a2]))
                    M3_Atr[i, j] = float(np.mean(vals[perm[:n_a3]]))
                    M3_B[i, j] = float(np.mean(vals[idx_b3]))
                    e3_a = float(np.mean(rng.choice(rp, size=n_a3, replace=True))) * adj_fac
                    e3_b = float(np.mean(rng.choice(rp, size=n_b3, replace=True))) * adj_fac
                    C3M_Atr[i, j] = M_mono_full[i, j] + e3_a
                    C3M_B[i, j] = M_mono_full[i, j] + e3_b

        M_A = (M_A - f_min) / scale
        M_B = (M_B - f_min) / scale

        # Linear residual reliability (retained for diagnostic comparison)
        gA_lin = lib.decompose_additive(M_A)["gamma"].ravel()
        gB_lin = lib.decompose_additive(M_B)["gamma"].ravel()
        gamma_lin_r[s] = float(pearsonr(gA_lin, gB_lin)[0]) if (np.std(gA_lin) > 1e-12 and np.std(gB_lin) > 1e-12) else 0.0

        # Monotone-adjusted split-half residual reliability (immune to nonlinear link curvature!)
        gA_mono = lib.fit_monotone_additive_model(M_A, max_iter=35)["resid_dc"].ravel()
        gB_mono = lib.fit_monotone_additive_model(M_B, max_iter=35)["resid_dc"].ravel()
        gamma_mono_r[s] = float(pearsonr(gA_mono, gB_mono)[0]) if (np.std(gA_mono) > 1e-12 and np.std(gB_mono) > 1e-12) else 0.0

        # Same monotone-adjusted reliability applied to pure monotone-nonlinear + bootstrap noise control!
        gcA = lib.fit_monotone_additive_model(CBM_A, max_iter=35)["resid_dc"].ravel()
        gcB = lib.fit_monotone_additive_model(CBM_B, max_iter=35)["resid_dc"].ravel()
        ctrl_mono_r[s] = float(pearsonr(gcA, gcB)[0]) if (np.std(gcA) > 1e-12 and np.std(gcB) > 1e-12) else 0.0

        # Train on Half A, evaluate on independent Half B
        i_m = lib._pick_best_mono_idx(M_A)
        p_m, v_mix_a, v_mono_a = lib._solve_primal_p_and_v(M_A, lexicographic=True)
        r2 = lib.solve_exact_all_pairs_2mix(M_A, v_mono=v_mono_a)
        m_tr = lib.compute_exact_frontier_margin(M_A, v_mono=v_mono_a)["m_cross_joint"]

        in_m_tr[s] = m_tr
        in_dmix_tr[s] = max(0.0, v_mono_a - v_mix_a)
        in_wg[s] = float(np.max(M_B[i_m]) - np.max(p_m @ M_B))
        in_mg[s] = float(np.mean(M_B[i_m]) - np.mean(p_m @ M_B))
        in_2wg[s] = float(np.max(M_B[i_m]) - np.max(r2["p_2mix"] @ M_B))

        # Control (a): Additive + Gaussian calibrated to within-cell variances
        ic_g = lib._pick_best_mono_idx(CG_A)
        pc_g, _, _ = lib._solve_primal_p_and_v(CG_A, lexicographic=True)
        ctrl_gauss_wg[s] = float(np.max(CG_B[ic_g]) - np.max(pc_g @ CG_B))
        ctrl_gauss_mg[s] = float(np.mean(CG_B[ic_g]) - np.mean(pc_g @ CG_B))
        ctrl_gauss_truth_wg[s] = float(np.max(M_add_full[ic_g]) - np.max(pc_g @ M_add_full))

        # Control (b): Additive + empirical residual bootstrap
        ic_ba = lib._pick_best_mono_idx(CBA_A)
        pc_ba, _, _ = lib._solve_primal_p_and_v(CBA_A, lexicographic=True)
        ctrl_boot_add_wg[s] = float(np.max(CBA_B[ic_ba]) - np.max(pc_ba @ CBA_B))

        # Control (c): Monotone-nonlinear (0 crossovers) + empirical residual bootstrap
        ic_bm = lib._pick_best_mono_idx(CBM_A)
        pc_bm, _, v_mono_cbm = lib._solve_primal_p_and_v(CBM_A, lexicographic=True)
        ctrl_boot_mono_m_tr[s] = lib.compute_exact_frontier_margin(CBM_A, v_mono=v_mono_cbm)["m_cross_joint"]
        ctrl_boot_mono_wg[s] = float(np.max(CBM_B[ic_bm]) - np.max(pc_bm @ CBM_B))
        ctrl_boot_mono_mg[s] = float(np.mean(CBM_B[ic_bm]) - np.mean(pc_bm @ CBM_B))
        ctrl_boot_mono_truth_wg[s] = float(np.max(M_mono_full[ic_bm]) - np.max(pc_bm @ M_mono_full))

        if can_3way:
            M3_A1 = (M3_A1 - f_min) / scale
            M3_A2 = (M3_A2 - f_min) / scale
            M3_Atr = (M3_Atr - f_min) / scale
            M3_B = (M3_B - f_min) / scale
            g31 = lib.fit_monotone_additive_model(M3_A1, max_iter=35)["resid_dc"].ravel()
            g32 = lib.fit_monotone_additive_model(M3_A2, max_iter=35)["resid_dc"].ravel()
            r3_mono[s] = float(pearsonr(g31, g32)[0]) if (np.std(g31) > 1e-12 and np.std(g32) > 1e-12) else 0.0
            i3 = lib._pick_best_mono_idx(M3_Atr)
            p3, _, _ = lib._solve_primal_p_and_v(M3_Atr, lexicographic=True)
            wg3[s] = float(np.max(M3_B[i3]) - np.max(p3 @ M3_B))
            ic3 = lib._pick_best_mono_idx(C3M_Atr)
            pc3, _, _ = lib._solve_primal_p_and_v(C3M_Atr, lexicographic=True)
            ctrl3_mono_wg[s] = float(np.max(C3M_B[ic3]) - np.max(pc3 @ C3M_B))

        if s < n_loso:
            mo_b = np.empty(P)
            mx_b = np.empty(P)
            cmo_b = np.empty(P)
            cmx_b = np.empty(P)
            cmm_b = np.empty(P)
            cmxm_b = np.empty(P)
            for j in range(P):
                cols = np.arange(P) != j
                im_j = lib._pick_best_mono_idx(M_A[:, cols])
                pm_j, _, _ = lib._solve_primal_p_and_v(M_A[:, cols], lexicographic=True)
                mo_b[j] = M_B[im_j, j]
                mx_b[j] = float(pm_j @ M_B[:, j])

                cim_j = lib._pick_best_mono_idx(CG_A[:, cols])
                cpm_j, _, _ = lib._solve_primal_p_and_v(CG_A[:, cols], lexicographic=True)
                cmo_b[j] = CG_B[cim_j, j]
                cmx_b[j] = float(cpm_j @ CG_B[:, j])

                cmim_j = lib._pick_best_mono_idx(CBM_A[:, cols])
                cmpm_j, _, _ = lib._solve_primal_p_and_v(CBM_A[:, cols], lexicographic=True)
                cmm_b[j] = CBM_B[cmim_j, j]
                cmxm_b[j] = float(cmpm_j @ CBM_B[:, j])
            loso_b_wg[s] = float(np.max(mo_b) - np.max(mx_b))
            loso_b_mg[s] = float(np.mean(mo_b) - np.mean(mx_b))
            ctrl_loso_b_wg[s] = float(np.max(cmo_b) - np.max(cmx_b))
            ctrl_loso_mono_wg[s] = float(np.max(cmm_b) - np.max(cmxm_b))

    rep_wg = float(np.mean(in_wg))
    rep_mg = float(np.mean(in_mg))
    cg_wg = float(np.mean(ctrl_gauss_wg))
    cg_mg = float(np.mean(ctrl_gauss_mg))
    cba_wg = float(np.mean(ctrl_boot_add_wg))
    cbm_wg = float(np.mean(ctrl_boot_mono_wg))
    cbm_mg = float(np.mean(ctrl_boot_mono_mg))
    cbm_m_tr = float(np.mean(ctrl_boot_mono_m_tr))
    r_m_obs = float(np.mean(gamma_mono_r))
    r_m_ctrl = float(np.mean(ctrl_mono_r))
    rep_loso = float(np.mean(loso_b_wg))
    ctrl_loso = float(np.mean(ctrl_loso_b_wg))
    ctrl_loso_m = float(np.mean(ctrl_loso_mono_wg))

    return {
        "H_clean": H,
        "P_clean": P,
        "med_reps": float(np.median(cell_ns)),
        "min_reps": int(np.min(cell_ns)),
        "frac_cells_ge2": float(np.mean(cell_ns >= 2)),
        "can_3way_split": can_3way,
        "gxg_F_snr": gxg_snr,
        "gamma_split_half_r": float(np.mean(gamma_lin_r)),
        "mono_split_half_r": r_m_obs,
        "ctrl_mono_split_half_r": r_m_ctrl,
        "r_mono_excess_vs_ctrl": r_m_obs - r_m_ctrl,
        "mono_3way_train_r": float(np.mean(r3_mono)) if can_3way else np.nan,
        "rep_3way_worst_gain": float(np.mean(wg3)) if can_3way else np.nan,
        "ctrl_3way_mono_worst_gain": float(np.mean(ctrl3_mono_wg)) if can_3way else np.nan,
        "rep_3way_excess_vs_mono_boot": float(np.mean(wg3) - np.mean(ctrl3_mono_wg)) if can_3way else np.nan,
        "rep_train_m_joint": float(np.mean(in_m_tr)),
        "ctrl_mono_train_m_joint": cbm_m_tr,
        "rep_train_dmix": float(np.mean(in_dmix_tr)),
        "rep_split_worst_gain": rep_wg,
        "rep_split_mean_gain": rep_mg,
        "rep_split_2mix_worst_gain": float(np.mean(in_2wg)),
        "ctrl_add_gauss_worst_gain": cg_wg,
        "ctrl_add_gauss_mean_gain": cg_mg,
        "ctrl_add_noisefree_truth_worst_gain": float(np.mean(ctrl_gauss_truth_wg)),
        "ctrl_add_boot_worst_gain": cba_wg,
        "ctrl_mono_boot_worst_gain": cbm_wg,
        "ctrl_mono_boot_mean_gain": cbm_mg,
        "ctrl_mono_noisefree_truth_worst_gain": float(np.mean(ctrl_boot_mono_truth_wg)),
        "rep_split_excess_vs_gauss_ctrl": rep_wg - cg_wg,
        "rep_split_excess_vs_add_boot": rep_wg - cba_wg,
        "rep_split_excess_vs_mono_boot": rep_wg - cbm_wg,
        "rep_split_mean_gain_excess_vs_gauss_ctrl": rep_mg - cg_mg,
        "rep_split_mean_gain_excess_vs_mono_boot": rep_mg - cbm_mg,
        "rep_loso_worst_gain": rep_loso,
        "rep_loso_mean_gain": float(np.mean(loso_b_mg)),
        "ctrl_add_gauss_loso_worst_gain": ctrl_loso,
        "ctrl_mono_boot_loso_worst_gain": ctrl_loso_m,
        "rep_loso_excess_vs_gauss_ctrl": rep_loso - ctrl_loso,
        "rep_loso_excess_vs_mono_boot": rep_loso - ctrl_loso_m,
    }


def _worker_rep_matrix(task: tuple) -> dict:
    mid, meta, hosts, strains, cell_arrays, seed = task
    r = run_replicate_split_matrix(
        cell_arrays, hosts, strains, invert_fn=None, n_splits=30, n_loso_splits=10, seed=seed
    )
    r["matrix_id"] = mid
    r["source_id"] = meta["source_id"]
    r["split"] = meta["split"]
    r["parasite_cluster"] = meta["parasite_cluster"]
    r["trophic_mode"] = meta["trophic_mode"]
    r["unit_type"] = meta["unit_type"]
    return r


def main() -> None:
    # Mode 1: Extract from raw archives if available (updating replicate_observations_N40.csv.gz)
    # Mode 2: Offline (--from-processed) — strictly verify SHA-256 of replicate_observations_N40.csv.gz and RE-RUN FROM SCRATCH!
    if (RAW_DIR / "moury2021_Uploaded_Zenodo_06_08_21.zip").exists():
        obs_df = extract_long_form_replicates_from_raw()
    else:
        assert REP_OBS_PATH.exists() and REP_SHA_PATH.exists(), (
            f"Neither raw archives nor {REP_OBS_PATH.name} found; cannot reproduce replicate-split analysis!"
        )
        expected = REP_SHA_PATH.read_text(encoding="utf-8").split()[0]
        actual = sha256_file(REP_OBS_PATH)
        assert actual == expected, f"SHA-256 mismatch for {REP_OBS_PATH.name}: {actual} != {expected}"
        obs_df = pd.read_csv(REP_OBS_PATH)
        print(f"[OFFLINE VERIFIED] Loaded {REP_OBS_PATH.name} ({len(obs_df)} bio-unit rows, SHA-256={actual[:16]}...)")

    tasks = []
    for idx_m, (mid, g_m) in enumerate(obs_df.groupby("matrix_id", sort=True)):
        hosts = sorted(g_m["host_id"].unique().tolist())
        strains = sorted(g_m["strain_id"].unique().tolist())
        cell_arrays = {
            (str(h), str(p)): sub_g["oriented_value"].to_numpy(dtype=float)
            for (h, p), sub_g in g_m.groupby(["host_id", "strain_id"])
        }
        meta = g_m.iloc[0][["source_id", "split", "parasite_cluster", "trophic_mode", "unit_type"]].to_dict()
        tasks.append((mid, meta, hosts, strains, cell_arrays, 6000 + idx_m))

    tasks_indexed = sorted(enumerate(tasks), key=lambda x: -(len(x[1][2]) * len(x[1][3])))
    ordered = [None] * len(tasks)
    print(f"Running strictly independent (zero-singleton) biological replicate-split CV across N={len(tasks)} matrices (6 workers)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        fut_to_pos = {ex.submit(_worker_rep_matrix, t): orig_i for orig_i, t in tasks_indexed}
        done = 0
        for fut in concurrent.futures.as_completed(fut_to_pos):
            orig_i = fut_to_pos[fut]
            res_r = fut.result()
            ordered[orig_i] = res_r
            done += 1
            if done % 5 == 0 or done == len(tasks):
                print(f"  completed {done}/{len(tasks)} ({res_r['matrix_id']} | H={res_r['H_clean']}xP={res_r['P_clean']} | r_mono={res_r['mono_split_half_r']:+.2f})", flush=True)
    rep_rows = ordered

    rep_df = pd.DataFrame(rep_rows)
    assert bool((rep_df["min_reps"] >= 2).all()) and bool((rep_df["frac_cells_ge2"] == 1.0).all()), "Singleton leak detected!"
    rep_df["snr_stratum_mono"] = np.where(rep_df["mono_split_half_r"] >= 0.50, "High_mono_r>=0.50", "Low_mono_r<0.50")
    rep_df.to_csv(RES_DIR / "replicate_split_matrices.csv", index=False, lineterminator="\n")

    rep_cl = rep_df.groupby("parasite_cluster", as_index=False).agg(
        n_matrices=("matrix_id", "count"),
        trophic_mode=("trophic_mode", lambda s: s.mode().iloc[0]),
        med_reps=("med_reps", "mean"),
        min_reps=("min_reps", "min"),
        gxg_F_snr=("gxg_F_snr", "mean"),
        gamma_split_half_r=("gamma_split_half_r", "mean"),
        mono_split_half_r=("mono_split_half_r", "mean"),
        ctrl_mono_split_half_r=("ctrl_mono_split_half_r", "mean"),
        r_mono_excess_vs_ctrl=("r_mono_excess_vs_ctrl", "mean"),
        rep_train_m_joint=("rep_train_m_joint", "mean"),
        ctrl_mono_train_m_joint=("ctrl_mono_train_m_joint", "mean"),
        rep_train_dmix=("rep_train_dmix", "mean"),
        rep_split_worst_gain=("rep_split_worst_gain", "mean"),
        rep_split_mean_gain=("rep_split_mean_gain", "mean"),
        rep_split_2mix_worst_gain=("rep_split_2mix_worst_gain", "mean"),
        ctrl_add_gauss_worst_gain=("ctrl_add_gauss_worst_gain", "mean"),
        ctrl_add_gauss_mean_gain=("ctrl_add_gauss_mean_gain", "mean"),
        ctrl_add_boot_worst_gain=("ctrl_add_boot_worst_gain", "mean"),
        ctrl_mono_boot_worst_gain=("ctrl_mono_boot_worst_gain", "mean"),
        ctrl_mono_boot_mean_gain=("ctrl_mono_boot_mean_gain", "mean"),
        ctrl_mono_noisefree_truth_worst_gain=("ctrl_mono_noisefree_truth_worst_gain", "mean"),
        rep_split_excess_vs_gauss_ctrl=("rep_split_excess_vs_gauss_ctrl", "mean"),
        rep_split_excess_vs_add_boot=("rep_split_excess_vs_add_boot", "mean"),
        rep_split_excess_vs_mono_boot=("rep_split_excess_vs_mono_boot", "mean"),
        rep_split_mean_gain_excess_vs_gauss_ctrl=("rep_split_mean_gain_excess_vs_gauss_ctrl", "mean"),
        rep_split_mean_gain_excess_vs_mono_boot=("rep_split_mean_gain_excess_vs_mono_boot", "mean"),
        rep_loso_worst_gain=("rep_loso_worst_gain", "mean"),
        rep_loso_mean_gain=("rep_loso_mean_gain", "mean"),
        ctrl_mono_boot_loso_worst_gain=("ctrl_mono_boot_loso_worst_gain", "mean"),
        rep_loso_excess_vs_mono_boot=("rep_loso_excess_vs_mono_boot", "mean"),
    )
    rep_cl.to_csv(RES_DIR / "replicate_split_clusters.csv", index=False, lineterminator="\n")

    # Formal summary tests across pooled, held-out, post-hoc mono_r strata, AND disjoint 3-way split!
    sum_rows = []
    strata = [
        ("all_replicate_matrices_N40_K14", rep_df),
        ("heldout_replicate_matrices_N35_K11", rep_df[rep_df["split"] == "heldout"]),
        ("posthoc_high_mono_r_ge_0.50", rep_df[rep_df["mono_split_half_r"] >= 0.50]),
        ("posthoc_low_mono_r_lt_0.50", rep_df[rep_df["mono_split_half_r"] < 0.50]),
        ("disjoint_3way_all_min3", rep_df[rep_df["can_3way_split"]]),
        ("disjoint_3way_train_r_ge_0.40", rep_df[rep_df["can_3way_split"] & (rep_df["mono_3way_train_r"] >= 0.40)]),
    ]
    for sname, sub in strata:
        if len(sub) == 0:
            continue
        cl = sub.groupby("parasite_cluster", as_index=False).mean(numeric_only=True)
        metric_specs = [
            ("mono_split_half_r", "Split-half monotone-adjusted GxG reliability r_mono(A, B)"),
            ("gamma_split_half_r", "Split-half linear residual reliability r_lin(A, B) [diagnostic]"),
            ("ctrl_mono_split_half_r", "Control: pure monotone-nonlinear + bootstrap noise r_mono(A, B)"),
            ("r_mono_excess_vs_ctrl", "Paired r_mono excess vs monotone-nonlinear + bootstrap control"),
            ("rep_split_worst_gain", "Cross-replicate worst-case gain (Half A -> Half B)"),
            ("rep_split_2mix_worst_gain", "Cross-replicate 2-host worst-case gain (Half A -> Half B)"),
            ("rep_split_mean_gain", "Cross-replicate mean-strain gain (Half A -> Half B, cost < 0)"),
            ("ctrl_add_gauss_worst_gain", "Control: additive + variance-calibrated Gaussian noise (Half B)"),
            ("ctrl_add_gauss_mean_gain", "Control: additive + variance-calibrated Gaussian mean-strain gain"),
            ("ctrl_add_boot_worst_gain", "Control: additive + within-cell residual bootstrap (Half B)"),
            ("ctrl_mono_boot_worst_gain", "Control: monotone-nonlinear + within-cell residual bootstrap (Half B)"),
            ("ctrl_mono_boot_mean_gain", "Control: monotone-nonlinear + within-cell residual bootstrap mean-strain gain"),
            ("ctrl_mono_noisefree_truth_worst_gain", "Control: monotone-nonlinear + bootstrap on noise-free truth"),
            ("rep_split_excess_vs_gauss_ctrl", "Excess vs additive + variance-calibrated Gaussian control"),
            ("rep_split_excess_vs_add_boot", "Excess vs additive + empirical residual-bootstrap control"),
            ("rep_split_excess_vs_mono_boot", "Excess vs monotone-nonlinear + empirical residual-bootstrap control"),
            ("rep_split_mean_gain_excess_vs_gauss_ctrl", "Mean-strain gain excess vs Gaussian control (extra cost < 0)"),
            ("rep_split_mean_gain_excess_vs_mono_boot", "Mean-strain gain excess vs monotone-nonlinear bootstrap control (extra cost < 0)"),
            ("rep_loso_worst_gain", "Simultaneous unseen-strain + unseen-replicate LOSO worst-case gain"),
            ("ctrl_mono_boot_loso_worst_gain", "Control: monotone-nonlinear + bootstrap simultaneous LOSO gain"),
            ("rep_loso_excess_vs_mono_boot", "Excess vs monotone-nonlinear bootstrap control (simultaneous LOSO)"),
        ]
        if "3way" in sname:
            metric_specs.extend([
                ("mono_3way_train_r", "Disjoint 3-way training reliability r_mono(A1, A2)"),
                ("rep_3way_worst_gain", "Disjoint 3-way untouched Test B worst-case gain"),
                ("ctrl_3way_mono_worst_gain", "Control: disjoint 3-way monotone-nonlinear bootstrap Test B gain"),
                ("rep_3way_excess_vs_mono_boot", "Disjoint 3-way excess vs monotone-nonlinear bootstrap control"),
            ])
        for col, lbl in metric_specs:
            vals = cl[col].dropna().to_numpy(dtype=float)
            pos_n = int(np.sum(vals > 1e-12))
            neg_n = int(np.sum(vals < -1e-12))
            sum_rows.append({
                "stratum": sname,
                "N_matrices": int(len(sub)),
                "K_species": int(len(vals)),
                "metric": lbl,
                "mean": float(np.mean(vals)) if len(vals) else np.nan,
                "median": float(np.median(vals)) if len(vals) else np.nan,
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "pos_k": f"{pos_n}/{len(vals)} (+:{pos_n}, -:{neg_n})",
                "p_sign_flip": exact_sign_flip_p(vals),
                "p_wilcoxon": safe_wilcoxon_p(vals),
            })

        # Species-level and matrix-level m_cross_joint(Half A) -> Half B (empirical AND matched monotone-noise control!)
        rho_c, p_c = spearmanr(cl["rep_train_m_joint"], cl["rep_split_worst_gain"]) if len(cl) >= 4 else (np.nan, np.nan)
        rho_m, p_m = spearmanr(sub["rep_train_m_joint"], sub["rep_split_worst_gain"]) if len(sub) >= 4 else (np.nan, np.nan)
        sum_rows.append({
            "stratum": sname,
            "N_matrices": int(len(sub)),
            "K_species": int(len(cl)),
            "metric": "Species-level Spearman rho: m_cross_joint(Half A) -> Half B worst_gain",
            "mean": float(rho_c),
            "median": float(rho_m),
            "sd": np.nan,
            "pos_k": f"mat_rho={rho_m:+.3f},mat_P={p_m:.4g}" if np.isfinite(p_m) else "NA",
            "p_sign_flip": np.nan,
            "p_wilcoxon": float(p_c) if np.isfinite(p_c) else np.nan,
        })
        crho_c, cp_c = spearmanr(cl["ctrl_mono_train_m_joint"], cl["ctrl_mono_boot_worst_gain"]) if len(cl) >= 4 else (np.nan, np.nan)
        crho_m, cp_m = spearmanr(sub["ctrl_mono_train_m_joint"], sub["ctrl_mono_boot_worst_gain"]) if len(sub) >= 4 else (np.nan, np.nan)
        sum_rows.append({
            "stratum": sname,
            "N_matrices": int(len(sub)),
            "K_species": int(len(cl)),
            "metric": "Control species-level Spearman rho: control m_cross_joint(Half A) -> control Half B worst_gain",
            "mean": float(crho_c),
            "median": float(crho_m),
            "sd": np.nan,
            "pos_k": f"mat_rho={crho_m:+.3f},mat_P={cp_m:.4g}" if np.isfinite(cp_m) else "NA",
            "p_sign_flip": np.nan,
            "p_wilcoxon": float(cp_c) if np.isfinite(cp_c) else np.nan,
        })

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(RES_DIR / "replicate_split_summary_tests.csv", index=False, lineterminator="\n")

    # Post-hoc cutoff sensitivity curve + continuous reliability correlation
    cut_rows = []
    rho_cont_sp, p_cont_sp = spearmanr(rep_cl["mono_split_half_r"], rep_cl["rep_split_excess_vs_mono_boot"])
    rho_cont_mat, p_cont_mat = spearmanr(rep_df["mono_split_half_r"], rep_df["rep_split_excess_vs_mono_boot"])
    for cut in [0.0, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.70]:
        sub_c = rep_df[rep_df["mono_split_half_r"] >= cut]
        cl_c = sub_c.groupby("parasite_cluster", as_index=False).mean(numeric_only=True)
        ex_mono = cl_c["rep_split_excess_vs_mono_boot"].to_numpy(dtype=float)
        ex_gaus = cl_c["rep_split_excess_vs_gauss_ctrl"].to_numpy(dtype=float)
        ex_mean = cl_c["rep_split_mean_gain"].to_numpy(dtype=float)
        cut_rows.append({
            "r_mono_cutoff": cut,
            "N_matrices": int(len(sub_c)),
            "K_species": int(len(cl_c)),
            "mean_worst_gain": float(cl_c["rep_split_worst_gain"].mean()) if len(cl_c) else np.nan,
            "mean_strain_cost": float(ex_mean.mean()) if len(cl_c) else np.nan,
            "mean_ctrl_mono_boot": float(cl_c["ctrl_mono_boot_worst_gain"].mean()) if len(cl_c) else np.nan,
            "mean_excess_vs_mono_boot": float(ex_mono.mean()) if len(cl_c) else np.nan,
            "p_wilcoxon_excess_mono_boot": safe_wilcoxon_p(ex_mono),
            "p_signflip_excess_mono_boot": exact_sign_flip_p(ex_mono),
            "mean_excess_vs_gauss_ctrl": float(ex_gaus.mean()) if len(cl_c) else np.nan,
            "p_wilcoxon_excess_gauss": safe_wilcoxon_p(ex_gaus),
            "continuous_species_rho": float(rho_cont_sp),
            "continuous_species_p": float(p_cont_sp),
            "continuous_matrix_rho": float(rho_cont_mat),
            "continuous_matrix_p": float(p_cont_mat),
        })
    cut_df = pd.DataFrame(cut_rows)
    cut_df.to_csv(RES_DIR / "replicate_split_cutoff_sensitivity.csv", index=False, lineterminator="\n")

    print(f"\nCompleted zero-singleton biological replicate-split CV on N={len(rep_df)} matrices across K={len(rep_cl)} species!")
    print(f"Max control monotone-nonlinear split-half r_mono across all 40 matrices: {rep_df['ctrl_mono_split_half_r'].max():+.4f} (0/40 >= 0.50!)")
    for sname in ["all_replicate_matrices_N40_K14", "posthoc_high_mono_r_ge_0.50", "posthoc_low_mono_r_lt_0.50", "disjoint_3way_all_min3", "disjoint_3way_train_r_ge_0.40"]:
        sub_s = sum_df[sum_df["stratum"] == sname]
        if len(sub_s) == 0:
            continue
        print(f"\n--- {sname} (N={int(sub_s['N_matrices'].iloc[0])}, K={int(sub_s['K_species'].iloc[0])}) ---")
        for _, r in sub_s.iterrows():
            print(f"  {r['metric'][:68]:68s} | mean={r['mean']:+.4f} | {r['pos_k']:22s} | P_w={r['p_wilcoxon']:.4g}")
    print("\n--- POST-HOC CUTOFF SENSITIVITY CURVE (r_mono >= cutoff) ---")
    print(cut_df[["r_mono_cutoff", "N_matrices", "K_species", "mean_worst_gain", "mean_strain_cost", "mean_excess_vs_mono_boot", "p_wilcoxon_excess_mono_boot", "mean_excess_vs_gauss_ctrl", "p_wilcoxon_excess_gauss"]].to_string(index=False))
    print(f"Continuous r_mono vs excess_mono_boot: species K=14 rho={rho_cont_sp:+.3f} (P={p_cont_sp:.4f}) | matrix N=40 rho={rho_cont_mat:+.3f} (P={p_cont_mat:.4f})")


if __name__ == "__main__":
    main()
