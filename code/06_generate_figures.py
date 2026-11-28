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

import importlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import fitz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
lib = importlib.import_module("03_coevolution_theory_lib")

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
})

PAL_TROPHIC = {
    "Biotroph": "#0072B2",
    "Hemibiotroph": "#D55E00",
    "Necrotroph": "#009E73",
    "Lytic_phage": "#CC79A7",
}
PAL_REGIME = {
    "Nested": "#0072B2",
    "Modular": "#D55E00",
    "Compound": "#CC79A7",
    "Non-significant": "#BDBDBD",
    "NE": "#F2F2F2",
}


def add_panel_label(ax, letter: str, dx: float = -0.22, dy: float = 1.07) -> None:
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=14.0,
        fontweight="bold",
        fontfamily="Arial",
        va="bottom",
        ha="left",
        color="black",
    )


def save_fig(fig, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def short_species(sp: str) -> str:
    if sp in ("Potato virus Y", "Tobacco etch virus"):
        return sp
    parts = sp.split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return sp


def make_figure1(all_df: pd.DataFrame, held_cl: pd.DataFrame, phage_cl: pd.DataFrame, tests_df: pd.DataFrame) -> None:
    """Proposition 1: Resistant-frontier bound, monotone-adjusted modularity decoupling, and exact O(P log P) 2-host capture (K=12 primary experimental held-out)."""
    fig = plt.figure(figsize=(6.25, 5.75))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42)

    # Panel A: Ranked relative minimax reduction (%) across K=12 experimental held-out species + PAO1 phages
    ax_a = fig.add_subplot(gs[0, 0])
    plot_rows = []
    for _, r in held_cl.iterrows():
        sp = r["parasite_cluster"]
        is_it = sp not in ("Potato virus Y", "Tobacco etch virus")
        plot_rows.append((short_species(sp), r["rel_buffering"] * 100.0, PAL_TROPHIC[r["trophic_mode"]], False, is_it))
    for _, pr in phage_cl.iterrows():
        lbl = "PAO1 Phage 14/1 (ARD)" if "14/1" in pr["phage_lineage"] else "PAO1 Phage LUZ19 (FSD)"
        plot_rows.append((lbl, pr["rel_buffering"] * 100.0, PAL_TROPHIC["Lytic_phage"], True, False))
    plot_rows.sort(key=lambda x: x[1])

    y_pos = np.arange(len(plot_rows))
    bars = ax_a.barh(y_pos, [x[1] for x in plot_rows], color=[x[2] for x in plot_rows],
                     edgecolor="black", linewidth=0.4, height=0.72)
    for bar, (_, _, _, is_aux, _) in zip(bars, plot_rows):
        if is_aux:
            bar.set_hatch("//")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([x[0] for x in plot_rows], fontsize=6.4)
    for tick_lbl, (_, _, _, _, is_it) in zip(ax_a.get_yticklabels(), plot_rows):
        if is_it:
            tick_lbl.set_fontstyle("italic")
    mean_buf = float(held_cl["rel_buffering"].mean()) * 100.0
    n_pos_cl = int((held_cl["delta_mix"] > 1e-6).sum())
    ax_a.axvline(mean_buf, color="black", linestyle="--", linewidth=0.9)
    ax_a.text(mean_buf + 0.8, 0.8, f"Held-out mean\n{mean_buf:.1f}% ({n_pos_cl}/{len(held_cl)} > 0)",
              fontsize=6.4, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_a.set_xlabel("Worst-case reduction (%)", fontsize=7.8)
    ax_a.set_xlim(0, 29.0)
    add_panel_label(ax_a, "A", dx=-0.46, dy=1.05)

    # Panel B: Proposition 1b exact joint frontier upper bound: 0 <= delta_mix <= m_cross_joint
    ax_b = fig.add_subplot(gs[0, 1])
    xm_max = float(held_cl["m_cross_joint"].max()) * 1.12
    ym_max = 0.142
    xs_b = np.linspace(0, xm_max, 60)
    ax_b.fill_between(xs_b, np.minimum(xs_b, ym_max), ym_max, color="#F0F0F0", alpha=0.85, zorder=1)
    ax_b.plot([0, ym_max], [0, ym_max], color="#333333", linestyle="--", linewidth=0.9, zorder=2)
    ax_b.text(0.012, ym_max * 0.90, "Forbidden\n(Δ mix > m_joint)", fontsize=6.2, color="#555555", va="top")

    for tm in ["Biotroph", "Hemibiotroph", "Necrotroph"]:
        sub = held_cl[held_cl["trophic_mode"] == tm]
        ax_b.scatter(sub["m_cross_joint"], sub["delta_mix"], s=38, color=PAL_TROPHIC[tm],
                     edgecolor="white", linewidth=0.5, label=tm, zorder=4)
    r_mj = tests_df[(tests_df["scope"] == "heldout_primary_K12") & (tests_df["metric"] == "m_cross_joint (upper bound) vs delta_mix")].iloc[0]
    tight = float(held_cl["frontier_tightness_ratio"].dropna().mean())
    ax_b.text(0.97, 0.04, f"Prop. 1b bound (K = 12):\nρ = +{r_mj['spearman_rho']:.2f}, P = {r_mj['p_wilcoxon_or_corr']:.4f}\nMean Δ / m_joint = {tight:.2f}",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.3,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_b.set_xlabel("Joint frontier margin (m_cross,joint)", fontsize=7.8)
    ax_b.set_ylabel("Minimax diversity gain (Δ mix)", fontsize=7.8)
    ax_b.set_xlim(-0.015, xm_max)
    ax_b.set_ylim(-0.006, ym_max)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.2, handletextpad=0.25, borderpad=0.18)
    add_panel_label(ax_b, "B", dx=-0.22, dy=1.05)

    # Panel C: Global-topology decoupling using monotone-link-adjusted Q_mono_z vs delta_mix (K=12)
    ax_c = fig.add_subplot(gs[1, 0])
    for tm in ["Biotroph", "Hemibiotroph", "Necrotroph"]:
        sub = held_cl[held_cl["trophic_mode"] == tm]
        ax_c.scatter(sub["Q_mono_z"], sub["delta_mix"], s=38, color=PAL_TROPHIC[tm],
                     edgecolor="white", linewidth=0.5, zorder=4)
    ax_c.axvline(1.96, color="#666666", linestyle=":", linewidth=0.85)
    pv = held_cl[held_cl["parasite_cluster"] == "Plasmopara viticola"].iloc[0]
    ax_c.annotate("P. viticola\n(Δ mix ≈ 0)", xy=(pv["Q_mono_z"], pv["delta_mix"]),
                  xytext=(3.2, 0.032), fontsize=6.3, fontstyle="italic",
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=0.70))
    zt = held_cl[held_cl["parasite_cluster"] == "Zymoseptoria tritici"].iloc[0]
    ax_c.annotate("Z. tritici", xy=(zt["Q_mono_z"], zt["delta_mix"]),
                  xytext=(4.4, 0.098), fontsize=6.3, fontstyle="italic",
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=0.70))
    bc = held_cl[held_cl["parasite_cluster"] == "Botrytis cinerea"].iloc[0]
    ax_c.annotate("B. cinerea", xy=(bc["Q_mono_z"], bc["delta_mix"]),
                  xytext=(0.75, 0.105), fontsize=6.3, fontstyle="italic",
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=0.70))
    r_qm = tests_df[(tests_df["scope"] == "heldout_primary_K12") & (tests_df["metric"] == "Q_mono_z (monotone-link-adjusted) vs delta_mix")].iloc[0]
    ax_c.text(0.97, 0.96, f"Monotone-adj. Q_mono:\nρ = {r_qm['spearman_rho']:+.2f}, P = {r_qm['p_wilcoxon_or_corr']:.2f}",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=6.4,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_c.set_xlabel("Monotone-adjusted modularity (z_mono)", fontsize=7.6)
    ax_c.set_ylabel("Minimax diversity gain (Δ mix)", fontsize=7.8)
    ax_c.set_xlim(-2.2, max(7.5, float(held_cl["Q_mono_z"].max()) + 1.0))
    ax_c.set_ylim(-0.008, ym_max)
    add_panel_label(ax_c, "C", dx=-0.24, dy=1.06)

    # Panel D: Exact O(P log P) all-pairs 2-host mixture vs full LP across N=39 experimental held-out matrices
    ax_d = fig.add_subplot(gs[1, 1])
    ho = all_df[(all_df["split"] == "heldout") & (all_df["data_origin_type"] != "main_effect_logistic_fit_published")]
    for tm in ["Biotroph", "Hemibiotroph", "Necrotroph"]:
        sub = ho[ho["trophic_mode"] == tm]
        ax_d.scatter(sub["delta_mix"], sub["delta_2mix"], s=28, color=PAL_TROPHIC[tm],
                     edgecolor="white", linewidth=0.4, label=tm, zorder=4)
    mx = float(ho["delta_mix"].max()) * 1.08
    ax_d.plot([0, mx], [0, mx], color="#333333", linestyle="--", linewidth=0.9, label="1:1 equality", zorder=2)
    pos_ho = ho[ho["delta_mix"] > 1e-6]
    mat_mean_cap = float(pos_ho["frac_captured_by_2mix"].mean()) * 100.0
    mat_med_cap = float(pos_ho["frac_captured_by_2mix"].median()) * 100.0
    cl_mean_cap = float(held_cl["frac_captured_by_2mix"].dropna().mean()) * 100.0
    ax_d.text(0.04, 0.95, f"Exact all-pairs 2-host capture:\nSpecies mean: {cl_mean_cap:.1f}% (K = 11)\nMatrix mean: {mat_mean_cap:.1f}% (med {mat_med_cap:.1f}%)",
              transform=ax_d.transAxes, va="top", ha="left", fontsize=6.3,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_d.set_xlabel("Full optimal mixture gain (Δ mix)", fontsize=7.8)
    ax_d.set_ylabel("Exact best 2-host gain (Δ 2-mix)", fontsize=7.8)
    ax_d.set_xlim(-0.008, mx)
    ax_d.set_ylim(-0.008, mx)
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3, handletextpad=0.3, borderpad=0.20)
    add_panel_label(ax_d, "D", dx=-0.22, dy=1.06)

    save_fig(fig, "Figure1")


def make_figure2(held_cl: pd.DataFrame, tests_df: pd.DataFrame, rep_df: pd.DataFrame, rep_sum: pd.DataFrame) -> None:
    """Zero-singleton biological replicate-split CV vs monotone-nonlinear bootstrap control, OOS ladder, leakage-free 50/50 prediction, and native scaling."""
    fig = plt.figure(figsize=(6.25, 5.65))
    gs = fig.add_gridspec(2, 2, hspace=0.47, wspace=0.42)

    def get_t(met, scope="heldout_primary_K12"):
        return tests_df[(tests_df["scope"] == scope) & (tests_df["metric"] == met)].iloc[0]

    # Panel A: Zero-singleton biological replicate-split CV (N=40, K=14) — Empirical vs Monotone-Nonlinear Bootstrap Control!
    ax_a = fig.add_subplot(gs[0, 0])
    hi = rep_df[rep_df["mono_split_half_r"] >= 0.50]
    lo = rep_df[rep_df["mono_split_half_r"] < 0.50]
    hi_cl = hi.groupby("parasite_cluster", as_index=False).mean(numeric_only=True)
    lo_cl = lo.groupby("parasite_cluster", as_index=False).mean(numeric_only=True)

    ax_a.plot([-0.06, 0.16], [-0.06, 0.16], color="#444444", linestyle="--", linewidth=0.9, zorder=1)
    ax_a.axhline(0.0, color="#999999", linestyle=":", linewidth=0.7)
    ax_a.axvline(0.0, color="#999999", linestyle=":", linewidth=0.7)

    ax_a.scatter(lo_cl["ctrl_mono_boot_worst_gain"], lo_cl["rep_split_worst_gain"], s=36,
                 facecolors="none", edgecolors="#D55E00", linewidth=1.2, marker="s",
                 label=f"r_mono < 0.5 (K={len(lo_cl)})", zorder=3)
    ax_a.scatter(hi_cl["ctrl_mono_boot_worst_gain"], hi_cl["rep_split_worst_gain"], s=42,
                 color="#0072B2", edgecolor="white", linewidth=0.5, marker="o",
                 label=f"r_mono ≥ 0.5 (K={len(hi_cl)})", zorder=4)

    r_all_rm = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Split-half monotone-adjusted GxG reliability r_mono(A, B)")].iloc[0]
    r_all_rc = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Control: pure monotone-nonlinear + bootstrap noise r_mono(A, B)")].iloc[0]
    r_rm_ex = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Paired r_mono excess vs monotone-nonlinear + bootstrap control")].iloc[0]
    r_all_ex = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Excess vs monotone-nonlinear + empirical residual-bootstrap control")].iloc[0]
    r_all_mg = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Cross-replicate mean-strain gain (Half A -> Half B, cost < 0)")].iloc[0]
    r_all_cmg = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Control: monotone-nonlinear + within-cell residual bootstrap mean-strain gain")].iloc[0]
    r_mg_ex = rep_sum[(rep_sum["stratum"] == "all_replicate_matrices_N40_K14") & (rep_sum["metric"] == "Mean-strain gain excess vs monotone-nonlinear bootstrap control (extra cost < 0)")].iloc[0]
    ax_a.text(0.98, 0.025,
              f"r_mono: +{r_all_rm['mean']:.2f} vs +{r_all_rc['mean']:.2f} (P_w={r_rm_ex['p_wilcoxon']:.4f})\nWorst excess: {r_all_ex['mean']:+.3f} (P_w={r_all_ex['p_wilcoxon']:.2f})\nMean cost: {r_all_mg['mean']:+.3f} vs {r_all_cmg['mean']:+.3f} (P_w={r_mg_ex['p_wilcoxon']:.3f})",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.0,
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))
    ax_a.set_xlabel("Monotone-nonlinear bootstrap control", fontsize=7.5)
    ax_a.set_ylabel("Empirical cross-rep gain (Half A → B)", fontsize=7.5)
    ax_a.set_xlim(-0.045, 0.145)
    ax_a.set_ylim(-0.105, 0.145)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.0, handletextpad=0.25, borderpad=0.18)
    add_panel_label(ax_a, "A", dx=-0.24, dy=1.06)

    # Panel B: Exploratory OOS & normalized perturbation ladder (lexicographic LP, K=12 experimental species)
    ax_b = fig.add_subplot(gs[0, 1])
    ladder_data = [
        held_cl["delta_mix_excess_vs_null"].dropna().values,
        held_cl["loso_worst_gain"].dropna().values,
        held_cl["split50_worst_gain"].dropna().values,
        held_cl["noise05_worst_gain"].dropna().values,
        held_cl["noise10_worst_gain"].dropna().values,
    ]
    ladder_lbls = ["In-sample\nexcess", "Lex.\nLOSO", "Lex.\n50/50", "Pert.\nSD 0.05", "Pert.\nSD 0.10"]
    ladder_cols = ["#999999", "#0072B2", "#56B4E9", "#009E73", "#E69F00"]
    bp = ax_b.boxplot(ladder_data, positions=range(5), widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", linewidth=1.3))
    for patch, col in zip(bp["boxes"], ladder_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    rng = np.random.default_rng(17)
    for i, (vals, col) in enumerate(zip(ladder_data, ladder_cols)):
        ax_b.scatter(i + rng.uniform(-0.14, 0.14, size=len(vals)), vals, color=col, edgecolor="black", linewidth=0.35, s=15, zorder=4)
    ax_b.axhline(0.0, color="black", linestyle="--", linewidth=0.85)
    t_lw = get_t("LOSO CV worst-case unseen-strain gain (lexicographic LP)")
    t_s5 = get_t("50/50 split-strain CV worst-case gain (lexicographic LP)")
    t_n05 = get_t("Normalized perturbation SD=0.05 unperturbed-matrix gain")
    ax_b.text(0.97, 0.96,
              f"LOSO: {t_lw['mean']:+.3f} (P_w={t_lw['p_wilcoxon_or_corr']:.3f})\n50/50: {t_s5['mean']:+.3f} (P_w={t_s5['p_wilcoxon_or_corr']:.3f})\nSD 0.05: {t_n05['mean']:+.3f} (P_w={t_n05['p_wilcoxon_or_corr']:.3f})",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels(ladder_lbls, fontsize=6.5)
    ax_b.set_ylabel("Signed worst-case burden gain", fontsize=7.6)
    ax_b.set_ylim(-0.075, 0.135)
    add_panel_label(ax_b, "B", dx=-0.22, dy=1.06)

    # Panel C: Outer 50/50 Training m_cross_joint -> Disjoint Test Gain: Empirical vs Matched Random-GxG Null!
    ax_c = fig.add_subplot(gs[1, 0])
    sub50 = held_cl.dropna(subset=["split50_train_m_joint", "split50_worst_gain"])
    sub50_n = held_cl.dropna(subset=["split50_null_train_m_joint", "split50_null_worst_gain"])
    ax_c.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax_c.scatter(sub50_n["split50_null_train_m_joint"], sub50_n["split50_null_worst_gain"], s=32,
                 facecolors="none", edgecolors="#666666", linewidth=0.95, marker="^",
                 label="Random G×G null", zorder=3)
    for tm in ["Biotroph", "Hemibiotroph", "Necrotroph"]:
        sub = sub50[sub50["trophic_mode"] == tm]
        ax_c.scatter(sub["split50_train_m_joint"], sub["split50_worst_gain"], s=38, color=PAL_TROPHIC[tm],
                     edgecolor="white", linewidth=0.5, label=tm, zorder=4)
    xc = sub50["split50_train_m_joint"].values
    yc = sub50["split50_worst_gain"].values
    xn = sub50_n["split50_null_train_m_joint"].values
    yn = sub50_n["split50_null_worst_gain"].values
    x_hi = max(float(xc.max()), float(xn.max()))
    y_lo = min(float(yc.min()), float(yn.min()), -0.045)
    y_hi = max(float(yc.max()), float(yn.max()), 0.080)
    xs = np.linspace(0, x_hi * 1.04, 50)
    ax_c.plot(xs, np.polyval(np.polyfit(xc, yc, 1), xs), color="#222222", linestyle="--", linewidth=1.0, zorder=2)
    ax_c.plot(xs, np.polyval(np.polyfit(xn, yn, 1), xs), color="#777777", linestyle=":", linewidth=1.0, zorder=2)
    r_50_sp = get_t("Leakage-free outer 50/50 train m_cross_joint vs test worst_gain")
    r_50_null = get_t("Control: unstructured random-GxG outer 50/50 train m_cross_joint vs test worst_gain")
    ax_c.text(0.03, 0.96,
              f"Outer 50/50 (K = {int(r_50_sp['K_clusters'])} spp.):\nEmp.: ρ = +{r_50_sp['spearman_rho']:.2f} (P={r_50_sp['p_wilcoxon_or_corr']:.4f})\nNull: ρ = +{r_50_null['spearman_rho']:.2f} (P={r_50_null['p_wilcoxon_or_corr']:.4f})",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=6.0,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    ax_c.set_xlabel("Training-only margin m_cross,joint(A_tr)", fontsize=7.6)
    ax_c.set_ylabel("Disjoint 50% test worst-case gain", fontsize=7.6)
    ax_c.set_xlim(-0.015, x_hi * 1.12)
    ax_c.set_ylim(y_lo - 0.014, y_hi + 0.028)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.0, handletextpad=0.25, borderpad=0.18)
    add_panel_label(ax_c, "C", dx=-0.24, dy=1.06)

    # Panel D: Matched-subset Normalized vs Native non-negative buffering (exact same K=10 experimental species)
    ax_d = fig.add_subplot(gs[1, 1])
    sub_nat = held_cl.dropna(subset=["rel_buffering_native", "rel_buffering_norm_matched_nonneg"])
    for _, r in sub_nat.iterrows():
        col = PAL_TROPHIC[r["trophic_mode"]]
        y0 = r["rel_buffering_norm_matched_nonneg"] * 100.0
        y1 = r["rel_buffering_native"] * 100.0
        ax_d.plot([0, 1], [y0, y1], color=col, alpha=0.68, linewidth=1.1, zorder=2)
        ax_d.scatter([0, 1], [y0, y1], color=col, s=26, edgecolor="white", linewidth=0.4, zorder=3)
    mn0 = float(sub_nat["rel_buffering_norm_matched_nonneg"].mean()) * 100.0
    mn1 = float(sub_nat["rel_buffering_native"].mean()) * 100.0
    ax_d.plot([0, 1], [mn0, mn1], color="black", linewidth=2.2, zorder=5)
    ax_d.scatter([0, 1], [mn0, mn1], color="black", s=40, zorder=6)
    k_nat = len(sub_nat)
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels([f"Min–max [0, 1]\n(matched K = {k_nat})", f"Native ≥ 0 scale\n(matched K = {k_nat})"], fontsize=6.8)
    ax_d.set_xlim(-0.25, 1.25)
    ax_d.set_ylim(-1.0, 36.5)
    ax_d.set_ylabel("Relative minimax buffering (%)", fontsize=7.7)
    ax_d.text(0.96, 0.96, f"Matched K = {k_nat} species:\nNormalized: {mn0:.1f}%\nNative ≥ 0: {mn1:.1f}%\n(origin-shift identity)",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=6.3,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    add_panel_label(ax_d, "D", dx=-0.22, dy=1.06)

    save_fig(fig, "Figure2")


def make_figure3(all_df: pd.DataFrame, held_cl: pd.DataFrame, tests_df: pd.DataFrame, ut_rep: dict) -> None:
    """Monotone-link-adjusted residual modularity vs parametric curvature artefacts, nestedness divergence, and Barber identity (K=12 primary)."""
    fig = plt.figure(figsize=(6.25, 5.75))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.44, height_ratios=[1.05, 1.0])

    def get_t(met):
        return tests_df[(tests_df["scope"] == "heldout_primary_K12") & (tests_df["metric"] == met)].iloc[0]

    # Panel A: Published logistic-fit matrix (P. xanthii M11, excluded from primary analysis) vs Experimental Z. tritici
    sub_a = gs[0, 0].subgridspec(1, 2, wspace=0.26)
    ax_a1 = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[0, 1])

    df_m11 = pd.read_csv(ROOT / "data" / "processed" / "matrices" / "moury_M11.csv", index_col=0)
    M11 = lib.minmax_normalize(df_m11.to_numpy(dtype=float))
    r11 = np.argsort(-M11.sum(axis=1))
    c11 = np.argsort(-M11.sum(axis=0))
    m11_row = all_df[all_df["matrix_id"] == "moury_M11"].iloc[0]

    ax_a1.imshow(M11[np.ix_(r11, c11)], aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax_a1.set_title(f"M11 (published fit)\nz_log=+{m11_row['Q_signed_log05_z']:.1f} → z_m=0", fontsize=6.4, fontweight="bold", pad=4)
    ax_a1.set_xlabel("0 crossovers (model)", fontsize=6.6)
    ax_a1.set_ylabel("Hosts", fontsize=7.0)
    ax_a1.set_xticks([])
    ax_a1.set_yticks([])

    df_zt = pd.read_csv(ROOT / "data" / "processed" / "matrices" / "dutta_zt_virulence.csv", index_col=0)
    Mzt = lib.minmax_normalize(df_zt.to_numpy(dtype=float))
    fit_zt = lib.fit_monotone_additive_model(Mzt, max_iter=35)
    R_zt = fit_zt["resid_dc"]
    mod_zt = lib.compute_signed_residual_modularity(R_zt, seed=42, n_restarts=8)
    g_ord = np.lexsort((-R_zt.max(axis=1), mod_zt["g"]))
    h_ord = np.lexsort((-R_zt.max(axis=0), mod_zt["h"]))
    G_zt_s = R_zt[np.ix_(g_ord, h_ord)]
    vmax_z = float(np.max(np.abs(G_zt_s)))
    zt_row = all_df[all_df["matrix_id"] == "dutta_zt_virulence"].iloc[0]

    im2 = ax_a2.imshow(G_zt_s, aspect="auto", cmap="RdBu_r", vmin=-vmax_z, vmax=vmax_z)
    ax_a2.set_title(f"Z. tritici Γ_mono\nz_mono = +{zt_row['Q_mono_z']:.1f}", fontsize=6.6, fontweight="bold", pad=4)
    ax_a2.set_xlabel(f"{zt_row['host_cross_rate']*100:.0f}% crossovers", fontsize=6.6)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    cbar2 = fig.colorbar(im2, ax=ax_a2, fraction=0.075, pad=0.04)
    cbar2.ax.tick_params(labelsize=6.3)
    cbar2.set_label("Γ_mono", fontsize=6.8, labelpad=2)
    add_panel_label(ax_a1, "A", dx=-0.38, dy=1.24)

    # Panel B: ALL 4 SCALES (Linear, Log, Clipped-Logit, Monotone-Adjusted) — K=12 Empirical vs Identical-Pipeline Synthetic Controls
    ax_b = fig.add_subplot(gs[0, 1])
    xs4 = [0, 1, 2, 3]
    for _, r in held_cl.iterrows():
        col = PAL_TROPHIC[r["trophic_mode"]]
        ys = [r["Q_signed_resid_z"], r["Q_signed_log05_z"], r["Q_signed_logit_z"], r["Q_mono_z"]]
        ax_b.plot(xs4, ys, color=col, alpha=0.52, linewidth=0.95, zorder=2)
        ax_b.scatter(xs4, ys, color=col, s=18, edgecolor="white", linewidth=0.3, zorder=3)

    nl7 = ut_rep["UT2"]["noiseless_7links_identical_pipeline"]
    ctrl_specs = [
        ("pure_logistic", "Pure logistic", "--", "X"),
        ("pure_clip01", "Pure clip(a+b)", ":", "^"),
        ("pure_rank1", "Pure rank-1", "-.", "s"),
    ]
    for ckey, clbl, ls, mk in ctrl_specs:
        cd = nl7[ckey]
        y_ctrl = [cd["Q_signed_resid_z"], cd["Q_signed_log05_z"], cd["Q_signed_logit_z"], cd["Q_mono_z"]]
        ax_b.plot(xs4, y_ctrl, color="#555555", linestyle=ls, linewidth=1.15, marker=mk, markersize=4.5, label=clbl, zorder=5)

    means_4 = [
        float(held_cl["Q_signed_resid_z"].mean()),
        float(held_cl["Q_signed_log05_z"].mean()),
        float(held_cl["Q_signed_logit_z"].mean()),
        float(held_cl["Q_mono_z"].mean()),
    ]
    ax_b.plot(xs4, means_4, color="black", linewidth=2.2, marker="o", markersize=4.5, label="Emp. mean (K=12)", zorder=6)
    ax_b.axhline(1.96, color="#777777", linestyle=":", linewidth=0.8)
    ax_b.set_xticks(xs4)
    ax_b.set_xticklabels(["Linear", "Log\n(+0.05)", "Clip.\nlogit", "Mono.\nadj."], fontsize=6.6)
    ax_b.set_ylabel("Residual modularity z-score", fontsize=7.6)
    ax_b.set_xlim(-0.22, 3.22)
    ax_b.set_ylim(-2.5, 27.5)
    t_qm = get_t("Q_mono_z (monotone-link-adjusted residual modularity)")
    ax_b.text(0.98, 0.97,
              f"Q_mono (K=12): +{means_4[3]:.2f}\n(P_w={t_qm['p_wilcoxon_or_corr']:.3f}; gate=0)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.81), frameon=True, framealpha=0.96, fontsize=6.0, borderpad=0.18, handlelength=1.4)
    add_panel_label(ax_b, "B", dx=-0.22, dy=1.06)

    # Panel C: Nestedness metric divergence vs additive variance share (K=12)
    ax_c = fig.add_subplot(gs[1, 0])
    x_e = held_cl["eta2_main"].values
    r_wi = get_t("eta2_main vs WINE_tiebroken_raw")["spearman_rho"]
    r_wa = get_t("eta2_main vs WNODA_raw")["spearman_rho"]
    r_wf = get_t("eta2_main vs WNODF_standard_raw")["spearman_rho"]
    ax_c.scatter(x_e, held_cl["wine_raw"].values * 100.0, s=34, marker="o", color="#0072B2", edgecolor="white", linewidth=0.4, label=f"WINE_tb × 100 (ρ={r_wi:+.2f})", zorder=4)
    ax_c.scatter(x_e, held_cl["wnoda_raw"].values, s=30, marker="^", color="#D55E00", edgecolor="white", linewidth=0.4, label=f"WNODA (ρ={r_wa:+.2f})", zorder=4)
    ax_c.scatter(x_e, held_cl["wnodf_raw"].values, s=30, marker="s", color="#009E73", edgecolor="white", linewidth=0.4, label=f"Std. WNODF (ρ={r_wf:+.2f})", zorder=4)
    xs = np.linspace(0.40, 0.92, 40)
    ax_c.plot(xs, np.polyval(np.polyfit(x_e, held_cl["wine_raw"].values * 100.0, 1), xs), color="#0072B2", linestyle="--", linewidth=0.9)
    ax_c.plot(xs, np.polyval(np.polyfit(x_e, held_cl["wnodf_raw"].values, 1), xs), color="#009E73", linestyle=":", linewidth=0.9)
    ax_c.set_xlabel("Additive variance share (η² main)", fontsize=7.8)
    ax_c.set_ylabel("Nestedness index (0–100 scale)", fontsize=7.8)
    ax_c.set_xlim(0.36, 0.96)
    ax_c.set_ylim(-5, 118)
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.1, handletextpad=0.25, borderpad=0.20)
    add_panel_label(ax_c, "C", dx=-0.24, dy=1.06)

    # Panel D: Barber identity explanation — Q_raw_z vs Q_signed_resid_z (pre-specified paired test, K=12)
    ax_d = fig.add_subplot(gs[1, 1])
    for tm in ["Biotroph", "Hemibiotroph", "Necrotroph"]:
        sub = held_cl[held_cl["trophic_mode"] == tm]
        ax_d.scatter(sub["Q_raw_z"], sub["Q_signed_resid_z"], s=36, color=PAL_TROPHIC[tm],
                     edgecolor="white", linewidth=0.5, label=tm, zorder=4)
    ax_d.plot([-2, 14], [-2, 14], color="#333333", linestyle="--", linewidth=0.9, zorder=2)
    ax_d.axhline(1.96, color="#888888", linestyle=":", linewidth=0.75)
    ax_d.axvline(1.96, color="#888888", linestyle=":", linewidth=0.75)
    t_h2p = get_t("Q_signed_resid_z minus Q_raw_z (pre-specified paired)")
    ax_d.text(0.04, 0.96, f"Pre-specified paired:\nΔz = {t_h2p['mean']:+.2f} (med {t_h2p['median']:+.2f})\nP = {t_h2p['p_sign_flip']:.2f} (NS)\nBarber B = γ − αβ/μ",
              transform=ax_d.transAxes, ha="left", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))
    ax_d.set_xlabel("Raw Barber modularity (Q_raw z)", fontsize=7.8)
    ax_d.set_ylabel("Linear residual modularity (z_lin)", fontsize=7.8)
    ax_d.set_xlim(-2.5, 13.5)
    ax_d.set_ylim(-2.5, 14.5)
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2, handletextpad=0.25, borderpad=0.18)
    add_panel_label(ax_d, "D", dx=-0.22, dy=1.06)

    save_fig(fig, "Figure3")


def make_figure4(all_df: pd.DataFrame, held_cl: pd.DataFrame, curves_df: pd.DataFrame, phage_rep: pd.DataFrame, tests_df: pd.DataFrame) -> None:
    """Matched-budget threshold instability vs additive+noise null, virulence-breadth decomposition, and ecological stratification (K=12 primary)."""
    fig = plt.figure(figsize=(6.25, 5.80))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.44, width_ratios=[1.12, 1.0])

    def get_t(met):
        return tests_df[(tests_df["scope"] == "heldout_primary_K12") & (tests_df["metric"] == met)].iloc[0]

    # Panel A: Threshold strip across N=39 experimental held-out matrices (matched-budget N=200 Curveball p<=0.025)
    ax_a = fig.add_subplot(gs[0, 0])
    held_m = all_df[(all_df["split"] == "heldout") & (all_df["data_origin_type"] != "main_effect_logistic_fit_published")].sort_values(
        ["any_classification_flip_p025", "parasite_cluster", "matrix_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    n_tot = len(held_m)
    thetas = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    code_map = {"NE": 0, "Non-significant": 1, "Nested": 2, "Modular": 3, "Compound": 4}
    grid = np.zeros((n_tot, len(thetas)), dtype=int)
    c_lookup = curves_df.set_index(["matrix_id", "theta"])["regime_p025"].to_dict()
    for i, r in held_m.iterrows():
        for j, th in enumerate(thetas):
            grid[i, j] = code_map.get(c_lookup.get((r["matrix_id"], th), "NE"), 0)

    cmap = ListedColormap([PAL_REGIME["NE"], PAL_REGIME["Non-significant"], PAL_REGIME["Nested"], PAL_REGIME["Modular"], PAL_REGIME["Compound"]])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    ax_a.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax_a.set_xticks(range(len(thetas)))
    ax_a.set_xticklabels([f"{t:.1f}" for t in thetas], fontsize=6.5)
    ax_a.set_xlabel("Binarization threshold (θ)", fontsize=7.8)

    tick_pos = [0, 6, 12, 18, 24, 31, 37]
    tick_sps = [held_m.loc[i, "parasite_cluster"] for i in tick_pos]
    raw_lbls = [short_species(s) for s in tick_sps]
    lbl_counts = pd.Series(raw_lbls).value_counts()
    tick_lbls = []
    for row_i, lbl in zip(tick_pos, raw_lbls):
        if lbl_counts[lbl] > 1:
            grp_tag = "flip" if bool(held_m.loc[row_i, "any_classification_flip_p025"]) else "static"
            cand = f"{lbl} ({grp_tag})"
            if cand in tick_lbls:
                mid_short = str(held_m.loc[row_i, "matrix_id"]).replace("moury_", "")
                cand = f"{lbl} ({mid_short})"
            tick_lbls.append(cand)
        else:
            tick_lbls.append(lbl)
    assert len(set(tick_lbls)) == len(tick_lbls), f"Duplicate Figure 4A y-tick labels: {tick_lbls}"
    ax_a.set_yticks(tick_pos)
    ax_a.set_yticklabels(tick_lbls, fontsize=6.1)
    for tl, sp in zip(ax_a.get_yticklabels(), tick_sps):
        if sp not in ("Potato virus Y", "Tobacco etch virus"):
            tl.set_fontstyle("italic")
    n_flip = int(held_m["any_classification_flip_p025"].sum())
    ax_a.axhline(n_flip - 0.5, color="black", linestyle="-", linewidth=1.1)
    ax_a.text(8.72, max(1.5, n_flip / 2.0), f"Flip\n{n_flip}/{n_tot}", va="center", ha="left", fontsize=6.3, fontweight="bold")
    ax_a.text(8.72, n_flip + (n_tot - n_flip) / 2.0, f"Static\n{n_tot-n_flip}/{n_tot}", va="center", ha="left", fontsize=6.3, color="#555555")
    handles = [
        Patch(facecolor=PAL_REGIME["Nested"], edgecolor="#666666", label="Nested"),
        Patch(facecolor=PAL_REGIME["Modular"], edgecolor="#666666", label="Modular"),
        Patch(facecolor=PAL_REGIME["Non-significant"], edgecolor="#666666", label="Non-sig."),
        Patch(facecolor=PAL_REGIME["NE"], edgecolor="#999999", label="NE"),
    ]
    ax_a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=4, frameon=False, fontsize=6.0, columnspacing=0.45, handlelength=0.8)
    add_panel_label(ax_a, "A", dx=-0.42, dy=1.12)

    # Panel B: Observed vs MATCHED-BUDGET additive+noise null z-spans across K=12 held-out species
    ax_b = fig.add_subplot(gs[0, 1])
    pos_b = [0.0, 0.85, 2.0, 2.85]
    vals_b = [
        held_cl["z_nodf_span"].dropna().values,
        held_cl["z_nodf_span_null_mean"].dropna().values,
        held_cl["z_Q_span"].dropna().values,
        held_cl["z_Q_span_null_mean"].dropna().values,
    ]
    cols_b = ["#0072B2", "#A6CEE3", "#D55E00", "#FDBF6F"]
    bp_b = ax_b.boxplot(vals_b, positions=pos_b, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.2))
    for patch, col in zip(bp_b["boxes"], cols_b):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    rng = np.random.default_rng(19)
    for px, vs, col in zip(pos_b, vals_b, cols_b):
        ax_b.scatter(px + rng.uniform(-0.12, 0.12, size=len(vs)), vs, color=col, edgecolor="black", linewidth=0.35, s=14, zorder=4)
    ax_b.axhline(1.96, color="#444444", linestyle=":", linewidth=0.8)
    t_zn = get_t("z_nodf_span excess vs matched-budget additive+noise null")
    t_zq = get_t("z_Q_span excess vs matched-budget additive+noise null")
    ax_b.text(0.97, 0.96, f"Matched-budget excess:\nNODF {t_zn['mean']:+.2f} (P = {t_zn['p_sign_flip']:.3f})\nMod. Q {t_zq['mean']:+.2f} (P = {t_zq['p_sign_flip']:.2f})",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.2,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_b.set_xticks(pos_b)
    ax_b.set_xticklabels(["NODF\nObs", "NODF\nNull", "Q\nObs", "Q\nNull"], fontsize=6.6)
    ax_b.set_ylabel("Threshold z-score span", fontsize=7.8)
    ax_b.set_ylim(-0.3, 12.2)
    add_panel_label(ax_b, "B", dx=-0.22, dy=1.06)

    # Panel C: Virulence-breadth covariance decomposition + threshold-free trade-off (K=12)
    ax_c = fig.add_subplot(gs[1, 0])
    comps = [
        ("Raw r", held_cl["r_breadth_vir_raw"].values, "#555555"),
        ("c(β)\nmain", held_cl["c_beta_contrib"].values, "#D55E00"),
        ("c(α)\nhost", held_cl["c_alpha_contrib"].values, "#0072B2"),
        ("c(γ)\nresid", held_cl["c_gamma_contrib"].values, "#009E73"),
        ("Δr_adj\n(θ=0.5)", held_cl["delta_r_breadth_gamma_adj"].values, "#E69F00"),
        ("Δr_tf\n(peak)", held_cl["delta_r_tf_peak_gamma_adj"].values, "#CC79A7"),
    ]
    x_c = np.arange(len(comps))
    means_c = [float(np.mean(c[1])) for c in comps]
    ses_c = [float(np.std(c[1], ddof=1) / np.sqrt(len(c[1]))) for c in comps]
    ax_c.axhline(0.0, color="black", linewidth=0.75)
    ax_c.axvline(3.5, color="#888888", linestyle="--", linewidth=0.75)
    ax_c.bar(x_c, means_c, yerr=ses_c, capsize=2.5, width=0.58, color=[c[2] for c in comps],
             alpha=0.75, edgecolor="black", linewidth=0.45, zorder=3)
    for i, (_, vs, col) in enumerate(comps):
        ax_c.scatter(i + rng.uniform(-0.14, 0.14, size=len(vs)), vs, color=col, edgecolor="black", linewidth=0.3, s=13, zorder=4)
    t_tf = get_t("delta_r_tf_peak_gamma_adj (threshold-free null-calibrated)")
    ax_c.text(0.97, 0.96, f"c(β) > 0: 12/12 (P = 0.00049)\nΔr_tf = {t_tf['mean']:+.3f} (P = {t_tf['p_sign_flip']:.3f})",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=6.2,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([c[0] for c in comps], fontsize=6.2)
    ax_c.set_ylabel("Breadth–virulence correlation", fontsize=7.8)
    ax_c.set_ylim(-1.85, 2.85)
    add_panel_label(ax_c, "C", dx=-0.24, dy=1.06)

    # Panel D: Trophic stratification (all K=16 experimental plant species) + PAO1 phage lines
    ax_d = fig.add_subplot(gs[1, 1])
    all_plant_cl = pd.read_csv(ROOT / "results" / "all_plant_cluster_summary.csv")
    n_bio = int((all_plant_cl["trophic_mode"] == "Biotroph").sum())
    n_hem = int((all_plant_cl["trophic_mode"] == "Hemibiotroph").sum())
    n_nec = int((all_plant_cl["trophic_mode"] == "Necrotroph").sum())
    grps = [
        (f"Biotroph\n(K={n_bio})", all_plant_cl[all_plant_cl["trophic_mode"] == "Biotroph"]),
        (f"Hemi-\nbiotroph\n(K={n_hem})", all_plant_cl[all_plant_cl["trophic_mode"] == "Hemibiotroph"]),
        (f"Necro-\ntroph\n(K={n_nec})", all_plant_cl[all_plant_cl["trophic_mode"] == "Necrotroph"]),
        ("PAO1\n14/1\n(3 lines)", phage_rep[phage_rep["phage_lineage"] == "Phage 14/1"]),
        ("PAO1\nLUZ19\n(3 lines)", phage_rep[phage_rep["phage_lineage"] == "Phage LUZ19"]),
    ]
    x_d = np.arange(len(grps))
    w = 0.36
    buf_m = [float(g[1]["rel_buffering"].mean()) * 100.0 for g in grps]
    buf_se = [float(g[1]["rel_buffering"].std(ddof=1) / np.sqrt(len(g[1]))) * 100.0 for g in grps]
    loso_m = [float(g[1]["loso_worst_gain"].mean()) * 100.0 for g in grps]
    loso_se = [float(g[1]["loso_worst_gain"].std(ddof=1) / np.sqrt(len(g[1]))) * 100.0 for g in grps]
    ax_d.axhline(0.0, color="black", linewidth=0.75)
    ax_d.axvline(2.5, color="#888888", linestyle="--", linewidth=0.75)
    ax_d.bar(x_d - w / 2, buf_m, yerr=buf_se, width=w, capsize=2.2, color="#D55E00", alpha=0.80, edgecolor="black", linewidth=0.45, label="In-sample buf. (%)")
    ax_d.bar(x_d + w / 2, loso_m, yerr=loso_se, width=w, capsize=2.2, color="#0072B2", alpha=0.80, edgecolor="black", linewidth=0.45, label="Lex. LOSO (×100)")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([g[0] for g in grps], fontsize=6.1)
    ax_d.set_ylabel("Buffering (%) / LOSO gain (×100)", fontsize=7.5)
    ax_d.set_ylim(-2.5, 48.0)
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.1, borderpad=0.18)
    ax_d.text(0.97, 0.96, "Plant trophic KW:\nP ≥ 0.40\nSingle-host PAO1 →",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
    add_panel_label(ax_d, "D", dx=-0.22, dy=1.06)

    save_fig(fig, "Figure4")


def audit_figure_pdfs() -> dict:
    report = {}
    for idx in range(1, 5):
        stem = f"Figure{idx}"
        pdf_p = FIG_DIR / f"{stem}.pdf"
        png_p = FIG_DIR / f"{stem}.png"
        doc = fitz.open(pdf_p)
        page = doc[0]
        w_in = page.rect.width / 72.0
        h_in = page.rect.height / 72.0
        panel_fonts = {}
        min_font = 999.0
        min_span_txt = ""
        for blk in page.get_text("dict")["blocks"]:
            for line in blk.get("lines", []):
                for sp in line.get("spans", []):
                    txt = sp["text"].strip()
                    sz = float(sp["size"])
                    if not txt:
                        continue
                    if sz < min_font:
                        min_font = sz
                        min_span_txt = txt
                    if txt in {"A", "B", "C", "D"} and sz >= 12.0:
                        panel_fonts[txt] = {"size": round(sz, 2), "font": sp["font"]}
        doc.close()
        ok = (w_in <= 6.50) and (min_font >= 6.0) and (len(panel_fonts) == 4) and all(abs(v["size"] - 14.0) <= 0.3 for v in panel_fonts.values())
        report[stem] = {
            "width_in": round(w_in, 3),
            "height_in": round(h_in, 3),
            "min_font_pt": round(min_font, 2),
            "min_font_text": min_span_txt,
            "panel_letters": panel_fonts,
            "png_exists": png_p.exists(),
            "pass": ok,
        }
        print(f"[AUDIT] {stem}: {w_in:.2f}x{h_in:.2f} in | min_font={min_font:.2f} pt ('{min_span_txt}') | panels={panel_fonts} | pass={ok}")
    (FIG_DIR / "figure_pdf_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    all_df = pd.read_csv(ROOT / "results" / "all_matrices_metrics.csv")
    held_cl = pd.read_csv(ROOT / "results" / "heldout_cluster_summary.csv")
    curves_df = pd.read_csv(ROOT / "results" / "threshold_curves_all.csv")
    tests_df = pd.read_csv(ROOT / "results" / "confirmatory_hypothesis_tests.csv")
    phage_cl = pd.read_csv(ROOT / "results" / "auxiliary_phage_summary.csv")
    phage_rep = pd.read_csv(ROOT / "results" / "auxiliary_phage_by_replicate_line.csv")
    rep_df = pd.read_csv(ROOT / "results" / "replicate_split_matrices.csv")
    rep_sum = pd.read_csv(ROOT / "results" / "replicate_split_summary_tests.csv")
    ut_rep = json.loads((ROOT / "results" / "unit_test_report.json").read_text(encoding="utf-8"))

    make_figure1(all_df, held_cl, phage_cl, tests_df)
    make_figure2(held_cl, tests_df, rep_df, rep_sum)
    make_figure3(all_df, held_cl, tests_df, ut_rep)
    make_figure4(all_df, held_cl, curves_df, phage_rep, tests_df)
    rep = audit_figure_pdfs()
    assert all(v["pass"] for v in rep.values()), f"Figure PDF audit failed: {rep}"
    print("ALL 4 v4 FIGURES GENERATED AND PASSED PYMUPDF FONT/GEOMETRY AUDIT.")


if __name__ == "__main__":
    main()
