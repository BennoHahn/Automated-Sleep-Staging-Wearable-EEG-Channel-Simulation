"""Publication Plotting Suite for Cross-Dataset SHHS1 Transfer & Fine-Tuning (`src/evaluation/transfer_plots.py`).

Adheres strictly to `docs/SCIENTIFIC_FIGURE_GUIDELINES.md` and `AGENTS.md`:
- Group-First (WSC Core, WSC Midline, Dreem DOD-H Healthy, Dreem DOD-O OSA) -> AASM Sensor Priority ordering.
- Claus O. Wilke (2019) Cleveland dot/forest plots (no truncated bar charts).
- Bang Wong (2011) Okabe–Ito colorblind-safe palette + redundant marker shapes.
- Crameri et al. (2020) perceptually uniform sequential (`YlGnBu`, `Blues`) and zero-centered diverging (`RdBu`) colormaps.
- Explicit `N = <subject count>` on all cohort headers and confusion-matrix subplot titles.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.evaluation.figure_style import (
    OKABE_ITO,
    TOPOLOGY_COLORS,
    apply_publication_rcparams,
    classify_channel_topology,
    cohort_and_aasm_sort_key,
    despine_axes,
    is_mastoid_free_channel,
)

GROUP_DISPLAY_NAMES = {
    "wsc_core": "WSC Core Healthy (Visits 1–4)",
    "wsc_extended": "WSC Midline Healthy (Visit 4, N = 28)",
    "dod-h": "Dreem DOD-H Healthy (N = 25)",
    "dod-o": "Dreem DOD-O Sleep Apnea (N = 55)",
}


def sort_transfer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows deterministically by Cohort Group (primary) -> AASM Sensor Priority (secondary)."""
    if df.empty:
        return df
    keys = [
        cohort_and_aasm_sort_key(str(g), str(ch))
        for g, ch in zip(df["Target_Group"], df["Channel"])
    ]
    out = df.copy()
    out["_sort_g"] = [k[0] for k in keys]
    out["_sort_a"] = [k[1] for k in keys]
    out["_sort_c"] = [k[2] for k in keys]
    out = out.sort_values(["_sort_g", "_sort_a", "_sort_c", "Source_Model"]).drop(
        columns=["_sort_g", "_sort_a", "_sort_c"]
    )
    return out.reset_index(drop=True)


def _draw_multimodel_cleveland_panel(
    ax: Any,
    panel_targets: list[dict[str, Any]],
    panel_title: str,
    xlim: tuple[float, float] = (0.20, 0.96),
) -> None:
    """Plot paired C4-A1 Zero-Shot, C3-A2 Zero-Shot, (optional Fine-Tuned), and Scratch baseline per target row."""
    n_rows = len(panel_targets)
    if n_rows == 0:
        ax.set_visible(False)
        return

    y_positions = np.arange(n_rows)[::-1]
    y_labels: list[str] = []
    prev_grp = None
    grp_headers: list[tuple[str, float]] = []

    for idx, item in enumerate(panel_targets):
        grp = item["group_label"]
        if prev_grp is not None and grp != prev_grp:
            sep_y = (y_positions[idx - 1] + y_positions[idx]) / 2.0
            ax.axhline(sep_y, color="#94A3B8", linestyle="-", lw=1.0, alpha=0.7, zorder=1)
        if grp != prev_grp:
            grp_headers.append((grp, y_positions[idx]))
        prev_grp = grp
        y_labels.append(item["row_label"])

    for yi in y_positions:
        ax.axhline(yi, color="#E2E8F0", linestyle=":", lw=0.75, zorder=0)

    ax.axvline(0.70, color="#CBD5E1", linestyle="--", lw=0.9, zorder=1)

    for yi, item in zip(y_positions, panel_targets):
        # Scratch reference (open dark circle)
        if item.get("scratch_f1") is not None and not np.isnan(item["scratch_f1"]):
            ax.plot(
                item["scratch_f1"], yi,
                marker="o", markersize=6.2, markerfacecolor="white",
                markeredgecolor=OKABE_ITO["charcoal"], markeredgewidth=1.4, zorder=4,
            )

        # SHHS1 C3-A2 Zero-Shot (Sky-blue square, slightly offset -0.13 vertically)
        if item.get("c3_mean") is not None:
            m3, s3 = item["c3_mean"], item.get("c3_std", 0.0)
            ax.errorbar(
                m3, yi - 0.13, xerr=s3, fmt="none", ecolor=OKABE_ITO["sky_blue"],
                elinewidth=1.4, capsize=2.4, alpha=0.9, zorder=3,
            )
            ax.plot(
                m3, yi - 0.13, marker="s", markersize=5.4,
                color=OKABE_ITO["sky_blue"], markeredgecolor="#0F172A", markeredgewidth=0.6, zorder=5,
            )

        # SHHS1 C4-A1 Zero-Shot (Okabe-Ito Blue circle, slightly offset +0.13 vertically)
        if item.get("c4_mean") is not None:
            m4, s4 = item["c4_mean"], item.get("c4_std", 0.0)
            ax.errorbar(
                m4, yi + 0.13, xerr=s4, fmt="none", ecolor=OKABE_ITO["blue"],
                elinewidth=1.6, capsize=2.6, alpha=0.95, zorder=3,
            )
            ax.plot(
                m4, yi + 0.13, marker="o", markersize=6.0,
                color=OKABE_ITO["blue"], markeredgecolor="white", markeredgewidth=0.8, zorder=6,
            )

        # Optional Fine-Tuned marker (Bluish-green triangle)
        if item.get("ft_mean") is not None:
            mf, sf = item["ft_mean"], item.get("ft_std", 0.0)
            ax.errorbar(
                mf, yi, xerr=sf, fmt="none", ecolor=OKABE_ITO["bluish_green"],
                elinewidth=1.7, capsize=2.6, zorder=4,
            )
            ax.plot(
                mf, yi, marker="^", markersize=6.8,
                color=OKABE_ITO["bluish_green"], markeredgecolor="white", markeredgewidth=0.8, zorder=7,
            )

        # Direct compact annotation on right for primary C4-A1 (and C3-A2)
        vals_present = [
            v for v in (
                (item.get("c4_mean") or 0) + (item.get("c4_std") or 0),
                (item.get("c3_mean") or 0) + (item.get("c3_std") or 0),
                item.get("scratch_f1") or 0,
                (item.get("ft_mean") or 0) + (item.get("ft_std") or 0),
            ) if v > 0
        ]
        if vals_present and item.get("c4_mean") is not None:
            tx = min(max(vals_present) + 0.012, xlim[1] - 0.17)
            c4_txt = f"C4:{item['c4_mean']:.3f}"
            c3_txt = f" | C3:{item['c3_mean']:.3f}" if item.get("c3_mean") is not None else ""
            ax.text(tx, yi, f"{c4_txt}{c3_txt}", va="center", ha="left", fontsize=6.9, color="#1E293B")

    for g_lbl, y_top in grp_headers:
        ax.text(
            xlim[0] + 0.008, y_top + 0.36, g_lbl,
            fontsize=7.0, fontweight="bold", color="#334155", va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F1F5F9", ec="#CBD5E1", lw=0.6), zorder=8,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=7.9, fontweight="bold")
    ax.set_ylim(-0.7, n_rows - 0.15)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Macro-F1 (mean ± SD across 10 SHHS1 fold models)")
    ax.set_title(panel_title, loc="left", color="#0F172A", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    despine_axes(ax)


def plot_zeroshot_vs_scratch_forest(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 1: Two-panel Cleveland forest plot comparing SHHS1 C4-A1 & C3-A2 Zero-Shot vs. Scratch CV."""
    apply_publication_rcparams()
    df = sort_transfer_dataframe(summary_df)

    # Pivot per (Target_Group, Target_Key)
    targets_by_panel: dict[str, list[dict[str, Any]]] = {"dreem": [], "wsc": []}
    seen_order: list[tuple[str, str]] = []
    for _, r in df.iterrows():
        key = (str(r["Target_Group"]), str(r["Target_Config"]))
        if key not in seen_order:
            seen_order.append(key)

    for grp, tcfg in seen_order:
        sub = df[(df["Target_Group"] == grp) & (df["Target_Config"] == tcfg)]
        r0 = sub.iloc[0]
        ch = str(r0["Channel"])
        nom = " [No-M]" if is_mastoid_free_channel(ch) else ""
        n_subj = int(r0["N_Subjects"])

        c4_row = sub[sub["Source_Model"] == "single_eeg_c4"]
        c3_row = sub[sub["Source_Model"] == "single_eeg_c3"]

        entry = {
            "group_label": GROUP_DISPLAY_NAMES.get(grp, grp),
            "row_label": f"{ch}{nom} (N={n_subj})",
            "c4_mean": float(c4_row["Model10_Macro_F1_Mean"].iloc[0]) if not c4_row.empty else None,
            "c4_std": float(c4_row["Model10_Macro_F1_SD"].iloc[0]) if not c4_row.empty else 0.0,
            "c3_mean": float(c3_row["Model10_Macro_F1_Mean"].iloc[0]) if not c3_row.empty else None,
            "c3_std": float(c3_row["Model10_Macro_F1_SD"].iloc[0]) if not c3_row.empty else 0.0,
            "scratch_f1": float(r0["Scratch_Pooled_Macro_F1"]) if pd.notna(r0.get("Scratch_Pooled_Macro_F1")) else None,
            "ft_mean": float(r0["Finetuned_Macro_F1_Mean"]) if pd.notna(r0.get("Finetuned_Macro_F1_Mean")) else None,
            "ft_std": float(r0["Finetuned_Macro_F1_SD"]) if pd.notna(r0.get("Finetuned_Macro_F1_SD")) else 0.0,
        }
        panel_key = "wsc" if grp.startswith("wsc") else "dreem"
        targets_by_panel[panel_key].append(entry)

    all_vals = df["Model10_Macro_F1_Mean"].dropna().tolist()
    xmin = max(0.10, min(all_vals + [0.32]) - 0.08) if all_vals else 0.20

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.46}
    )
    _draw_multimodel_cleveland_panel(
        ax1, targets_by_panel["dreem"],
        "A. Dreem Separated Cohorts (DOD-H Healthy vs. DOD-O OSA → AASM Order)",
        xlim=(xmin, 1.04),
    )
    _draw_multimodel_cleveland_panel(
        ax2, targets_by_panel["wsc"],
        "B. Wisconsin Sleep Cohort (Core & Midline → AASM Order)",
        xlim=(xmin, 1.04),
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color=OKABE_ITO["blue"], lw=1.6, markersize=6.2, markeredgecolor="white",
               label="SHHS1 1-Ch C4-A1 Zero-Shot (mean ± 10-model SD)"),
        Line2D([0], [0], marker="s", color=OKABE_ITO["sky_blue"], lw=1.4, markersize=5.6, markeredgecolor="#0F172A",
               label="SHHS1 1-Ch C3-A2 Zero-Shot (mean ± 10-model SD)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=OKABE_ITO["charcoal"],
               markeredgewidth=1.4, markersize=6.2, label="In-Domain Trained From Scratch (10-Fold Pooled Macro-F1)"),
    ]
    if "Finetuned_Macro_F1_Mean" in df.columns and df["Finetuned_Macro_F1_Mean"].notna().any():
        legend_handles.append(
            Line2D([0], [0], marker="^", color=OKABE_ITO["bluish_green"], lw=1.6, markersize=6.8, markeredgecolor="white",
                   label="80%-WSC Fine-Tuned Model (10-Fold Test Macro-F1 ± SD)")
        )

    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.055),
        ncol=2 if len(legend_handles) > 3 else 3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_transfer_stage_and_delta_heatmap(
    summary_df: pd.DataFrame,
    source_model: str,
    out_path: Path,
) -> Path:
    """Figure 2: Per-stage F1 sequential heatmap + zero-centered diverging Δ(Zero-Shot − Scratch) column."""
    apply_publication_rcparams()
    sub = sort_transfer_dataframe(summary_df[summary_df["Source_Model"] == source_model].copy())
    if sub.empty:
        return out_path

    row_labels: list[str] = []
    grp_breaks: list[float] = []
    prev_grp = None
    prefix_map = {
        "wsc_core": "WSC Core",
        "wsc_extended": "WSC Midline",
        "dod-h": "DOD-H Healthy",
        "dod-o": "DOD-O OSA",
    }
    for idx, (_, r) in enumerate(sub.iterrows()):
        grp = str(r["Target_Group"])
        if prev_grp is not None and grp != prev_grp:
            grp_breaks.append(idx - 0.5)
        prev_grp = grp
        ch = str(r["Channel"])
        nom = " [No-M]" if is_mastoid_free_channel(ch) else ""
        row_labels.append(f"{prefix_map.get(grp, grp)} | {ch}{nom} (N={int(r['N_Subjects'])})")

    stage_cols = ["F1_Wake", "F1_N1", "F1_N2", "F1_N3", "F1_REM", "Ensemble_Macro_F1", "Ensemble_Kappa"]
    mat_main = sub[stage_cols].to_numpy(dtype=np.float64)
    deltas = sub["Delta_vs_Scratch_Macro_F1"].to_numpy(dtype=np.float64)

    fig, (ax_main, ax_delta) = plt.subplots(
        1, 2, figsize=(11.2, max(6.2, 0.33 * len(sub) + 1.4)),
        sharey=True, gridspec_kw={"width_ratios": [7.0, 1.35], "wspace": 0.05},
    )

    im1 = ax_main.imshow(mat_main, cmap="YlGnBu", aspect="auto", vmin=0.15, vmax=0.92)
    ax_main.set_xticks(range(len(stage_cols)))
    ax_main.set_xticklabels(
        ["Wake F1", "N1 F1", "N2 F1", "N3 F1", "REM F1", "Ensemble\nMacro-F1", "Ensemble\nCohen's κ"],
        fontsize=8.4, fontweight="bold",
    )
    ax_main.xaxis.tick_top()
    ax_main.set_yticks(range(len(row_labels)))
    ax_main.set_yticklabels(row_labels, fontsize=8.0, fontweight="bold")
    ax_main.axvline(4.5, color="#0F172A", lw=1.5)
    for b in grp_breaks:
        ax_main.axhline(b, color="#0F172A", lw=1.5)

    for i in range(mat_main.shape[0]):
        for j in range(mat_main.shape[1]):
            v = mat_main[i, j]
            col = "white" if v >= 0.62 else "#0F172A"
            ax_main.text(j, i, f"{v:.3f}", ha="center", va="center", color=col,
                         fontsize=7.7, fontweight="bold" if j >= 5 else "normal")

    # Right column: zero-centered diverging Δ Macro-F1 (Crameri et al., 2020)
    valid_d = deltas[~np.isnan(deltas)]
    max_abs = max(0.15, float(np.max(np.abs(valid_d))) if len(valid_d) else 0.25)
    norm_div = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    im2 = ax_delta.imshow(deltas.reshape(-1, 1), cmap="RdBu", norm=norm_div, aspect="auto")
    ax_delta.set_xticks([0])
    ax_delta.set_xticklabels(["Δ Macro-F1\n(ZS − Scratch)"], fontsize=8.3, fontweight="bold")
    ax_delta.xaxis.tick_top()
    for b in grp_breaks:
        ax_delta.axhline(b, color="#0F172A", lw=1.5)

    for i, dv in enumerate(deltas):
        if np.isnan(dv):
            ax_delta.text(0, i, "N/A", ha="center", va="center", fontsize=7.5, color="#64748B")
        else:
            col = "white" if abs(dv) >= 0.58 * max_abs else "#0F172A"
            ax_delta.text(0, i, f"{dv:+.3f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=col)

    cbar = fig.colorbar(im1, ax=[ax_main, ax_delta], fraction=0.024, pad=0.02)
    cbar.set_label("Zero-Shot Score (F1 / κ)", fontsize=8.5)

    src_lbl = "SHHS1 C4-A1 (Primary Central)" if "c4" in source_model else "SHHS1 C3-A2 (Secondary Central)"
    fig.suptitle(
        f"Zero-Shot Cross-Dataset Per-Stage F1 & Scratch Comparison — Source: {src_lbl}\n"
        "(Ordered by Cohort Group → AASM Sensor Priority; [No-M] = Mastoid-Free Wearable)",
        y=1.03, fontsize=10.6, fontweight="bold", color="#0F172A",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_cohort_confusion_matrix_grid(
    entries: list[dict[str, Any]],
    suptitle: str,
    out_path: Path,
    max_cols: int = 4,
) -> Path:
    """Plot a centered multi-panel grid of row-normalized confusion matrices ordered by AASM priority."""
    apply_publication_rcparams()
    if not entries:
        return out_path

    entries_sorted = sorted(
        entries,
        key=lambda e: cohort_and_aasm_sort_key(e.get("target_group", ""), e.get("channel", "")),
    )
    n = len(entries_sorted)
    ncols = min(max_cols, n)
    nrows = math.ceil(n / ncols)

    fig = plt.figure(figsize=(3.85 * ncols, 3.8 * nrows))
    gs = gridspec.GridSpec(nrows, ncols * 2, figure=fig, hspace=0.40, wspace=0.52)
    stages = ["Wake", "N1", "N2", "N3", "REM"]

    idx = 0
    for r in range(nrows):
        rem = min(ncols, n - idx)
        offset = ncols - rem  # Centers incomplete bottom row cleanly!
        for c_i in range(rem):
            e = entries_sorted[idx]
            idx += 1
            ax = fig.add_subplot(gs[r, offset + 2 * c_i : offset + 2 * c_i + 2])
            cm = np.asarray(e["mean_cm_norm"], dtype=np.float64) * 100.0
            sd = np.asarray(e["std_cm_norm"], dtype=np.float64) * 100.0

            ax.imshow(cm, cmap="Blues", vmin=0, vmax=92)
            for sp in ("top", "right", "left", "bottom"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color("#94A3B8")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(stages, fontsize=8.0)
            ax.set_yticklabels(stages, fontsize=8.0)
            ax.set_xlabel("Predicted Stage", fontsize=8.2)
            ax.set_ylabel("True PSG Stage", fontsize=8.2)

            nom = " [No-M]" if is_mastoid_free_channel(e["channel"]) else ""
            ax.set_title(
                f"{e['channel']}{nom}  (N = {e['n_subjects']})\n"
                f"ACC={e['acc']*100:.1f}% | κ={e['kappa']:.3f} | MF1={e['macro_f1']:.3f}",
                fontsize=8.9, fontweight="bold", pad=6, color="#0F172A",
            )

            for i in range(5):
                for j in range(5):
                    v = cm[i, j]
                    s = sd[i, j]
                    col = "white" if v >= 48 else "#0F172A"
                    fw = "bold" if i == j else "normal"
                    txt = f"{v:.1f}%\n±{s:.1f}" if (v >= 3.8 or i == j) else f"{v:.1f}%"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.7, color=col, fontweight=fw)

    fig.suptitle(suptitle, fontsize=12.0, fontweight="bold", color="#0F172A", y=0.99 if nrows > 1 else 1.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
