"""Publication Figure Style, Colorblind-Safe Palettes & AASM Channel Ordering (`src/evaluation/figure_style.py`).

Implements the project's scientific visualization standards (see `docs/SCIENTIFIC_FIGURE_GUIDELINES.md`
and `AGENTS.md`):
1. Rougier et al. (2014), PLOS Comput. Biol. — decluttered axes, despined top/right borders, direct labels.
2. Claus O. Wilke (2019), Fundamentals of Data Visualization — Cleveland dot/forest plots for zoomed
   metric ranges (never truncated bar charts), domain-structured category ordering.
3. Bang Wong (2011), Nature Methods — Okabe–Ito colorblind-safe palette + redundant marker shapes.
4. Crameri et al. (2020), Nature Communications — perceptually uniform sequential/diverging colormaps.
5. Group-First -> AASM Scoring Manual Importance Ordering (Frontal -> Central -> Occipital -> Midline ->
   Wearable Frontopolar–Mastoid -> Fronto-Occipital -> Bifrontal -> Short Unilateral Forehead).
"""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt

# Bang Wong (2011) / Okabe-Ito colorblind-safe categorical palette + Paul Tol Indigo
OKABE_ITO = {
    "charcoal": "#111827",
    "blue": "#0072B2",          # Frontal / Forehead-Mastoid
    "indigo": "#332288",        # Central-Mastoid
    "sky_blue": "#56B4E9",      # Secondary / Source C3-A2
    "bluish_green": "#009E73",  # Mastoid-free Fronto-Occipital Headband
    "amber": "#E69F00",         # Mastoid-free Bifrontal Forehead
    "vermilion": "#D55E00",     # Mastoid-free Short Unilateral Forehead
    "reddish_purple": "#CC79A7",# Occipital / Parietal-Mastoid
    "slate": "#475569",         # Neutral / Scratch reference
}

TOPOLOGY_COLORS = {
    "baseline_2ch": OKABE_ITO["charcoal"],
    "frontal_mastoid": OKABE_ITO["blue"],
    "central_mastoid": OKABE_ITO["indigo"],
    "posterior_mastoid": OKABE_ITO["reddish_purple"],
    "fronto_occipital": OKABE_ITO["bluish_green"],
    "bifrontal": OKABE_ITO["amber"],
    "short_forehead": OKABE_ITO["vermilion"],
}

TOPOLOGY_LABELS = {
    "baseline_2ch": "2-Ch Central Reference (C4-A1 + C3-A2)",
    "frontal_mastoid": "AASM Frontal / Forehead–Mastoid",
    "central_mastoid": "AASM Central–Mastoid",
    "posterior_mastoid": "AASM Occipital / Parietal–Mastoid",
    "fronto_occipital": "Fronto-Occipital Headband [No-M]",
    "bifrontal": "Bifrontal Cross-Forehead [No-M]",
    "short_forehead": "Short Unilateral Forehead [No-M]",
}

# Exact AASM Scoring Manual priority rank (lower integer = higher clinical importance = plotted higher!)
_AASM_CHANNEL_RANK: dict[str, int] = {
    # Tier 1: Bilateral / multi-channel clinical upper bounds
    "C4-A1+C3-A2": 10,
    "C4-A1 + C3-A2": 10,
    "DUAL_EEG": 10,
    "FULL_PSG": 5,
    "EEG_EOG": 8,
    # Tier 2: AASM Recommended Frontal (Right F4-M1 primary, Left F3-M2 backup)
    "F4-M1": 20,
    "F4-M2": 21,
    "F3-M2": 22,
    "F3-LM": 23,
    # Tier 3: AASM Recommended Central (Right C4 primary, Left C3 backup)
    "C4-M1": 30,
    "C4-A1": 31,
    "C3-M2": 32,
    "C3-A2": 33,
    "C3-LM": 34,
    # Tier 4: AASM Recommended Occipital (Right O2-M1 primary, Left O1-M2 backup)
    "O2-M1": 40,
    "O1-M2": 41,
    "O1-LM": 42,
    # Tier 5: AASM Alternative Midline (Anterior -> Posterior)
    "FZ-M2": 50,
    "CZ-M2": 51,
    "PZ-M2": 52,
    # Tier 6: Hairless Frontopolar-Mastoid wearable proxies (Right FP2-M1 -> Left FP1-M2)
    "FP2-M1": 60,
    "FP1-M2": 61,
    # Tier 7: Mastoid-Free Long-Dipole Fronto-Occipital Headbands
    "F4-O2": 70,
    "F3-O1": 71,
    "FP2-O2": 72,
    "FP1-O1": 73,
    # Tier 8: Mastoid-Free Cross-Hemisphere Bifrontal Band
    "F3-F4": 80,
    "AF7-AF8": 81,
    "FP1-FP2": 82,
    # Tier 9: Mastoid-Free Short Ipsilateral Forehead Patch
    "FP2-F4": 90,
    "FP1-F3": 91,
}

_COHORT_GROUP_RANK: dict[str, int] = {
    "shhs1": 10,
    "shhs1_2ch": 10,
    "shhs1_1ch": 11,
    "healthy_baseline": 10,
    "healthy_2ch_baseline": 10,
    "healthy_1ch_central": 11,
    "wsc_core": 20,
    "core": 20,
    "wsc_extended": 25,
    "extended": 25,
    "shared": 30,
    "dreem_shared": 30,
    "dod-h": 40,
    "dodh": 40,
    "dodh_only": 40,
    "dreem_dodh": 40,
    "dod-o": 50,
    "dodo": 50,
    "dodo_only": 50,
    "dreem_dodo": 50,
}


def canonicalize_channel_name(channel: str) -> str:
    """Normalize channel display strings (e.g. `'F4_M1'` -> `'F4-M1'`) for AASM lookup."""
    ch = str(channel).strip().upper().replace("_", "-")
    for suffix in (" [NO-M]", "(NO-M)"):
        if ch.endswith(suffix):
            ch = ch[: -len(suffix)].strip()
    return ch


def aasm_channel_priority_key(channel: str) -> tuple[int, str]:
    """Return `(aasm_rank, channel_str)` where smaller rank = higher clinical AASM priority."""
    canon = canonicalize_channel_name(channel)
    return (_AASM_CHANNEL_RANK.get(canon, 999), canon)


def cohort_and_aasm_sort_key(group: str, channel: str) -> tuple[int, int, str]:
    """Primary sort by Cohort Group, Secondary sort by AASM Sensor Importance (top = most important)."""
    g_rank = _COHORT_GROUP_RANK.get(str(group).strip().lower(), 500)
    a_rank, canon = aasm_channel_priority_key(channel)
    return (g_rank, a_rank, canon)


def classify_channel_topology(channel: str, config_name: str = "") -> str:
    """Map an EEG derivation or config name to one of the 7 Okabe-Ito topology classes."""
    cfg_low = str(config_name).strip().lower()
    canon = canonicalize_channel_name(channel)
    if cfg_low in {"dual_eeg", "full_psg", "eeg_eog"} or "+" in canon:
        return "baseline_2ch"
    if canon in {"F4-O2", "F3-O1", "FP1-O1", "FP2-O2"}:
        return "fronto_occipital"
    if canon in {"F3-F4", "AF7-AF8", "FP1-FP2"}:
        return "bifrontal"
    if canon in {"FP1-F3", "FP2-F4"}:
        return "short_forehead"
    if canon in {"F4-M1", "F4-M2", "F3-M2", "F3-LM", "FZ-M2", "FP2-M1", "FP1-M2"}:
        return "frontal_mastoid"
    if canon in {"C4-M1", "C4-A1", "C3-M2", "C3-A2", "C3-LM", "CZ-M2"}:
        return "central_mastoid"
    return "posterior_mastoid"


def is_mastoid_free_channel(channel: str) -> bool:
    """Return True if the derivation requires no mastoid (`M1/M2/A1/A2/LM`) reference."""
    canon = canonicalize_channel_name(channel)
    return canon in {"F4-O2", "F3-O1", "FP1-O1", "FP2-O2", "F3-F4", "AF7-AF8", "FP1-FP2", "FP1-F3", "FP2-F4"}


def apply_publication_rcparams() -> None:
    """Configure Matplotlib `rcParams` per Rougier et al. (2014) and Nature/IEEE figure guides."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    })


def despine_axes(ax: Any, keep_left: bool = True, keep_bottom: bool = True) -> None:
    """Remove non-data chartjunk spines (Rougier et al., 2014)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(keep_left)
    ax.spines["bottom"].set_visible(keep_bottom)
