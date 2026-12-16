---
description: Scientific figure design guidelines, colorblind-safe palettes, and AASM sensor ordering rules for Automated Sleep Staging & Wearable EEG Channel Simulation.
---

# Project Rules: Scientific Figure Design & AASM Sensor Ordering

Whenever generating, updating, or reviewing data visualizations, plots, heatmaps, confusion matrices, or report figures in this repository, **always** follow these rules (full reference in `docs/SCIENTIFIC_FIGURE_GUIDELINES.md` and reusable helpers in `src/evaluation/figure_style.py`):

## 1. Mandatory Channel & Category Ordering (Group First -> AASM Importance Second)
- **Never sort sensor ranking/comparison plots arbitrarily or purely by performance score** unless explicitly requested by the user.
- **Primary Sort — Cohort / Dataset Group:** Always group configurations by cohort first, separating clinical populations cleanly (e.g., `Dreem DOD-H` [Healthy] separate from `Dreem DOD-O` [OSA]; `SHHS1`; `WSC Core`; `WSC Extended Midline`), with clear visual group headers or horizontal dividers.
- **Secondary Sort — AASM Scoring Manual Importance (Top = Highest Clinical Importance):** Within each cohort group, place the most clinically important AASM derivations at the **top** and exploratory/reduced wearable derivations below in this exact canonical order:
  1. **Multi-channel clinical reference:** `C4-A1 + C3-A2` (`dual_eeg`, `full_psg`, `eeg_eog`)
  2. **AASM Recommended Frontal leads** *(primary slow-wave N3 / K-complex)*: Right primary `F4-M1` (`F4-M2`) -> Left backup `F3-M2`
  3. **AASM Recommended Central leads** *(primary spindle N2 / vertex N1 / sawtooth REM)*: Right primary `C4-M1` / `C4-A1` -> Left backup `C3-M2` / `C3-A2`
  4. **AASM Recommended Occipital leads** *(primary posterior alpha Wake / N1)*: Right primary `O2-M1` -> Left backup `O1-M2`
  5. **AASM Alternative Midline leads (Anterior -> Posterior):** `Fz-M2` -> `Cz-M2` -> `Pz-M2`
  6. **Hairless Frontopolar–Mastoid wearable proxies:** `FP2-M1` -> `FP1-M2`
  7. **Mastoid-free Fronto-Occipital long-dipole headbands:** `F4-O2` -> `F3-O1` -> `FP2-O2` -> `FP1-O1`
  8. **Mastoid-free Cross-Hemisphere Bifrontal bands:** `F3-F4` (`AF7-AF8` / `Fp1-Fp2` sims)
  9. **Mastoid-free Short Ipsilateral Forehead patches:** `FP2-F4` -> `FP1-F3`
- Always display **`N = <subject count>`** explicitly in cohort headers or subplot/row labels whenever `N` differs across groups or sensors.

## 2. Five Foundational Scientific Visualization Standards
1. **Rougier et al. (2014), *PLOS Comput. Biol.* ("Ten Simple Rules for Better Figures"):**
   - Never rely on raw Matplotlib defaults. Remove top and right axis spines (`despine`), eliminate heavy bounding boxes and 3D/shadow "chartjunk", put subtle dashed/dotted gridlines *behind* data (`zorder=0`, `alpha <= 0.3`), and use direct data labels or clean legends.
2. **Claus O. Wilke (2019), *Fundamentals of Data Visualization* (Proportional Ink & Plot Choice):**
   - **Never truncate bar-chart axes** (bars must start at `0.0` so bar length is proportional to value). When plotting zoomed metric ranges (e.g., Macro-F1 or Cohen's $\kappa$ across `0.40–0.90`), use **Cleveland dot plots / forest plots** (markers + `± SD` or `95% CI/LoA` horizontal error bars) rather than truncated bars.
3. **Bang Wong et al. (2011), *Nature Methods* ("Points of View" — Color Blindness & Salience):**
   - Use the **Okabe–Ito colorblind-safe categorical palette** (`#0072B2` Blue, `#009E73` Bluish Green, `#D55E00` Vermilion, `#E69F00` Amber/Orange, `#56B4E9` Sky Blue, `#CC79A7` Reddish Purple, `#332288` Indigo, `#111827` Charcoal) paired with redundant shape/text encoding (e.g., `[No-M]` tag and distinct marker shapes `o`, `s`, `^`, `D`) so figures remain 100% distinguishable under deuteranopia, protanopia, and grayscale printing.
4. **Crameri, Shephard & Heron (2020), *Nature Communications* ("The Misuse of Colour in Science Communication"):**
   - Strictly forbid `jet`, `rainbow`, or `hsv` colormaps. Use **perceptually uniform, luminance-monotonic colormaps**: sequential `Blues` or `YlGnBu` / `cividis` for confusion matrices and `[0, 1]` F1 heatmaps, and colorblind-safe diverging `PuOr` or `RdBu` centered at `0.0` (`TwoSlopeNorm(vcenter=0.0)`) for transfer differences (`Δ = Transfer − Scratch`).
5. **Journal & Thesis Sizing / Typography (Nature Research / IEEE Transactions):**
   - Design to physical print widths (`3.5 in / 89 mm` single-column, `5.35 in / 136 mm` 1.5-column, `7.2 in / 183 mm` double-column A4 width; or `11–14 in` for multi-panel confusion matrix grids scaled proportionally), clean sans-serif fonts, bold left-aligned panel letters (`A, B` or `a, b`), minimum `300 DPI` PNG export (plus vector `.pdf` when appropriate), and visual inspection via `read_file` after rendering to verify zero overlapping labels or missing font glyphs.
