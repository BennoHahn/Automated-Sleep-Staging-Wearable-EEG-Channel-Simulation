# Scientific Figure Design & AASM Sensor Ordering Guidelines

This document codifies the scientific data-visualization standards adopted for the **Automated Sleep Staging & Wearable EEG Channel Simulation** thesis project. All five literature sources reviewed for the project fit biomedical EEG / clinical sleep-staging reporting directly and are enforced programmatically via `src/evaluation/figure_style.py` and workspace rule `AGENTS.md`.

---

## 1. Review of Adopted Literature Guidelines & Fit for This Project

| Reference | Core Principles Adopted in Our Pipeline | Why It Fits Sleep-Staging & Wearable EEG Figures |
| :--- | :--- | :--- |
| **1. Rougier, Droettboom & Bourne (2014)**<br>*"Ten Simple Rules for Better Figures"*<br>*PLOS Computational Biology*, 10(9), e1003833 | • Identify the figure's primary message first.<br>• Override Matplotlib defaults (`rcParams`).<br>• Remove "chartjunk": strip top/right spines, unnecessary outer boxes, and dense tick marks; keep gridlines subtle (`alpha ≤ 0.3`) behind data.<br>• Write self-contained captions stating cohort `N`, metric definitions, and error-bar meaning (`±1 SD` vs. `95% LoA`). | Multi-cohort sleep studies combine epoch metrics, stage F1s, and clinical Bland–Altman biases; decluttering non-data ink keeps complex 20+ channel comparisons immediately readable. |
| **2. Claus O. Wilke (2019)**<br>*Fundamentals of Data Visualization*<br>O'Reilly / `clauswilke.com/dataviz` | • **Principle of Proportional Ink (Ch. 6 & 17):** Bar charts must start at `0`. When comparing accuracy, Macro-F1, or Cohen's $\kappa$ over a zoomed range (`0.35–0.90`), use **Cleveland dot plots / forest plots** with horizontal error bars instead of truncated bars.<br>• **Domain-Structured Ordering:** Group categories logically (Cohort -> AASM clinical hierarchy) rather than arbitrary alphabetical or noisy score sorting.<br>• Align multi-panel axes onto shared scales (`xlim`) for honest cross-cohort visual comparison. | Truncating a bar chart at `0.35` makes a `0.58` forehead patch look 1/3 as tall as a `0.76` headband instead of 3/4; Cleveland dot/forest plots preserve zoomed precision without distorting relative magnitude. |
| **3. Bang Wong et al. (2010–2013)**<br>*Nature Methods "Points of View"* Series<br>(*Color Blindness*, *Salience*, *Layout*, *Typography*) | • **Okabe–Ito colorblind-safe categorical palette** (Wong, *Nat. Methods* 8, 441, 2011).<br>• Redundant encoding: pair color with distinct marker shapes (`●`, `▲`, `◆`, `○`) and explicit text tags (`[No-M]` for mastoid-free wearables).<br>• Visual hierarchy: high-contrast data markers, muted `#475569`/`#CBD5E1` axes and reference lines. | ~8% of male readers have red–green color vision deficiency; redundant Okabe–Ito colors + marker shapes ensure wearable vs. clinical PSG groups remain unmistakable on screen and in grayscale thesis printing. |
| **4. Crameri, Shephard & Heron (2020)**<br>*"The Misuse of Colour in Science Communication"*<br>*Nature Communications*, 11, 5444 | • Never use rainbow / `jet` / `hsv` colormaps.<br>• Use **perceptually uniform, luminance-monotonic sequential maps** (`Blues`, `YlGnBu`, `cividis`) for `[0, 100%]` confusion matrices and `[0, 1]` stage F1 heatmaps, with automatic dark/white text contrast switching.<br>• Use **symmetric diverging maps** (`PuOr` or `RdBu`, `vcenter = 0.0`) for signed transfer deltas ($\Delta = \text{Transfer} - \text{Scratch}$). | Perceptual uniformity guarantees equal numerical steps (`+0.05` F1) look like equal visual brightness steps, and zero-centered diverging palettes immediately separate positive transfer gains from negative domain-shift drops. |
| **5. Target Journal / Thesis Figure Guides**<br>(*Nature Research Figure Guide* / *IEEE TBME* / *Sleep*) | • Physical layout proportions matching A4 / double-column print (`180–183 mm` full width; consistent aspect ratios).<br>• Sans-serif typography (`Arial` / `Segoe UI` / `DejaVu Sans`), bold left-aligned panel headers (`A`, `B`), zero missing Unicode glyphs.<br>• High-resolution export (`300 DPI` PNG + vector PDF) followed by visual page/image inspection. | Ensures figures drop directly into a LaTeX/Word Bachelor's thesis, slide deck, or journal manuscript without rescaling blur or clipped labels. |

---

## 2. Canonical Ordering Rule: Cohort Group First, AASM Sensor Importance Second

Across all ranking, forest, heatmap, and confusion-matrix grid figures:

1. **First Level — Group by Cohort / Clinical Population:**
   - Keep distinct populations separate rather than interleaved (e.g., `SHHS1 Healthy (N=1,738)`, `WSC Core (N=272–635)`, `WSC Visit-4 Midline (N=28)`, `Dreem DOD-H Healthy (N=25)`, `Dreem DOD-O OSA (N=55)`, or `Dreem Shared (N=80)` when evaluating models trained on the combined pool).
   - Always label `N = <subjects>` explicitly.

2. **Second Level — Order Top-to-Bottom by AASM Scoring Manual Importance:**
   According to the *AASM Manual for the Scoring of Sleep and Associated Events* (recommended montage: `F4-M1`, `C4-M1`, `O2-M1`; backup montage: `F3-M2`, `C3-M2`, `O1-M2`; alternative midline/bipolar montage: `Fz-Cz`, `Cz-Oz`), sensors within each group are ordered from **highest clinical AASM priority at the top** to **most reduced/exploratory wearable placement at the bottom**:

   | Priority Rank | Anatomical / Wearable Tier | Canonical Channel Order (Top -> Bottom) | AASM & Biophysical Rationale |
   | :---: | :--- | :--- | :--- |
   | **1** | Multi-Channel Clinical Reference | `C4-A1 + C3-A2` (`dual_eeg`) | Bilateral 2-channel PSG upper bound |
   | **2** | **AASM Recommended Frontal** | `F4-M1` -> `F4-M2` -> `F3-M2` | Primary AASM lead for slow-wave `N3` delta & K-complexes (Right primary, Left backup) |
   | **3** | **AASM Recommended Central** | `C4-M1` / `C4-A1` -> `C3-M2` / `C3-A2` | Primary AASM lead for `N2` spindles, `N1` vertex sharp waves & `REM` sawtooth waves |
   | **4** | **AASM Recommended Occipital** | `O2-M1` -> `O1-M2` | Primary AASM lead for posterior dominant `Wake` alpha rhythm & `N1` alpha attenuation |
   | **5** | **AASM Alternative Midline** | `Fz-M2` -> `Cz-M2` -> `Pz-M2` | Anterior-to-posterior midline scalp progression |
   | **6** | **Forehead–Mastoid Wearable Proxy** | `FP2-M1` -> `FP1-M2` | Hairless frontopolar equivalents of AASM `F4-M1` / `F3-M2` |
   | **7** | **Fronto-Occipital Headband `[No-M]`** | `F4-O2` -> `F3-O1` -> `FP2-O2` -> `FP1-O1` | Mastoid-free long dipole spanning AASM Frontal + Occipital regions |
   | **8** | **Cross-Forehead Bifrontal `[No-M]`** | `F3-F4` (`AF7-AF8` / `Fp1-Fp2`) | Mastoid-free transverse frontal dipole |
   | **9** | **Short Unilateral Forehead `[No-M]`** | `FP2-F4` -> `FP1-F3` | Mastoid-free short ipsilateral forehead patch |

---

## 3. Okabe–Ito Colorblind-Safe Palette Mapping (`src/evaluation/figure_style.py`)

- **Clinical 2-Ch Reference:** Charcoal `#111827`
- **AASM Frontal / Forehead–Mastoid (`F4-M1, F3-M2, Fz-M2, FP2-M1, FP1-M2`):** Okabe–Ito Blue `#0072B2`
- **AASM Central–Mastoid (`C4-A1, C4-M1, C3-A2, C3-M2, Cz-M2`):** Okabe–Ito Sky/Indigo `#332288` (or `#56B4E9` when paired against `#0072B2`)
- **AASM Occipital / Parietal–Mastoid (`O2-M1, O1-M2, Pz-M2`):** Okabe–Ito Reddish Purple `#CC79A7`
- **Mastoid-Free Fronto-Occipital Headband (`F4-O2, F3-O1, FP2-O2, FP1-O1`):** Okabe–Ito Bluish Green `#009E73`
- **Mastoid-Free Bifrontal Band (`F3-F4`):** Okabe–Ito Orange/Amber `#E69F00`
- **Mastoid-Free Short Forehead Patch (`FP2-F4, FP1-F3`):** Okabe–Ito Vermilion `#D55E00`
