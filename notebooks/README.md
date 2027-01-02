# Notebooks

Structured Jupyter notebook workflow for **binary mangrove extent detection and mapping using native Planet Tanager-1 hyperspectral imagery** (426 VSWIR bands, 380–2500 nm, 30 m GSD) across six coastal scenes spanning five regions and three continents (Sangatta training anchor; Gujarat, El Salvador, Belize 1, Belize 2, and northern Australia transfer scenes).

---

## Scientific Guardrails

1. **Native Planet Tanager-1 scope:** The main journal workflow (`notebooks/00`–`04` and `notebooks/journal/01`–`05`) uses **native Planet Tanager-1 imagery exclusively**. Historical Sentinel-2A SRF multispectral-equivalent notebooks are retained strictly as archived supplementary materials under `notebooks/journal/archive_s2eq/`.
2. **Validation-only reference:** **Global Mangrove Watch (GMW) v4.1 (2025)** is used **exclusively for independent validation**. It is never used for masking, thresholding, pseudo-label generation, OOD gating, or classifier training.
3. **Evaluation-domain separation:** **Candidate-zone metrics** (pixels inside the active coastal candidate mask) and **full-scene metrics** (all valid scene pixels, with masked-out pixels counted as predicted `0`) measure distinct quantities and are never treated as interchangeable.
4. **Methodological precision:**
   - Out-of-distribution (OOD) detection (`mean_SWD > 2.0`) is a **strategy-selection mechanism**, not a direct spectral domain-shift correction or domain adaptation by itself.
   - `S9_ood_gated_M6_centered` is an **OOD-gated hybrid strategy** (NOT purely zero-shot): in-domain scenes (`mean_SWD <= 2.0`) train a local XGBoost model on target-scene high-confidence 2D-GMM (`M6`, `P >= 0.8` / `P <= 0.2`) pseudo-labels, while OOD scenes (`mean_SWD > 2.0`) apply the threshold-centered anchor XGBoost (`S1`, using baseline `M0` thresholds).
   - **KDE (`M1_kde_ndmi`)** is an alternative 1D thresholding approach evaluated in `journal/01` and `journal/02` (`S4`, `S5`, `S7`), and is **NOT** part of the final `S9` hybrid configuration.
   - **Google GEM-15 v1.1 bare-earth DTM** is strictly a **spatial masking constraint**, never an XGBoost input feature; **Copernicus GLO-30 DSM** is included solely as a negative-control comparison.

---

## Revised Three-Objective Research Hierarchy

```
[Data Prerequisite]
  00_download_data.ipynb
        │
        ▼
[Objective 1: Baseline Framework Development & Transferability Diagnosis]
  01_preprocessing.ipynb  ──►  02_classification.ipynb  ──►  03_transferability.ipynb  ──►  04_map_visualization.ipynb
                                       │
                                       └──►  02b_model_interpretation.ipynb (supporting diagnostics)
        │
        ▼
[Objective 2: Spectral & Topographic Spatial Enhancements (notebooks/journal/)]
  ├── Objective 2A (Spectral Enhancement):
  │     journal/01_adaptive_threshold_ablation.ipynb       (M0-M9: KDE, skew-aware 1D, 2D/3D-GMM)
  │     journal/02_domain_shift_calibration.ipynb          (mean_SWD OOD gate & S0-S9 strategy selection)
  └── Objective 2B (Topographic Spatial Enhancement):
        journal/03_gem15_coastal_constraint_sensitivity.ipynb (GEM-15 v1.1 DTM V2a-V3b vs GLO-30 DSM V2d-V2e)
        │
        ▼
[Objective 3: Cross-Scenario Comparison & Component Attribution (notebooks/journal/)]
  journal/04_feature_dimensionality_ablation.ipynb         (Native Tier A 9f vs Tier C 13f vs PCA-15 vs 348 bands)
  journal/05_cross_scenario_attribution.ipynb              (Domain-separated synthesis & component attribution)
```

---

## Root Notebooks Inventory (`notebooks/`) — Objective 1 & Study-Site Cartography

| Notebook | Objective / Role | Execution Type | Key Inputs | Primary Outputs |
|---|---|---|---|---|
| `00_download_data.ipynb` | Prerequisite — Raw Data Acquisition | Primary (skip if HDF5 cached) | Planet Open STAC GCS URLs | `data/raw/{site}_{scene_id}_ortho_sr_hdf5.h5` (6 scenes), `outputs/figures/download_verification_multizoom.png` |
| `01_preprocessing.ipynb` | **Objective 1** — Feature Extraction, `V0` Mask & `M0` Thresholds | Primary | `data/raw/*.h5` | `data/processed/{site}_{scene_id}_bands.tif`, `reip_{site}_{scene_id}.tif`, `candidate_{site}_{scene_id}.tif`, `outputs/results/thresholds_{site}_{scene_id}.json`, diagnostic PNGs |
| `02_classification.ipynb` | **Objective 1** — Sangatta Anchor Pseudo-Labels & XGBoost Tuning (`S0`) | Primary | `data/processed/*_bands.tif`, `reip_*.tif`, `candidate_*.tif`, `thresholds_*.json`, `data/gmwv_4_1/*.geojson` (validation-only) | `outputs/models/xgb_tuned_sangatta_*.joblib`, `outputs/results/xgb_best_params_sangatta_*.json`, `data/processed/extent_mangrove_sangatta_*.tif`, `outputs/results/gmw_v4_1_eval_sangatta_*.csv`, `model_comparison_sangatta_*.csv` |
| `02b_model_interpretation.ipynb` | **Objective 1** — Baseline SHAP & 5-Fold CV Diagnostics | Supporting / Diagnostic | `xgb_tuned_sangatta_*.joblib`, `xgb_best_params_sangatta_*.json`, Sangatta processed rasters | `outputs/figures/cv_importance_heatmap_*.png`, `shap_beeswarm_*.png`, `shap_mean_bar_*.png` |
| `03_transferability.ipynb` | **Objective 1** — Zero-Shot Transfer (`S0`, `V0`, `M0`) Across 5 Sites | Primary | `xgb_tuned_sangatta_*.joblib`, 6-site processed rasters, `data/gmwv_4_1/*.geojson` (validation-only) | `data/processed/extent_mangrove_{site}_{scene_id}.tif`, `outputs/vector/mangrove_extent_{site}_{scene_id}.gpkg`, `outputs/results/gmw_v4_1_eval_{site}_{scene_id}.csv`, `transferability_summary_xgboost.csv`, `transferability_accuracy_comparison.csv` |
| `04_map_visualization.ipynb` | **Objective 1** — 300 dpi Native Publication Cartography (Figures 1–5) | Primary Visualization | `data/raw/*.h5`, `data/raw/shp_scene_tanager/`, `data/gmwv_4_1/*.geojson`, `extent_mangrove_*.tif`, `mangrove_extent_*.gpkg`, `gmw_v4_1_eval_*.csv`, Mapbox token | `world_study_sites_map.png`, `study_area_multizoom_map.png`, `gmw_v4_1_reference_panel.png`, `transferability_basemap_panel.png`, `commission_omission_panel_gmw_v4_1.png` |

---

## Journal Experiment Notebooks (`notebooks/journal/`) — Objectives 2 & 3

Detailed documentation, dependency diagrams, and CSV schemas are maintained in [`notebooks/journal/README.md`](journal/README.md).

| Notebook | Objective / Role | Execution Type | Key Upstream Dependencies |
|---|---|---|---|
| `journal/01_adaptive_threshold_ablation.ipynb` | **Objective 2A (Part 1)** — Adaptive Thresholding (`M0`–`M9`: KDE, 1D skew-aware, 2D/3D-GMM) | Primary Ablation | `01_preprocessing` + `02_classification` (`xgb_best_params_*.json`) |
| `journal/02_domain_shift_calibration.ipynb` | **Objective 2A (Part 2)** — OOD Detection (`mean_SWD`) & Strategy Selection (`S0`–`S9`) | Primary Enhancement | `01_preprocessing` + `02_classification` + `journal/01` concepts (`M1`, `M6`) |
| `journal/03_gem15_coastal_constraint_sensitivity.ipynb` | **Objective 2B** — Topographic Spatial Enhancement (GEM-15 v1.1 DTM `V2a`–`V3b` vs GLO-30 DSM `V2d`–`V2e`) | Primary Enhancement | `01_preprocessing` + `02_classification` + `journal/02` (`S9` logic) + Google Earth Engine auth |
| `journal/04_feature_dimensionality_ablation.ipynb` | **Objective 3 (Part 1)** — Native Feature-Dimensionality Tiers (9f vs 13f vs PCA-15 vs 348 bands) | Primary Comparison | `00_download_data` (HDF5) + `01_preprocessing` + `02_classification` |
| `journal/05_cross_scenario_attribution.ipynb` | **Objective 3 (Part 2)** — Cross-Scenario Comparison & Component Attribution Synthesis | Primary Synthesis | CSV outputs from `journal/01`–`04` (no model retraining) |
| `journal/archive_s2eq/01`–`04` | Archived Sentinel-2A SRF Control (`Scenario B`) | Archived Supplementary | Excluded from main journal workflow; see [`archive_s2eq/README.md`](journal/archive_s2eq/README.md) |

---

## Recommended Execution Order (Google Colab End-to-End)

1. **Data & Objective 1 Baseline:** `00_download_data.ipynb` → `01_preprocessing.ipynb` → `02_classification.ipynb` → `03_transferability.ipynb` → `04_map_visualization.ipynb` *(optional diagnostic branch after `02`: `02b_model_interpretation.ipynb`)*.
2. **Objective 2A Spectral Enhancement:** `journal/01_adaptive_threshold_ablation.ipynb` → `journal/02_domain_shift_calibration.ipynb`.
3. **Objective 2B Topographic Spatial Enhancement:** `journal/03_gem15_coastal_constraint_sensitivity.ipynb` *(requires Google Earth Engine authentication to cache `data/dem_gem15/` if not already on Drive)*.
4. **Objective 3 Comparison & Attribution:** `journal/04_feature_dimensionality_ablation.ipynb` → `journal/05_cross_scenario_attribution.ipynb`.

> **Note on Execution Environment:** Every notebook automatically detects **Google Colab** (mounting Google Drive when `COLAB_RELEASE_TAG` is set) and **local** environments via `src/config.py` (`ProjectPaths.from_root()`). Set `os.environ["TANAGER_ROOT"]` if your Drive folder differs from `COLAB_DEFAULT_ROOT`. A standalone local CLI equivalent of `03_transferability.ipynb` is available via `python run_03.py --gmw-version v4.1`.

---

## Study Sites Registry (`src/config.py`)

| Key | Scene ID | Coastal Region | Role |
|---|---|---|---|
| `sangatta` | `20250302_030003_92_4001` | Sangatta, East Kalimantan, Indonesia | Training anchor |
| `gujarat` | `20250311_061550_53_4001` | Gulf of Khambhat Coast, Gujarat, India | Independent transfer (semi-arid OOD) |
| `elsalvador` | `20250223_165546_32_4001` | Bahia de Jiquilisco, El Salvador | Independent transfer |
| `belize` | `20250824_171853_67_4001` | Belize 1 (North), Belize | Independent transfer |
| `belize2` | `20250824_171857_84_4001` | Belize 2 (South Strip), Belize | Independent transfer |
| `australia` | `20250608_014315_58_4001` | Northern Australia | Independent transfer |
