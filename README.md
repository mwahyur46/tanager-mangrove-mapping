![repo header](docs/repo-header.png)

# tanager-mangrove-mapping

**Transferable Mangrove Extent Mapping from Tanager-1 Hyperspectral Imagery Using Adaptive Spectral Thresholds and Pseudo-Labels**

Submitted to the [Planet Tanager Open Data Competition](https://learn.planet.com/2026-Tanager-Open-Data-Competition.html) (August 2026).

---

## Overview

This repository implements a transferable framework for mangrove extent mapping using Tanager-1 hyperspectral imagery (426 bands, 380–2500 nm, 30 m resolution).

**Core innovation:** per-scene adaptive spectral threshold calibration via histogram bimodal detection (with Otsu fallback), eliminating the need for fixed thresholds from external studies and enabling transferability across geographic regions without retraining. Open water is masked via MNDWI before thresholding to keep bimodal peaks clean.

**Hyperspectral feature:** the Red-edge Inflection Point (REIP) is derived from the full 426-band spectrum and added to the classifier feature stack. REIP requires many narrow contiguous red-edge bands and cannot be reproduced from broadband multispectral sensors (Sentinel-2, Landsat), so it acts as the hyperspectral hook that distinguishes this framework from a purely multispectral approach.

**Pipeline:**

```
Tanager-1 HDF5 (data/raw/)
    └── Step 1: Band extraction → GeoTIFF (6 bands) → data/processed/
    └── Step 2: Spectral indices (NDVI, MNDWI, NDMI, CMRI, NDRE, SAVI, MVI, EMI)
    └── Step 3: REIP from full 426-band spectrum (hyperspectral-only feature)
    └── Step 4: Coastal candidate mask (MNDWI + SAVI Otsu, 500 m distance cap)
    └── Step 5: Per-scene adaptive threshold  ← core innovation
                bimodal valley detection; Otsu fallback if unimodal (MVI forced Otsu)
    └── Step 6: Pseudo-labels (MVI ∧ NDMI) → XGBoost (9 features: 8 indices + REIP)
    └── Step 7: Zero-shot transfer to 5 scenes - no retraining
```

The pipeline operates in three stages. In **pre-processing**, each Tanager-1 scene is converted from HDF5 to a 6-band GeoTIFF, eight spectral indices and REIP are extracted, and a coastal candidate mask (MNDWI + SAVI Otsu, capped at 500 m from water) restricts analysis to plausible mangrove pixels. In **classification and model development**, the Sangatta training anchor undergoes per-scene adaptive threshold calibration (bimodal valley detection for NDMI; forced Otsu for MVI) to generate pseudo-labels, which drive XGBoost training with 5-fold cross-validation hyperparameter tuning -- no manual labelling is required. In **transfer and validation**, the trained model is applied zero-shot to all six scenes after per-scene threshold recalibration; predictions are assessed against **Global Mangrove Watch (GMW) v4.1** (July 2026 release, 2025 extent -- contemporaneous with the 2025 Tanager-1 acquisitions, with legacy GMW v3 retained for reference sensitivity analysis; never used in training or masking) using Kappa, F1, and IoU, and the final outputs are per-scene mangrove extent maps together with commission-omission error maps and multi-site summary tables.

<img src="docs/flowchart.jpg" width="700" alt="Pipeline Flowchart">

## Study Sites

| Site | Scene ID | Role |
|---|---|---|
| Sangatta, Kutai Timur (Indonesia) | `20250302_030003_92_4001` | Training anchor |
| Gujarat, India | `20250311_061550_53_4001` | Transfer site 1 |
| El Salvador | `20250223_165546_32_4001` | Transfer site 2 |
| Belize (strip 1) | `20250824_171853_67_4001` | Transfer site 3a |
| Belize (strip 2) | `20250824_171857_84_4001` | Transfer site 3b |
| Australia | `20250608_014315_58_4001` | Transfer site 4 |

## Figures

### NB01 - Spectral characterization (Sangatta)

Mean surface reflectance signatures sampled at 28 labeled pixels across five land cover classes,
plotted against the full 426-band Tanager-1 spectrum (380–2500 nm). Vertical dashed lines mark
the six band wavelengths extracted for spectral index computation. Each class mean is averaged
from 5–6 manually verified pixels in the Sangatta scene.

Key observations:
- Mangrove shows a sharp red-edge rise (~700 nm) and moderate NIR plateau, characteristic of
  high-chlorophyll coastal vegetation.
- Non-mangrove vegetation has a higher NIR plateau than mangrove, consistent with dryland
  forest and shrub.
- Water is flat and near-zero across the full spectrum, as expected.
- Bare land and urban are elevated across NIR–SWIR, providing good contrast with water and
  vegetation classes.

The narrow spikes visible near 1400 nm and 1900 nm are **atmospheric water vapour absorption
artifacts**, not real surface signal. In those spectral windows, the atmosphere absorbs nearly
all incoming solar radiation, leaving near-zero sensor signal. The atmospheric correction
algorithm then divides by a near-zero transmittance term during surface reflectance retrieval,
producing numerically unstable values that can exceed the physical [0, 1] bound. The same
artifact pattern is common in all spaceborne hyperspectral sensors (EMIT, AVIRIS-NG, Tanager)
and is expected behaviour. None of the six extracted bands fall in these absorption windows,
so the artifacts have no effect on the spectral indices or classification.

<img src="outputs/figures/spectral_diagnostic_sangatta.png" width="700" alt="Spectral characterization - Sangatta">

### NB01 - Spectral indices (Sangatta)

Eight spectral indices computed from the 6-band GeoTIFF. MVI and NDMI provide the
bimodal signal used by the adaptive threshold stage.

<img src="outputs/figures/indices_sangatta.png" width="700" alt="Spectral indices - Sangatta">

### NB01 - Adaptive threshold calibration (Sangatta)

Per-scene histogram analysis within the coastal candidate zone. MVI uses forced Otsu;
NDMI uses bimodal valley detection. Thresholds are saved to JSON and replayed at transfer
time - no retraining required.

<img src="outputs/figures/thresholds_sangatta.png" width="700" alt="Adaptive thresholds - Sangatta">

### NB02 - Pseudo-label map and train/test split (Sangatta)

Left: pseudo-labels generated from MVI > 4.04 AND NDMI > 0.25, constrained to the
candidate zone. Right: spatial distribution of the 80/20 train-test split (398 k / 99 k samples).

<img src="outputs/figures/pseudo_label_map_sangatta_20250302_030003_92_4001.png" width="700" alt="Pseudo-label map - Sangatta">

### NB02 - Pseudo-label coastal zoom panel (Sangatta)

2x2 panel showing three coastal zoom windows from the pseudo-label map. Top-left: full scene
with colored bounding boxes marking zoom locations. The remaining three panels show the spatial
distribution of train (blue) and test (orange) samples within each window, overlaid on an MVI
background with a CartoDB Positron basemap.

- Zoom 1 (red frame): northern coastal strip
- Zoom 2 (purple frame): central/southern coastal area
- Zoom 3 (gold frame): southern area

<img src="outputs/figures/pseudo_label_zoom_sangatta_20250302_030003_92_4001.png" width="700" alt="Pseudo-label coastal zoom - Sangatta">

### NB02b - Cross-validation feature importance heatmap (Sangatta)

Mean absolute SHAP values per feature across 5 stratified CV folds, re-run using the best
hyperparameters from NB02 tuning. Each cell shows the mean |SHAP| for the mangrove class.
Stable values across folds indicate that the feature ranking is robust and not fold-dependent.

<img src="outputs/figures/cv_importance_heatmap_sangatta_20250302_030003_92_4001.png" width="700" alt="CV feature importance heatmap - Sangatta">

### NB02b - SHAP beeswarm (Sangatta)

SHAP TreeExplainer on the final XGBoost Tuned model. Each point is one sample; the x-axis shows
the SHAP value (positive = pushes toward mangrove, negative = away from mangrove); colour shows
the feature value (high/low). Features are ranked by mean |SHAP| descending.

<img src="outputs/figures/shap_beeswarm_sangatta_20250302_030003_92_4001.png" width="700" alt="SHAP beeswarm - Sangatta">

### NB02b - SHAP mean absolute bar (Sangatta)

Global feature importance summarised as mean |SHAP| across a balanced subsample of 5,000 pixels.
Provides a single-bar ranking complementary to the beeswarm and heatmap panels.

<img src="outputs/figures/shap_mean_bar_sangatta_20250302_030003_92_4001.png" width="700" alt="SHAP mean bar - Sangatta">

### NB02 + NB03 - Commission-omission error map - all sites (XGBoost Tuned)

Per-pixel agreement between the XGBoost extent map and GMW v3 (Global Mangrove Watch v3,
an independent reference dataset -- never used in training) for all six scenes.
CartoDB Positron basemap; background pixels are transparent so the base map shows through.

- Green: true positive - mangrove correctly detected
- Red: false positive - land incorrectly classified as mangrove (over-prediction)
- Orange: false negative - mangrove pixels missed by the model (under-prediction)

<img src="outputs/figures/commission_omission_panel.png" width="700" alt="Commission-omission error map - all sites">

### NB03 - Predicted mangrove extent - all sites

XGBoost trained on Sangatta applied zero-shot to all six scenes (8 indices + REIP, no retraining).
Each panel is padded to a square extent for consistent framing across scenes.
Gujarat near-blank panel reflects negligible mangrove cover at that scene.

<img src="outputs/figures/transferability_extent_maps.png" width="700" alt="Mangrove extent - all sites">

### NB03 - Extent maps overlaid on Tanager true-colour imagery

CartoDB Positron basemap with Tanager true-colour composite (R:660 nm, G:560 nm, B:480 nm,
2-98% contrast stretch) for all six scenes. Mangrove extent shown as yellow-green fill
(#d7f702, 80% opacity). Includes scale bar, north arrow, and legend per panel.

<img src="outputs/figures/transferability_basemap_panel.png" width="700" alt="Extent maps on basemap - all sites">

---

## Results

All accuracy assessments below are evaluated within each scene's coastal candidate zone against an independent Global Mangrove Watch reference (never used in training, masking, or threshold calibration). With the July 2026 release of **GMW v4.1 (2025 extent)**, validation is now temporally aligned with the 2025 Tanager-1 acquisitions.

### Primary Evaluation: Scenario A (XGBoost Tuned, 9 features) vs. GMW v4.1 (2025)

| Site | Role | Area (ha) | OA | Kappa | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sangatta | Train | 741.1 | 0.887 | 0.600 | 0.785 | 0.579 | 0.666 | 0.500 |
| El Salvador | Transfer | 5,410.8 | 0.812 | 0.617 | 0.984 | 0.740 | 0.845 | 0.731 |
| Australia | Transfer | 4,218.7 | 0.795 | 0.601 | 0.961 | 0.659 | 0.782 | 0.642 |
| Belize 1 | Transfer | 1,514.2 | 0.921 | 0.631 | 0.575 | 0.816 | 0.675 | 0.509 |
| Belize 2 | Transfer | 1,614.4 | 0.878 | 0.480 | 0.432 | 0.738 | 0.545 | 0.375 |
| Gujarat | Transfer | 8.3 | 0.955 | 0.027 | 0.957 | 0.014 | 0.028 | 0.014 |

### Validation Reference Sensitivity: GMW v3 (2020) vs. GMW v4.1 (2025)

Updating the independent reference from GMW v3 to the contemporaneous GMW v4.1 improves F1 across **all 6 sites** without altering model weights, empirically confirming that apparent commission errors against GMW v3 were substantially driven by temporal mismatch:

| Site | Kappa (v3) | Kappa (v4.1) | Delta Kappa | F1 (v3) | F1 (v4.1) | Delta F1 | Precision (v3 -> v4.1) |
|---|---:|---:|---:|---:|---:|---:|---|
| Sangatta | 0.548 | 0.600 | +0.052 | 0.615 | 0.666 | +0.052 | 0.625 -> 0.785 |
| El Salvador | 0.579 | 0.617 | +0.038 | 0.826 | 0.845 | +0.019 | 0.943 -> 0.984 |
| Australia | 0.624 | 0.601 | -0.023 | 0.781 | 0.782 | +0.001 | 0.857 -> 0.961 |
| Belize 1 | 0.505 | 0.631 | +0.127 | 0.553 | 0.675 | +0.122 | 0.421 -> 0.575 |
| Belize 2 | 0.236 | 0.480 | +0.244 | 0.287 | 0.545 | +0.258 | 0.178 -> 0.432 |
| Gujarat | -0.001 | 0.027 | +0.028 | 0.000 | 0.028 | +0.028 | 0.000 -> 0.957 |

### Hyperspectral Ablation (Journal): Scenario A (Tanager 9 features) vs. Scenario B (Sentinel-2A SRF 8 features)

Convolving the full 426-band Tanager cube with Sentinel-2A spectral response functions (B3, B4, B5, B8, B11, B12; 8 indices without REIP) and evaluating against GMW v4.1 confirms that Tanager narrowband features + REIP outperform the Sentinel-2A equivalent on **6 of 6 sites**:

| Site | Kappa (A: Tanager) | Kappa (B: S2A-eq) | Delta Kappa (A - B) | F1 (A: Tanager) | F1 (B: S2A-eq) | Delta F1 (A - B) |
|---|---:|---:|---:|---:|---:|---:|
| Sangatta | 0.600 | 0.591 | +0.009 | 0.666 | 0.656 | +0.011 |
| El Salvador | 0.617 | 0.612 | +0.005 | 0.845 | 0.843 | +0.002 |
| Australia | 0.601 | 0.490 | +0.111 | 0.782 | 0.696 | +0.086 |
| Belize 1 | 0.631 | 0.603 | +0.028 | 0.675 | 0.644 | +0.030 |
| Belize 2 | 0.480 | 0.467 | +0.013 | 0.545 | 0.525 | +0.020 |
| Gujarat | 0.027 | 0.000 | +0.027 | 0.028 | 0.000 | +0.028 |

### Methodological Diagnostics (Reference-Free Journal Experiments)

- **Gujarat diagnosis (cross-biome covariate shift, not threshold failure):** Against GMW v4.1, 88 of the 92 pixels predicted by raw zero-shot XGBoost are true positives (`Precision = 0.957`), showing the model is ultra-conservative rather than hallucinatory. Furthermore, Gujarat's per-scene adaptive threshold rule alone (`MVI > 5.52 & NDMI > -0.066`) achieves **Kappa = 0.627, F1 = 0.643**, and threshold-centered XGBoost reaches **Kappa = 0.652, F1 = 0.669** (`Recall = 0.768`). Raw zero-shot transfer under-predicts Gujarat because Sangatta's humid-tropical feature splits are out-of-distribution for semi-arid *Avicennia* stands, whereas raw features outperform naive threshold-centering in dense humid deltas (El Salvador F1 `0.845` vs `0.743` rule; Australia F1 `0.782` vs `0.541` rule).
- **Coastal candidate mask sensitivity (500 m cap trade-off):** Against GMW v4.1, the 500 m distance cap covers 52.2% (Belize 1) to 84.5% (Australia) of total scene mangrove extent. Relaxing the buffer to 1,000 m boosts full-scene F1 in wide estuaries (El Salvador `0.735 -> 0.800`; Australia `0.705 -> 0.734`) at stable precision, while marine-connected water filtering increases Belize 1 precision (`0.575 -> 0.727` at 1,500 m) but misses creek-separated stands at 30 m GSD. Integrating a low-elevation coastal DEM constraint is the most principled reference-free path forward.

## Repository Structure

```
tanager-mangrove-mapping/
├── notebooks/
│   ├── 01_preprocessing.ipynb        # HDF5 inspection, band extraction, indices, adaptive threshold, REIP
│   ├── 02_classification.ipynb       # Pseudo-labels, XGBoost training + tuning, GMW v3 evaluation
│   ├── 02b_model_interpretation.ipynb # CV SHAP heatmap, beeswarm, and mean absolute SHAP bar
│   ├── 03_transferability.ipynb      # Zero-shot transfer to 5 scenes, accuracy summary table
│   └── journal/                      # Scenario B ablation (journal publication only, gitignored)
│       ├── 01b_multispectral_equivalent.ipynb
│       ├── 02b_classification.ipynb
│       └── 03b_transferability.ipynb
├── src/
│   ├── config.py                    # Centralized site registries, constants, and path resolution
│   ├── preprocessing.py             # HDF5 I/O, GeoTIFF conversion, indices, adaptive threshold, REIP
│   ├── classification.py            # Pseudo-labels, RF + XGBoost, evaluation
│   ├── evaluation.py                # GMW v3 accuracy assessment (confusion, kappa, agreement maps)
│   ├── transferability.py           # run_transfer_scene(), run_all_transfer_sites(), TRANSFER_SITES registry
│   ├── spatial_viz.py               # Shared map visualization helpers (used by all notebooks)
│   └── spectral_resampling.py       # S2A SRF convolution (journal/Scenario B only)
├── tests/                           # Unit tests for src/ modules and CLI runner
├── run_03.py                        # Standalone local CLI runner equivalent of NB03
├── pyproject.toml                   # Project metadata, pytest and ruff configuration
├── data/
│   ├── raw/                         # HDF5 originals from Planet STAC (gitignored)
│   ├── processed/                   # GeoTIFF band files + output rasters (gitignored)
│   ├── aoi/                         # AOI polygons per site (.geojson + shp/)
│   ├── gmw_v3/                      # Legacy GMW v3 validation subsets (gitignored GeoJSON)
│   ├── gmwv_4_1/                    # Primary GMW v4.1 (2025) validation subsets (gitignored GeoJSON)
│   └── sentinel2_srf/               # ESA S2A SRF files (journal/Scenario B only)
└── outputs/
    ├── figures/                     # Maps and plots (300 dpi PNG)
    ├── models/                      # Trained RF + XGBoost (.joblib, gitignored)
    ├── vector/                      # Mangrove extent GeoPackages per site (.gpkg)
    └── results/                     # Accuracy tables (.csv), thresholds per scene (.json)
```

## Setup

```bash
conda env create -f environment.yml
conda activate tanager-mangrove
```

A `requirements.txt` is provided for pip-only environments (e.g. Google Colab):

```bash
pip install -r requirements.txt
```

Primary execution environment is **Google Colab**. For local runs, uncomment the local `ROOT` path in each notebook's setup cell and comment out the Colab path.

## Running the Pipeline

Run notebooks in order. Each notebook saves outputs consumed by the next.

| Notebook | Key input | Key output |
|---|---|---|
| `01_preprocessing` | `data/raw/{site}_{scene_id}_ortho_sr_hdf5.h5` | `data/processed/*_bands.tif`, `reip_*.tif`, `outputs/results/thresholds_*.json` |
| `02_classification` | processed GeoTIFFs + REIP + thresholds JSON | `outputs/models/xgb_tuned_*.joblib`, `outputs/results/gmw_eval_*.csv` |
| `03_transferability` | XGBoost model + processed GeoTIFFs (transfer sites) | `outputs/results/thresholds_*.json` per site, `transferability_summary_xgboost.csv`, `outputs/vector/*.gpkg` |

Alternatively, run the transferability stage locally without Colab:

```bash
# Default: validates against GMW v4.1 (2025)
python run_03.py
# Legacy comparison against GMW v3:
python run_03.py --gmw-version v3 --no-plot
# Run specific sites without rendering figures:
python run_03.py --sites australia elsalvador --no-plot
```

Run the unit test suite locally:

```bash
python -m unittest discover -s tests -v
```

**HDF5 internal path note:** the reflectance dataset is at `HDFEOS/GRIDS/HYP/Data Fields/surface_reflectance` - note the literal space in "Data Fields". QGIS displays this as `Data_Fields` (an underscore), which is a display artifact only. h5py requires the space.

## Known Limitations

- **Gujarat raw zero-shot under-prediction (cross-biome covariate shift):** Applying Sangatta's humid-tropical feature splits directly to semi-arid *Avicennia* scrub yields high precision (0.957 vs. GMW v4.1) but very low recall (0.014). Per-scene adaptive thresholding alone (`F1 = 0.643`) and threshold-centered XGBoost (`F1 = 0.669`) recover Gujarat well, indicating that biome-aware feature calibration or multi-anchor training is needed for cross-climate generalization.
- **Belize inland commission error:** MNDWI detects isolated inland freshwater bodies alongside marine water, admitting spectrally similar wet vegetation into the candidate zone. Upgrading the candidate mask with a coastal DEM elevation constraint is planned for the journal manuscript.
- **500 m coastal buffer ceiling:** Prevents inland rainforest false positives (e.g. Kutai National Park at Sangatta) but excludes 15-48% of interior estuarine mangrove in broad delta complexes (GMW v4.1 sensitivity analysis).
- **Map visualization in NB03:** basemap tiles may fail to load depending on the rendering environment (Colab network restrictions). This is a known issue and does not affect accuracy results.

## Data Availability

Processed outputs (extent maps, trained model, thresholds, evaluation results, AOI and GMW v3 subsets)
are archived on Zenodo:

> **DOI: https://doi.org/10.5281/zenodo.21971757**

Raw Tanager-1 HDF5 scenes are distributed by Planet through the Tanager Open Data Competition STAC
catalog (`ortho_sr_hdf5` surface reflectance products). Download using the scene IDs in
`data/README_data.md` and place them in `data/raw/` before running the notebooks.

## License

MIT License. See `LICENSE`.

## References

- Baloloy, A. B., Blanco, A. C., Sta. Ana, R. R. C., & Nadaoka, K. (2020). Development and application of a new mangrove vegetation index (MVI) for rapid and accurate mangrove mapping. ISPRS Journal of Photogrammetry and Remote Sensing, 166, 95–117. https://doi.org/10.1016/j.isprsjprs.2020.06.001
- Belgiu, M., & Dragut, L. (2016). Random forest in remote sensing: A review of applications and future directions. ISPRS Journal of Photogrammetry and Remote Sensing, 114, 24–31. https://doi.org/10.1016/j.isprsjprs.2016.01.011
- Bunting, P., Rosenqvist, A., Lucas, R. M., Rebelo, L., Hilarides, L., Thomas, N., Hardy, A., Itoh, T., Shimada, M., & Finlayson, C. M. (2018). The Global Mangrove Watch - A new 2010 global baseline of mangrove extent. Remote Sensing, 10(10), 1669. https://doi.org/10.3390/rs10101669
- Global Mangrove Watch (2026). Global Mangrove Watch v4.1 Timeseries (1985-2025) [Dataset]. Zenodo. https://zenodo.org/records/21346457
- Gao, B.-C. (1996). NDWI - A normalized difference water index for remote sensing of vegetation liquid water from space. Remote Sensing of Environment, 58(3), 257–266. https://doi.org/10.1016/S0034-4257(96)00067-3
- Huete, A. R. (1988). A soil-adjusted vegetation index (SAVI). Remote Sensing of Environment, 25(3), 295–309. https://doi.org/10.1016/0034-4257(88)90106-X
- Lassalle, G., Ferreira, M. P., La Rosa, L. E. C., Scafutto, R. D. M., & De Souza Filho, C. R. (2022). Advances in multi- and hyperspectral remote sensing of mangrove species: A synthesis and study case on airborne and multisource spaceborne imagery. ISPRS Journal of Photogrammetry and Remote Sensing, 195, 298–312. https://doi.org/10.1016/j.isprsjprs.2022.12.003
- Nie, X., Xue, Z., & Li, X. (2026). Label-free mangrove mapping from temporally consistent PlanetScope imagery with interpretable deep unfolding network. ISPRS Journal of Photogrammetry and Remote Sensing, 235, 19–37. https://doi.org/10.1016/j.isprsjprs.2026.02.035
- Rahmila, Y. I., Prasetyo, L. B., Kusmana, C., Suyadi, Basyuni, M., Slamet, B., Pranoto, B., Yulianti, M., Yeny, I., Halwany, W., Rahmania, R., Januar, H. I., Adji, A. S., & Munawaroh. (2026). Mangrove Ecosystem Health Index (MEHI): a new method to evaluate mangrove ecosystem health at landscape scale using spatial metrics, canopy density, and potential disturbance based on hexagonal grid. Forest Science and Technology, 1–20. https://doi.org/10.1080/21580103.2026.2616443
- Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. International Journal of Remote Sensing, 27(14), 3025–3033. https://doi.org/10.1080/01431160600589179
