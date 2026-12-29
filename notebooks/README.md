# Notebooks

Pipeline notebooks for mangrove extent mapping from Planet Tanager-1 hyperspectral imagery.
Run in order - each stage depends on outputs from the previous one.

---

## Pipeline

```
00_download_data  -->  01_preprocessing  -->  02_classification  -->  03_transferability  -->  04_map_visualization
                                                  |
                                                  +--> 02b_model_interpretation (optional)
```

| Notebook | Stage | Produces |
|---|---|---|
| `00_download_data.ipynb` | Direct streaming download of all 6 Tanager-1 HDF5 scenes from Planet Open STAC (GCS) with auto-rename, resume, and multi-zoom verification | `data/raw/{site}_{scene_id}_ortho_sr_hdf5.h5` |
| `01_preprocessing.ipynb` | Band extraction, spectral indices, adaptive thresholds, coastal candidate mask, REIP | 6-band GeoTIFF, candidate mask, REIP raster, threshold JSON |
| `02_classification.ipynb` | Pseudo-label generation, XGBoost training, GMW evaluation on training site | Trained models, extent map, accuracy CSV |
| `02b_model_interpretation.ipynb` | SHAP TreeExplainer + CV importance heatmap on the final XGBoost Tuned model | CV heatmap, beeswarm plot, mean-bar chart |
| `03_transferability.ipynb` | Zero-shot transfer to 5 scenes across 4 sites | Per-site thresholds, accuracy CSVs, extent rasters/vectors, transferability summary |
| `04_map_visualization.ipynb` | Dedicated map layout (via `src/map_figures.py` + Mapbox basemap) | 300 dpi world overview, study area multi-zoom, GMW v4.1 reference, extent overlay, and commission-omission panels |

---

## Execution Environment

All notebooks automatically detect **Google Colab** (mounting Google Drive when `COLAB_RELEASE_TAG` is set) and **local** environments via `src/config.py` (`ProjectPaths.from_root()`), with preflight dependency checks and no manual path edits required.

A standalone local equivalent of NB03 is available at the repo root:

```bash
python run_03.py --gmw-version v4.1
```

---

## Feature Design Rationale: Why Targeted Narrowband Indices + REIP Instead of All 426 Bands?

Although Planet Tanager-1 provides 426 contiguous VSWIR bands (380-2500 nm), this pipeline intentionally extracts a compact 9-feature physics-based stack (8 narrowband spectral indices from 6 targeted wavelengths plus the continuous Red-Edge Inflection Point, REIP, derived across 670-760 nm) rather than feeding all 426 raw reflectance bands into the classifier:

1. **Zero-shot cross-domain transferability over single-site overfitting:** Training a high-dimensional classifier on all 426 raw bands (or site-fitted PCA/PLS components) from a single anchor scene (Sangatta, Kalimantan) causes the model to overfit site-specific artifacts - residual atmospheric correction differences, local mangrove species composition, substrate/mudflat reflectance, and acquisition solar geometry - degrading zero-shot generalization on unseen continents without retraining.
2. **Illumination invariance and physical interpretability:** Normalized spectral ratios and red-edge derivative features are largely invariant to multiplicative gain/illumination shifts across latitudes and seasons, keeping the pipeline transparent, lightweight, and reproducible in new coastal regions without local ground-truth labels.
3. **Empirically verified parsimony:** Native Tanager-1 feature-dimensionality ablation (`notebooks/journal/03_feature_dimensionality_ablation.ipynb`) confirms that the compact 9-feature physics-based stack (`Tier A`) achieves the highest Mean-6 IoU (`0.4617`), Humid-5 F1 (`0.7025`), and unseen humid-site transfer F1 (`0.7116`) across all tested feature tiers using 38.7x fewer features than all 348 clean VSWIR bands, while outperforming anchor-fitted PCA-15 (`+0.017 F1` on unseen humid sites) and avoiding the Gujarat OOD instability introduced by uncentered VSWIR shape features. (Optional archived Sentinel-2A SRF notebooks in `notebooks/journal/archive_s2eq/` also remain preserved for reviewer revisions.)

---

## Sites

| Key | Scene ID | Role |
|---|---|---|
| `sangatta` | `20250302_030003_92_4001` | Training anchor (Kalimantan, Indonesia) |
| `gujarat` | `20250311_061550_53_4001` | Transfer site 1 (India) |
| `elsalvador` | `20250223_165546_32_4001` | Transfer site 2 (Central America) |
| `belize` | `20250824_171853_67_4001` | Transfer site 3a (Central America) |
| `belize2` | `20250824_171857_84_4001` | Transfer site 3b, adjacent strip |
| `australia` | `20250608_014315_58_4001` | Transfer site 4 (Queensland) |

---

## Notes

- GMW v4.1 (2025, primary) and GMW v3 (2020, legacy sensitivity) are used for validation only - never as training input or threshold input.
- Primary classifier is XGBoost Tuned. Random Forest is a comparison baseline.
- `MVI` always uses Otsu thresholding (`force_otsu_indices=['MVI']`), never bimodal valley detection.
- The `journal/` subfolder (`01_adaptive_threshold_ablation.ipynb` through `04_gem15_coastal_constraint_sensitivity.ipynb`, ordered linearly by execution sequence, plus `archive_s2eq/` for optional S2A SRF notebooks) contains journal ablation notebooks (gitignored).
