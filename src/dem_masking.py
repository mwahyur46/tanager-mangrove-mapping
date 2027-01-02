# =============================================================================
# dem_masking.py
# Topographic spatial-constraint sensitivity analysis using Google GEM-15 v1.1
# (15 m bare-earth DTM) for Objective 2B (Topographic Spatial Enhancement)
# (notebooks/journal/03_gem15_coastal_constraint_sensitivity.ipynb).
#
# Strict scientific guardrails:
#   - 100% unsupervised / reference-free: GMW v4.1 (validation-only) is NEVER
#     used for datum estimation, void filling, elevation/slope gating, or
#     hydrological connectivity.
#   - Spatial mask vs classifier feature separation: bare-earth DTM + terrain
#     slope strictly constrain spatial mapping extent and are NEVER used as
#     XGBoost input features. DSM is downloaded solely for Pre-Flight QA
#     (verifying bare-earth canopy penetration); CHM (DSM - DTM) is NEVER
#     passed into masks or classifiers.
#   - Copernicus GLO-30 DSM (V2d, V2e) is included strictly as a negative-
#     control comparison demonstrating bare-earth DTM necessity.
#   - Objective 1 baseline masking (src/preprocessing.py) is preserved unchanged.
#
# Dataset reference:
#   Google GEM-15 v1.1 (15 m global bare-earth DTM fusing sub-meter stereo
#   imagery through 2024 with Sentinel-1, NISAR, and GEDI L2A; EGM96 geoid).
#   GEE Asset: ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1")
#   Preprint : EarthArXiv doi:10.31223/X55N75
# =============================================================================

import os
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

# Match PROJ_LIB / PROJ_DATA to pyproj's bundled proj.db before importing rasterio
try:
    import pyproj
    _proj_data = pyproj.datadir.get_data_dir()
    os.environ.setdefault('PROJ_LIB', _proj_data)
    os.environ.setdefault('PROJ_DATA', _proj_data)
except Exception:
    pass

import rasterio
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from skimage.filters import threshold_otsu
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MAX_BUFFER_M
from src.preprocessing import compute_coastal_candidate_mask


EPS = 1e-10

GEM15_ASSET_ID = 'projects/climate-and-sustainability/assets/gem-15_v1_1'
GLO30_ASSET_ID = 'COPERNICUS/DEM/GLO30_2024_1'
GEM15_PAD_PX_30M = 20          # 20 x 30 m = 600 m padding (40 px at 15 m)
DEFAULT_SLOPE_MAX_DEG = 5.0    # Gentle coastal/intertidal terrain slope ceiling (deg)


# =============================================================================
# Mask Variant Registry (Step 4 Controlled Sensitivity Matrix)
# =============================================================================

MASK_VARIANTS = {
    'V0_baseline_500m': {
        'label': 'V0: Spectral-Only 500 m Cap (Locked Baseline)',
        'family': 'Spectral Baseline',
        'dem_source': 'none',
        'max_buffer_m': MAX_BUFFER_M,
        'z_max_m': None,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V1a_spectral_1000m': {
        'label': 'V1a: Spectral-Only Relaxed 1,000 m Cap',
        'family': 'Relaxed Spectral',
        'dem_source': 'none',
        'max_buffer_m': 1000.0,
        'z_max_m': None,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V1b_spectral_1500m': {
        'label': 'V1b: Spectral-Only Relaxed 1,500 m Cap',
        'family': 'Relaxed Spectral',
        'dem_source': 'none',
        'max_buffer_m': 1500.0,
        'z_max_m': None,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V2a_gem15_dtm_5m': {
        'label': 'V2a: Spectral (1,500 m) + GEM-15 DTM <= 5 m',
        'family': 'GEM-15 Bare-Earth DTM',
        'dem_source': 'gem15',
        'max_buffer_m': 1500.0,
        'z_max_m': 5.0,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V2b_gem15_dtm_10m': {
        'label': 'V2b: Spectral (1,500 m) + GEM-15 DTM <= 10 m (LECZ)',
        'family': 'GEM-15 Bare-Earth DTM',
        'dem_source': 'gem15',
        'max_buffer_m': 1500.0,
        'z_max_m': 10.0,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V2c_gem15_dtm_15m': {
        'label': 'V2c: Spectral (1,500 m) + GEM-15 DTM <= 15 m',
        'family': 'GEM-15 Bare-Earth DTM',
        'dem_source': 'gem15',
        'max_buffer_m': 1500.0,
        'z_max_m': 15.0,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V2d_glo30_dem_5m': {
        'label': 'V2d: Control GLO-30 DSM <= 5 m (1,500 m)',
        'family': 'GLO-30 DSM Control',
        'dem_source': 'glo30',
        'max_buffer_m': 1500.0,
        'z_max_m': 5.0,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V2e_glo30_dem_10m': {
        'label': 'V2e: Control GLO-30 DSM <= 10 m (1,500 m)',
        'family': 'GLO-30 DSM Control',
        'dem_source': 'glo30',
        'max_buffer_m': 1500.0,
        'z_max_m': 10.0,
        'slope_max_deg': None,
        'hydro_connected': False,
    },
    'V3a_gem15_5m_slope_hydro': {
        'label': 'V3a: GEM-15 DTM <= 5 m + Slope <= 5 deg + Hydro-Connected',
        'family': 'GEM-15 Hydro-Topographic',
        'dem_source': 'gem15',
        'max_buffer_m': None,
        'z_max_m': 5.0,
        'slope_max_deg': DEFAULT_SLOPE_MAX_DEG,
        'hydro_connected': True,
    },
    'V3b_gem15_10m_slope_hydro': {
        'label': 'V3b: GEM-15 DTM <= 10 m + Slope <= 5 deg + Hydro (1,500 m)',
        'family': 'GEM-15 Hydro-Topographic',
        'dem_source': 'gem15',
        'max_buffer_m': 1500.0,
        'z_max_m': 10.0,
        'slope_max_deg': DEFAULT_SLOPE_MAX_DEG,
        'hydro_connected': True,
    },
}


# =============================================================================
# 1. Google Earth Engine Export Helpers (Native 15 m GEM-15 v1.1 + GLO-30 QA)
# =============================================================================

def download_gem15_for_scene(site: str,
                             scene_id: str,
                             bands_tif_path: str,
                             out_dir: str,
                             ee_project: Optional[str] = None,
                             include_dsm: bool = True,
                             include_glo30: bool = True,
                             pad_px_30m: int = GEM15_PAD_PX_30M,
                             overwrite: bool = False) -> dict:
    """
    Download native 15 m Google GEM-15 v1.1 bare-earth DTM (and optional DSM
    QA + Copernicus GLO-30 QA) snapped exactly 2x onto the Tanager-1 30 m UTM
    grid with configurable padding to prevent border artifacts.

    Parameters
    ----------
    site           : study site key (e.g. 'sangatta')
    scene_id       : Tanager-1 scene identifier
    bands_tif_path : path to {site}_{scene_id}_bands.tif (defines UTM grid)
    out_dir        : target directory (e.g. data/dem_gem15/)
    ee_project     : optional GEE cloud project ID (uses saved default if None)
    include_dsm    : also export GEM-15 v1.1 'dsm' band for canopy-penetration QA
    include_glo30  : also export Copernicus GLO-30 30 m DEM for QA cross-check
    pad_px_30m     : padding in 30 m Tanager pixels around the scene footprint
    overwrite      : re-download even if file already exists locally

    Returns
    -------
    dict mapping 'dtm', optional 'dsm', optional 'glo30' to saved file paths.
    """
    import ee

    if ee_project:
        ee.Initialize(project=ee_project)
    else:
        ee.Initialize()

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(bands_tif_path) as src:
        crs_epsg = src.crs.to_epsg()
        if crs_epsg is None:
            raise ValueError(f"Cannot resolve EPSG code for {bands_tif_path}")
        crs_str = f'EPSG:{crs_epsg}'
        t = src.transform
        h30, w30 = src.height, src.width
        res30 = float(abs(t.a))

    res15 = res30 / 2.0
    x0 = t.c - pad_px_30m * res30
    y0 = t.f + pad_px_30m * res30
    w15 = (w30 + 2 * pad_px_30m) * 2
    h15 = (h30 + 2 * pad_px_30m) * 2
    t15 = [res15, 0.0, x0, 0.0, -res15, y0]
    t30 = [res30, 0.0, t.c, 0.0, -res30, t.f]

    def _fetch(image, band, crs_t, width, height, dest):
        if dest.exists() and not overwrite:
            return str(dest)
        url = image.getDownloadURL({
            'bands': [band],
            'crs': crs_str,
            'crs_transform': crs_t,
            'dimensions': f'{width}x{height}',
            'format': 'GEO_TIFF',
        })
        urllib.request.urlretrieve(url, str(dest))
        return str(dest)

    gem_img = ee.ImageCollection(GEM15_ASSET_ID).mosaic().toFloat()
    saved = {}
    saved['dtm'] = _fetch(
        gem_img, 'dtm', t15, w15, h15,
        out_path_dir / f'gem15_{site}_{scene_id}_dtm.tif',
    )
    if include_dsm:
        saved['dsm'] = _fetch(
            gem_img, 'dsm', t15, w15, h15,
            out_path_dir / f'gem15_{site}_{scene_id}_dsm.tif',
        )
    if include_glo30:
        glo_img = ee.ImageCollection(GLO30_ASSET_ID).select('DEM').mosaic().toFloat()
        saved['glo30'] = _fetch(
            glo_img, 'DEM', t30, w30, h30,
            out_path_dir / f'glo30_{site}_{scene_id}_dem.tif',
        )
    return saved


# =============================================================================
# 2. Exact 15 m -> 30 m Aggregation and Terrain Slope Derivation
# =============================================================================

def aggregate_15m_to_tanager_grid(src_path: str,
                                  dst_shape: tuple,
                                  dst_transform,
                                  dst_crs) -> np.ndarray:
    """
    Aggregate a 15 m GeoTIFF (GEM-15 v1.1) onto a 30 m Tanager-1 raster grid.

    Uses exact 2x2 area-preserving NaN-aware block averaging when the source
    raster is a 2x grid-snapped subdivision in the identical CRS (zero
    sub-pixel shift and retains valid coastal sub-pixels along water edges).
    Falls back automatically to ``rasterio.warp.reproject`` with
    ``Resampling.average`` for any arbitrary CRS/grid alignment.

    Returns
    -------
    2D np.ndarray (H, W) float32 with NaN for ocean/missing pixels.
    """
    h, w = dst_shape
    with rasterio.open(src_path) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None and np.isfinite(src.nodata):
            arr[arr == src.nodata] = np.nan

        src_t = src.transform
        same_crs = (
            src.crs is not None
            and dst_crs is not None
            and src.crs.to_epsg() is not None
            and src.crs.to_epsg() == dst_crs.to_epsg()
        )
        exact_half_res = (
            abs(abs(src_t.a) * 2.0 - abs(dst_transform.a)) < 1e-3
            and abs(abs(src_t.e) * 2.0 - abs(dst_transform.e)) < 1e-3
            and abs(src_t.b) < 1e-6
            and abs(src_t.d) < 1e-6
        )

        if same_crs and exact_half_res:
            col_off_f = (dst_transform.c - src_t.c) / src_t.a
            row_off_f = (dst_transform.f - src_t.f) / src_t.e
            col_off = int(round(col_off_f))
            row_off = int(round(row_off_f))
            aligned = (
                abs(col_off_f - col_off) < 1e-3
                and abs(row_off_f - row_off) < 1e-3
                and row_off >= 0
                and col_off >= 0
                and (row_off + 2 * h) <= arr.shape[0]
                and (col_off + 2 * w) <= arr.shape[1]
            )
            if aligned:
                sub = arr[row_off:row_off + 2 * h, col_off:col_off + 2 * w]
                blocks = sub.reshape(h, 2, w, 2).transpose(0, 2, 1, 3).reshape(h, w, 4)
                n_fin = np.sum(np.isfinite(blocks), axis=2)
                sum_fin = np.where(np.isfinite(blocks), blocks, 0.0).sum(axis=2)
                out = np.where(n_fin > 0, sum_fin / np.maximum(n_fin, 1), np.nan)
                return out.astype(np.float32)

        dst = np.full(dst_shape, np.nan, dtype=np.float32)
        reproject(
            source=arr,
            destination=dst,
            src_transform=src_t,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.average,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        return dst


def load_aligned_dem(dem_path: str,
                     dst_shape: tuple,
                     dst_transform,
                     dst_crs) -> np.ndarray:
    """
    Load any elevation GeoTIFF (15 m GEM-15 or 30 m GLO-30) aligned onto the
    Tanager-1 30 m grid.
    """
    with rasterio.open(dem_path) as src:
        same_grid = (
            src.shape == dst_shape
            and src.crs is not None
            and dst_crs is not None
            and src.crs.to_epsg() == dst_crs.to_epsg()
            and abs(src.transform.a - dst_transform.a) < 1e-3
            and abs(src.transform.c - dst_transform.c) < 1e-3
            and abs(src.transform.f - dst_transform.f) < 1e-3
        )
        if same_grid:
            arr = src.read(1).astype(np.float32)
            if src.nodata is not None and np.isfinite(src.nodata):
                arr[arr == src.nodata] = np.nan
            return arr
    return aggregate_15m_to_tanager_grid(dem_path, dst_shape, dst_transform, dst_crs)


def compute_terrain_slope_deg(dtm: np.ndarray, pixel_size_m: float = 30.0) -> np.ndarray:
    """
    Compute terrain slope in degrees from a 2D elevation array using central
    finite differences (2nd order interior, 1st order boundary).
    """
    if pixel_size_m <= 0:
        raise ValueError(f"pixel_size_m must be positive, got {pixel_size_m}")
    gy, gx = np.gradient(dtm.astype(np.float64), pixel_size_m, pixel_size_m)
    slope_rad = np.arctan(np.hypot(gx, gy))
    return np.degrees(slope_rad).astype(np.float32)


# =============================================================================
# 3. Reference-Free Local Sea-Level Datum, Void Filling & Pre-Flight QA
# =============================================================================

def identify_marine_water(water_mask: np.ndarray,
                          valid_mask: np.ndarray,
                          border_px: int = 2) -> np.ndarray:
    """
    Identify ocean/estuarine water bodies connected to the outer valid scene
    boundary (8-connectivity). Falls back to the largest connected water
    component when no water body touches the valid boundary.
    """
    water = np.asarray(water_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    if not np.any(water):
        return np.zeros_like(water, dtype=bool)

    struct = np.ones((3, 3), dtype=int)
    lbl, n_comp = label(water, structure=struct)
    if n_comp == 0:
        return np.zeros_like(water, dtype=bool)

    # Outer boundary of valid scene pixels (handles rotated Tanager swaths)
    padded_inv = ~valid
    scene_edge = valid & binary_dilation(padded_inv, iterations=border_px)
    # Also include array edges where valid is True
    scene_edge[:border_px, :] |= valid[:border_px, :]
    scene_edge[-border_px:, :] |= valid[-border_px:, :]
    scene_edge[:, :border_px] |= valid[:, :border_px]
    scene_edge[:, -border_px:] |= valid[:, -border_px:]

    edge_labels = np.unique(lbl[water & scene_edge])
    edge_labels = edge_labels[edge_labels > 0]
    if len(edge_labels) > 0:
        return np.isin(lbl, edge_labels)

    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(np.argmax(sizes))


def estimate_local_water_datum(dem_raw: np.ndarray,
                               water_mask: np.ndarray,
                               valid_mask: np.ndarray,
                               nearshore_px: int = 5,
                               min_samples: int = 50) -> dict:
    """
    Estimate local coastal water surface elevation z_sea (m, EGM96) strictly
    from the scene's own MNDWI water mask and DEM (100% reference-free).

    Corrects regional EGM96 geoid and macro-tidal datum offsets (e.g., Gulf of
    Kutch in Gujarat where local nearshore water sits at ~5.1 m EGM96 versus
    ~0.2-1.0 m at humid coastal sites) so elevation ceilings z_rel = dtm - z_sea
    are physically comparable across global coastal regimes.

    Returns
    -------
    dict with keys: z_sea_m, source, n_samples, p10_m, p90_m
    """
    dem = np.asarray(dem_raw, dtype=np.float32)
    water = np.asarray(water_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    fin = np.isfinite(dem)

    marine = identify_marine_water(water, valid)
    near_marine = marine & (distance_transform_edt(marine) <= nearshore_px) & fin
    if int(near_marine.sum()) >= min_samples:
        vals = dem[near_marine]
        return {
            'z_sea_m': float(np.median(vals)),
            'source': 'nearshore_marine_water',
            'n_samples': int(len(vals)),
            'p10_m': float(np.percentile(vals, 10)),
            'p90_m': float(np.percentile(vals, 90)),
        }

    near_water = water & (distance_transform_edt(water) <= nearshore_px) & fin
    if int(near_water.sum()) >= min_samples:
        vals = dem[near_water]
        return {
            'z_sea_m': float(np.median(vals)),
            'source': 'nearshore_all_water',
            'n_samples': int(len(vals)),
            'p10_m': float(np.percentile(vals, 10)),
            'p90_m': float(np.percentile(vals, 90)),
        }

    shore_land = (~water) & fin & binary_dilation(water, iterations=2)
    if int(shore_land.sum()) >= 10:
        vals = dem[shore_land]
        return {
            'z_sea_m': float(np.percentile(vals, 10)),
            'source': 'shore_land_p10',
            'n_samples': int(len(vals)),
            'p10_m': float(np.percentile(vals, 10)),
            'p90_m': float(np.percentile(vals, 90)),
        }

    return {
        'z_sea_m': 0.0,
        'source': 'zero_fallback',
        'n_samples': 0,
        'p10_m': 0.0,
        'p90_m': 0.0,
    }


def fill_dem_voids_coastal(dem_raw: np.ndarray,
                           water_mask: np.ndarray,
                           z_sea_m: float) -> np.ndarray:
    """
    Fill GEM-15 ocean-masked NaNs and isolated 1-2 px shoreline/land voids
    purely from the scene's own DEM:
      1. Ocean/water NaNs (`water_mask & ~isfinite`) -> `z_sea_m`
      2. Remaining land NaNs -> nearest finite DEM pixel (keeps seaward-fringe
         mangroves at coastal flat elevation while keeping upland stereo voids
         at upland ridge elevation).

    Returns a 100% finite float32 elevation array ready for slope and masking.
    """
    filled = np.asarray(dem_raw, dtype=np.float32).copy()
    water = np.asarray(water_mask, dtype=bool)

    ocean_nan = water & (~np.isfinite(filled))
    filled[ocean_nan] = float(z_sea_m)

    land_nan = ~np.isfinite(filled)
    if np.any(land_nan):
        if np.any(~land_nan):
            _, idx = distance_transform_edt(land_nan, return_indices=True)
            filled[land_nan] = filled[idx[0][land_nan], idx[1][land_nan]]
        else:
            filled[land_nan] = float(z_sea_m)

    return filled.astype(np.float32)


def diagnose_gem15_site(data: dict,
                        indices: dict,
                        dtm_raw: np.ndarray,
                        dsm_raw: Optional[np.ndarray] = None,
                        glo30_raw: Optional[np.ndarray] = None) -> dict:
    """
    Run reference-free Pre-Flight QA diagnostics for Google GEM-15 v1.1 on a
    single Tanager-1 scene (coverage, EGM96 water datum, canopy penetration,
    and Copernicus GLO-30 cross-check).
    """
    mndwi = indices['MNDWI']
    savi = indices['SAVI']
    valid_t = np.isfinite(mndwi) & np.isfinite(savi)

    water_t = float(threshold_otsu(mndwi[np.isfinite(mndwi)]))
    veg_t = float(threshold_otsu(savi[np.isfinite(savi)]))
    water = (mndwi > water_t) & np.isfinite(mndwi)
    veg = (savi > veg_t) & np.isfinite(savi)

    try:
        pixel_size_m = float(abs(data['transform'].a))
    except (KeyError, AttributeError):
        pixel_size_m = 30.0

    dist_m = distance_transform_edt(~water) * pixel_size_m
    coastal_veg = veg & (~water) & (dist_m <= MAX_BUFFER_M)
    inland_veg = veg & (~water) & (dist_m > 1500.0)

    datum = estimate_local_water_datum(dtm_raw, water, valid_t)
    dtm_filled = fill_dem_voids_coastal(dtm_raw, water, datum['z_sea_m'])
    z_rel = dtm_filled - datum['z_sea_m']
    slope = compute_terrain_slope_deg(dtm_filled, pixel_size_m=pixel_size_m)

    def _med(arr, mask):
        vals = arr[mask & np.isfinite(arr)]
        return float(np.median(vals)) if len(vals) else float('nan')

    def _pct(arr, mask, q):
        vals = arr[mask & np.isfinite(arr)]
        return float(np.percentile(vals, q)) if len(vals) else float('nan')

    diag = {
        'n_valid_scene_px': int(valid_t.sum()),
        'gem15_all_cov_pct': round(100.0 * float(np.isfinite(dtm_raw[valid_t]).mean()), 2),
        'gem15_veg_cov_pct': round(100.0 * float(np.isfinite(dtm_raw[veg]).mean()), 2),
        'gem15_water_cov_pct': round(100.0 * float(np.isfinite(dtm_raw[water]).mean()), 2),
        'z_sea_m': round(datum['z_sea_m'], 3),
        'z_sea_source': datum['source'],
        'dtm_coastal_veg_med_m': round(_med(dtm_raw, coastal_veg), 2),
        'dtm_coastal_veg_p90_m': round(_pct(dtm_raw, coastal_veg, 90), 2),
        'zrel_coastal_veg_med_m': round(_med(z_rel, coastal_veg), 2),
        'zrel_coastal_veg_p90_m': round(_pct(z_rel, coastal_veg, 90), 2),
        'zrel_inland_veg_med_m': round(_med(z_rel, inland_veg), 2),
        'slope_coastal_veg_med_deg': round(_med(slope, coastal_veg), 2),
        'slope_coastal_veg_p90_deg': round(_pct(slope, coastal_veg, 90), 2),
        'slope_inland_veg_med_deg': round(_med(slope, inland_veg), 2),
    }

    if dsm_raw is not None:
        with np.errstate(invalid='ignore'):
            chm_qa = dsm_raw - dtm_raw
        diag['qa_dsm_minus_dtm_med_m'] = round(_med(chm_qa, coastal_veg), 2)
        diag['qa_dsm_minus_dtm_p90_m'] = round(_pct(chm_qa, coastal_veg, 90), 2)

    if glo30_raw is not None:
        with np.errstate(invalid='ignore'):
            diff_glo = dtm_raw - glo30_raw
        diag['glo30_all_cov_pct'] = round(100.0 * float(np.isfinite(glo30_raw[valid_t]).mean()), 2)
        diag['glo30_coastal_veg_med_m'] = round(_med(glo30_raw, coastal_veg), 2)
        diag['qa_dtm_minus_glo30_med_m'] = round(_med(diff_glo, coastal_veg), 2)
        diag['qa_dtm_minus_glo30_p10_m'] = round(_pct(diff_glo, coastal_veg, 10), 2)

    return diag


# =============================================================================
# 4. Reference-Free DEM-Enhanced Coastal Candidate Mask Variants (V0 - V3)
# =============================================================================

def compute_dem_coastal_candidate_mask(data: dict,
                                       indices: dict,
                                       dtm_raw: Optional[np.ndarray] = None,
                                       variant: str = 'V0_baseline_500m',
                                       return_diagnostics: bool = False):
    """
    Build a reference-free coastal candidate mask for a specified Step 4
    spatial-constraint variant (`V0`-`V3`).

    - Spectral-only variants (`V0`, `V1a`, `V1b`) delegate directly to
      `compute_coastal_candidate_mask()` for bit-exact parity with baseline.
    - DEM variants (`V2*`, `V3*`) normalize raw elevation by the scene's
      unsupervised local marine water datum `z_sea` (`z_rel = dtm - z_sea`),
      apply bare-earth elevation ceiling `z_rel <= z_max_m`, and optionally
      enforce gentle terrain slope (`slope <= slope_max_deg`) and 8-connected
      lowland hydrological connectivity to marine boundary water.

    Returns
    -------
    candidate_mask : 2D bool np.ndarray
    diagnostics    : dict (when return_diagnostics=True)
    """
    if variant not in MASK_VARIANTS:
        raise ValueError(
            f"Unknown mask variant '{variant}'. Expected one of {list(MASK_VARIANTS)}."
        )
    spec = MASK_VARIANTS[variant]

    # Pure spectral variants: exact delegation to locked baseline function
    if spec['dem_source'] == 'none':
        mask, diag = compute_coastal_candidate_mask(
            data, indices, max_buffer_m=spec['max_buffer_m'], return_diagnostics=True
        )
        diag['variant'] = variant
        diag['z_sea_m'] = float('nan')
        return (mask, diag) if return_diagnostics else mask

    if dtm_raw is None:
        raise ValueError(f"Variant '{variant}' requires dtm_raw (got None).")

    mndwi = indices['MNDWI']
    savi = indices['SAVI']
    valid_t = np.isfinite(mndwi) & np.isfinite(savi)

    water_t = float(threshold_otsu(mndwi[np.isfinite(mndwi)]))
    veg_t = float(threshold_otsu(savi[np.isfinite(savi)]))
    water_mask = (mndwi > water_t) & np.isfinite(mndwi)
    veg_mask = (savi > veg_t) & np.isfinite(savi)

    try:
        pixel_size_m = float(abs(data['transform'].a))
    except (KeyError, AttributeError):
        pixel_size_m = 30.0

    # Local reference-free marine water datum & void-filled DTM
    datum = estimate_local_water_datum(dtm_raw, water_mask, valid_t)
    z_sea = datum['z_sea_m']
    dtm_filled = fill_dem_voids_coastal(dtm_raw, water_mask, z_sea)
    z_rel = dtm_filled - z_sea

    # Topographic lowland mask
    lowland = z_rel <= float(spec['z_max_m'])
    slope_deg = None
    if spec['slope_max_deg'] is not None:
        slope_deg = compute_terrain_slope_deg(dtm_filled, pixel_size_m=pixel_size_m)
        lowland = lowland & (slope_deg <= float(spec['slope_max_deg']))

    # Optional lowland hydrological connectivity to marine water
    if spec['hydro_connected']:
        marine = identify_marine_water(water_mask, valid_t)
        # Water OR flat lowland forms a contiguous coastal plain from the sea
        floodplain = (water_mask | lowland) & valid_t
        struct = np.ones((3, 3), dtype=int)
        lbl, _ = label(floodplain, structure=struct)
        marine_lbls = np.unique(lbl[marine])
        marine_lbls = marine_lbls[marine_lbls > 0]
        if len(marine_lbls) > 0:
            lowland = lowland & np.isin(lbl, marine_lbls)

    # Optional horizontal coastal buffer envelope (adaptive Otsu capped at max_buffer_m)
    dist_px = distance_transform_edt(~water_mask)
    if spec['max_buffer_m'] is not None:
        dist_veg = dist_px[veg_mask & np.isfinite(dist_px)]
        buffer_otsu_px = float(threshold_otsu(dist_veg)) if len(dist_veg) > 0 else 0.0
        max_buf_px = float(spec['max_buffer_m']) / pixel_size_m
        buffer_t_px = min(buffer_otsu_px, max_buf_px)
        within_buf = dist_px < buffer_t_px
        buffer_t_m = buffer_t_px * pixel_size_m
    else:
        within_buf = np.ones_like(veg_mask, dtype=bool)
        buffer_t_m = float('inf')

    candidate = veg_mask & (~water_mask) & lowland & within_buf & valid_t

    if return_diagnostics:
        diag = {
            'variant': variant,
            'water_t': water_t,
            'veg_t': veg_t,
            'z_sea_m': z_sea,
            'z_sea_source': datum['source'],
            'z_max_m': spec['z_max_m'],
            'slope_max_deg': spec['slope_max_deg'],
            'hydro_connected': spec['hydro_connected'],
            'buffer_t_m': buffer_t_m,
            'n_candidate_px': int(candidate.sum()),
            'candidate_pct': round(100.0 * float(candidate.mean()), 2),
            'dtm_filled': dtm_filled,
            'z_rel': z_rel,
            'slope_deg': slope_deg,
            'water_mask': water_mask,
            'veg_mask': veg_mask,
        }
        return candidate, diag

    return candidate


# =============================================================================
# 5. Dual-Domain Independent Validation (Candidate-Zone + Full-Scene vs GMW)
# =============================================================================

def evaluate_dual_domain(extent_map: np.ndarray,
                         gmw_raster: np.ndarray,
                         candidate_mask: np.ndarray,
                         valid_scene_mask: Optional[np.ndarray] = None) -> dict:
    """
    Evaluate a binary predicted extent map (1/0/-1) against independent GMW
    validation polygons on BOTH distinct evaluation domains:
      1. Candidate-zone domain (directly comparable to Objective 1 & 2A
         candidate-zone benchmarks; never interchangeable with full-scene).
      2. Full-scene valid domain (apples-to-apples comparison across different
         candidate mask geometries, plus GMW spatial coverage %).
    """
    ext = np.asarray(extent_map)
    gmw = (np.asarray(gmw_raster) == 1)
    cand = np.asarray(candidate_mask, dtype=bool)

    valid_full = (ext != -1)
    if valid_scene_mask is not None:
        valid_full = valid_full & np.asarray(valid_scene_mask, dtype=bool)

    valid_cand = valid_full & cand

    def _metrics(dom):
        yp = (ext[dom] == 1).astype(np.int8)
        yt = gmw[dom].astype(np.int8)
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        return {
            'OA': float(accuracy_score(yt, yp)) if len(yt) else float('nan'),
            'Kappa': float(cohen_kappa_score(yt, yp)) if len(yt) else float('nan'),
            'Precision': float(precision_score(yt, yp, zero_division=0)),
            'Recall': float(recall_score(yt, yp, zero_division=0)),
            'F1': float(f1_score(yt, yp, zero_division=0)),
            'IoU': float(tp / max(tp + fp + fn, 1)),
            'TP': int(tp),
            'FP': int(fp),
            'FN': int(fn),
            'TN': int(tn),
        }

    mc = _metrics(valid_cand)
    mf = _metrics(valid_full)

    n_gmw_full = int((gmw & valid_full).sum())
    n_gmw_cand = int((gmw & valid_cand).sum())
    gmw_cov_pct = 100.0 * n_gmw_cand / max(n_gmw_full, 1)

    return {
        'n_cand_px': int(valid_cand.sum()),
        'n_pred_px': int(((ext == 1) & valid_full).sum()),
        'n_gmw_full_px': n_gmw_full,
        'n_gmw_cand_px': n_gmw_cand,
        'gmw_cov_pct': float(gmw_cov_pct),
        'cand_OA': mc['OA'],
        'cand_Kappa': mc['Kappa'],
        'cand_Precision': mc['Precision'],
        'cand_Recall': mc['Recall'],
        'cand_F1': mc['F1'],
        'cand_IoU': mc['IoU'],
        'full_OA': mf['OA'],
        'full_Kappa': mf['Kappa'],
        'full_Precision': mf['Precision'],
        'full_Recall': mf['Recall'],
        'full_F1': mf['F1'],
        'full_IoU': mf['IoU'],
    }
