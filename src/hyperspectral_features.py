# =============================================================================
# hyperspectral_features.py
# Physics-based VSWIR spectral-shape features (Tier C) and clean full-spectrum
# / anchor-fitted PCA extraction utilities for Objective 3 (Cross-Scenario
# Feature-Dimensionality Comparison:
# notebooks/journal/04_feature_dimensionality_ablation.ipynb).
#
# Strict scientific guardrail:
#   - All feature extractors are purely spectral/physical (100% reference-free).
#   - PCA and feature scalers are fit strictly on the Sangatta anchor scene
#     and applied to unseen target scenes without leakage.
#   - Memory-safe band-by-band HDF5 slicing avoids loading multiple full
#     426-band cubes into Google Colab RAM simultaneously.
# =============================================================================

import os
import h5py
import numpy as np
from pathlib import Path

try:
    import pyproj
    _proj_data = pyproj.datadir.get_data_dir()
    os.environ.setdefault('PROJ_LIB', _proj_data)
    os.environ.setdefault('PROJ_DATA', _proj_data)
except Exception:
    pass

import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE
from src.preprocessing import _parse_pixel, _parse_ul


EPS = 1e-10
REFLECTANCE_PATH = 'HDFEOS/GRIDS/HYP/Data Fields/surface_reflectance'

# Physics-based VSWIR spectral windows (all inside clean atmospheric windows,
# avoiding 1340-1460 nm and 1780-1970 nm water-vapor absorption bands)
SCENARIO_C_WINDOWS = {
    'CWAD_970'      : (920.0, 1060.0),    # Canopy liquid water absorption ~970 nm
    'CWAD_1200'     : (1110.0, 1280.0),   # Canopy liquid water absorption ~1200 nm
    'RED_MAX_DERIV' : (670.0, 760.0),     # Red-edge max 1st derivative magnitude
    'SWIR2_AD_2200' : (2050.0, 2290.0),   # SWIR2 lignocellulose/substrate depth ~2100-2250 nm
}

SCENARIO_C_FEATURES = tuple(SCENARIO_C_WINDOWS.keys())

# Standard atmospheric water-vapor absorption and sensor edge exclusion ranges (nm)
WATER_VAPOR_EXCLUDE_RANGES = (
    (0.0, 400.0),
    (1340.0, 1460.0),
    (1780.0, 1970.0),
    (2450.0, 3000.0),
)


# =============================================================================
# 1. Physics-Based VSWIR Spectral-Shape Features (Scenario C)
# =============================================================================

def compute_continuum_removed_depth(reflectance: np.ndarray,
                                    wavelengths: np.ndarray,
                                    left_nm: float,
                                    right_nm: float,
                                    tolerance_nm: float = 15.0) -> np.ndarray:
    """
    Compute maximum linear continuum-removed absorption depth within
    [left_nm, right_nm] per pixel:
        C(wl) = R_L + ((wl - wl_L) / (wl_R - wl_L)) * (R_R - R_L)
        CR(wl) = R(wl) / C(wl)
        depth  = max_{wl in window}(1 - CR(wl)), clipped to [0, 1]

    References
    ----------
    Clark & Roush (1984) doi:10.1029/JB089iB07p06329 (continuum removal)
    Gao & Goetz (1990) doi:10.1029/JB095iB04p03549 (canopy water 970/1200 nm)
    Kokaly & Clark (1999) doi:10.1016/S0034-4257(98)00084-4 (SWIR2 absorption)

    Parameters
    ----------
    reflectance : 3D np.ndarray (B, H, W), float32, nodata as NaN
    wavelengths : 1D np.ndarray (B,), nm
    left_nm     : left continuum shoulder wavelength (nm)
    right_nm    : right continuum shoulder wavelength (nm)
    tolerance_nm: maximum allowed gap to nearest sensor band

    Returns
    -------
    2D np.ndarray (H, W) float32 in [0, 1], NaN where endpoints or window invalid.
    """
    wl = np.asarray(wavelengths, dtype=np.float32)
    i_left = int(np.argmin(np.abs(wl - left_nm)))
    i_right = int(np.argmin(np.abs(wl - right_nm)))

    if abs(float(wl[i_left]) - left_nm) > tolerance_nm:
        raise ValueError(f"No band within {tolerance_nm} nm of left_nm={left_nm} nm")
    if abs(float(wl[i_right]) - right_nm) > tolerance_nm:
        raise ValueError(f"No band within {tolerance_nm} nm of right_nm={right_nm} nm")
    if i_right - i_left < 2:
        raise ValueError(f"Too few bands in [{left_nm}, {right_nm}] nm window")

    sub = reflectance[i_left:i_right + 1].astype(np.float32)
    wl_win = wl[i_left:i_right + 1]
    frac = ((wl_win - wl_win[0]) / max(float(wl_win[-1] - wl_win[0]), EPS)).astype(np.float32)

    r_left = sub[0]
    r_right = sub[-1]

    # Linear continuum across window: shape (n_win, H, W)
    continuum = r_left[None, :, :] + frac[:, None, None] * (r_right - r_left)[None, :, :]

    # Require positive finite continuum endpoints and at least half of interior bands finite
    n_win = sub.shape[0]
    finite_count = np.sum(np.isfinite(sub), axis=0)
    valid_px = (
        np.isfinite(r_left)
        & np.isfinite(r_right)
        & (r_left > 1e-4)
        & (r_right > 1e-4)
        & (finite_count >= max(3, n_win // 2))
    )

    with np.errstate(divide='ignore', invalid='ignore'):
        cr = np.where(continuum > 1e-4, sub / continuum, np.nan)
        depth_stack = 1.0 - cr
        # Suppress all-NaN slice warning by filling invalid pixels before nanmax
        depth = np.full(r_left.shape, np.nan, dtype=np.float32)
        if np.any(valid_px):
            valid_depths = depth_stack[:, valid_px]
            max_d = np.nanmax(valid_depths, axis=0)
            depth[valid_px] = np.clip(max_d, 0.0, 1.0).astype(np.float32)

    return depth


def compute_red_edge_max_derivative(reflectance: np.ndarray,
                                    wavelengths: np.ndarray,
                                    left_nm: float = 670.0,
                                    right_nm: float = 760.0,
                                    tolerance_nm: float = 10.0) -> np.ndarray:
    """
    Compute the maximum first-derivative reflectance magnitude max(dR / dwl)
    across the red-edge ramp [left_nm, right_nm] (units: reflectance per nm).

    Complements REIP (which gives the wavelength position of peak slope) by
    quantifying the steepness of the chlorophyll/LAI red-edge transition.

    Reference: Lassalle et al. (2023) doi:10.1016/j.isprsjprs.2022.12.003
    """
    wl = np.asarray(wavelengths, dtype=np.float32)
    i_left = int(np.argmin(np.abs(wl - left_nm)))
    i_right = int(np.argmin(np.abs(wl - right_nm)))

    if abs(float(wl[i_left]) - left_nm) > tolerance_nm:
        raise ValueError(f"No band within {tolerance_nm} nm of {left_nm} nm")
    if abs(float(wl[i_right]) - right_nm) > tolerance_nm:
        raise ValueError(f"No band within {tolerance_nm} nm of {right_nm} nm")
    if i_right - i_left < 2:
        raise ValueError(f"Too few bands in [{left_nm}, {right_nm}] nm window")

    sub = reflectance[i_left:i_right + 1].astype(np.float32)
    wl_win = wl[i_left:i_right + 1]

    dR = np.diff(sub, axis=0)
    dwl = np.diff(wl_win).astype(np.float32)
    deriv = dR / dwl[:, None, None]

    valid_px = np.all(np.isfinite(sub), axis=0)
    out = np.full(sub.shape[1:], np.nan, dtype=np.float32)
    if np.any(valid_px):
        max_slope = np.max(deriv[:, valid_px], axis=0)
        max_slope = np.where(max_slope > 0.0, max_slope, np.nan)
        out[valid_px] = max_slope.astype(np.float32)
    return out


def compute_scenario_c_features(data: dict) -> dict:
    """
    Compute all 4 Scenario C physics-based VSWIR spectral-shape features from
    a full 426-band Tanager cube (output of preprocessing.load_hdf5()).

    Returns
    -------
    dict with keys: 'CWAD_970', 'CWAD_1200', 'RED_MAX_DERIV', 'SWIR2_AD_2200'
    (each 2D float32 array on the HDF5 grid).
    """
    refl = data['reflectance']
    wl = data['wavelengths']

    feats = {
        'CWAD_970': compute_continuum_removed_depth(
            refl, wl, *SCENARIO_C_WINDOWS['CWAD_970']
        ),
        'CWAD_1200': compute_continuum_removed_depth(
            refl, wl, *SCENARIO_C_WINDOWS['CWAD_1200']
        ),
        'RED_MAX_DERIV': compute_red_edge_max_derivative(
            refl, wl, *SCENARIO_C_WINDOWS['RED_MAX_DERIV']
        ),
        'SWIR2_AD_2200': compute_continuum_removed_depth(
            refl, wl, *SCENARIO_C_WINDOWS['SWIR2_AD_2200']
        ),
    }

    for name, arr in feats.items():
        n_val = int(np.isfinite(arr).sum())
        mean_v = float(np.nanmean(arr)) if n_val > 0 else float('nan')
        print(f"  {name:<15}: valid={n_val:>8,} px | mean={mean_v:.4f}")
    return feats


def save_shape_features_geotiff(features: dict,
                                output_path: str,
                                reference_meta: dict) -> str:
    """
    Write Scenario C 4-band spectral-shape feature stack to a compressed
    float32 GeoTIFF with band-name tags (on the HDF5 grid).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(SCENARIO_C_FEATURES)
    arrays = [features[n].astype(np.float32) for n in names]
    h, w = arrays[0].shape

    with rasterio.open(
        output_path, 'w',
        driver='GTiff',
        height=h,
        width=w,
        count=len(names),
        dtype='float32',
        crs=reference_meta['crs'],
        transform=reference_meta['transform'],
        nodata=float('nan'),
        compress='lzw',
    ) as dst:
        for i, (arr, name) in enumerate(zip(arrays, names), start=1):
            dst.write(arr, i)
            dst.update_tags(i, name=name)

    print(f"  Shape GeoTIFF  : {output_path.name} ({len(names)} bands)")
    return str(output_path)


def load_shape_features_resampled(tif_path: str,
                                  dst_shape: tuple,
                                  dst_transform,
                                  dst_crs) -> dict:
    """
    Load Scenario C shape-feature GeoTIFF and bilinearly resample every band
    onto the 6-band indices GeoTIFF grid (matching _resample_to_grid in NB02/03).
    """
    out = {}
    with rasterio.open(tif_path) as src:
        for i in range(1, src.count + 1):
            name = src.tags(i).get('name', SCENARIO_C_FEATURES[i - 1])
            dst = np.full(dst_shape, np.nan, dtype=np.float32)
            reproject(
                source=src.read(i).astype(np.float32),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
            out[name] = dst
    return out


# =============================================================================
# 2. Clean 426-Band Filtering and Memory-Safe Candidate-Zone Spectral Extraction
# =============================================================================

def select_clean_vswir_bands(wavelengths: np.ndarray,
                             exclude_ranges: tuple = WATER_VAPOR_EXCLUDE_RANGES) -> np.ndarray:
    """
    Return boolean mask of VSWIR bands outside atmospheric water-vapor
    absorption windows and extreme sensor edge channels.
    """
    wl = np.asarray(wavelengths, dtype=np.float32)
    keep = np.ones(len(wl), dtype=bool)
    for lo, hi in exclude_ranges:
        keep &= ~((wl >= lo) & (wl <= hi))
    return keep


def _read_hdf5_grid_meta(h5_file) -> dict:
    """Read HDF5 dimensions, wavelengths, CRS, and affine transform without loading cube."""
    ds = h5_file[REFLECTANCE_PATH]
    n_bands, h_h5, w_h5 = ds.shape
    wavelengths = np.linspace(380.0, 2500.0, n_bands).astype(np.float32)
    epsg = int(h5_file['HDFEOS/GRIDS/HYP'].attrs['epsg_code'])
    crs = CRS.from_wkt(pyproj.CRS.from_epsg(epsg).to_wkt())
    meta_str = h5_file['HDFEOS INFORMATION/StructMetadata.0'][()].decode()
    ul = _parse_ul(meta_str)
    pixel = _parse_pixel(meta_str)
    transform = Affine(pixel, 0, ul[0], 0, -pixel, ul[1])
    return {
        'n_bands': n_bands,
        'shape': (h_h5, w_h5),
        'wavelengths': wavelengths,
        'crs': crs,
        'transform': transform,
    }


def extract_masked_spectra_from_cube(h5_data: dict,
                                     target_transform,
                                     target_crs,
                                     pixel_mask: np.ndarray,
                                     exclude_water_vapor: bool = True) -> dict:
    """
    Extract clean VSWIR spectra for all True pixels in ``pixel_mask`` directly
    from an already-loaded ``load_hdf5()`` dictionary (single-pass HDF5 I/O,
    avoiding a second Google Drive read).

    Parameters
    ----------
    h5_data             : dict from preprocessing.load_hdf5()
    target_transform    : affine transform of pixel_mask (GeoTIFF bands grid)
    target_crs          : CRS of pixel_mask
    pixel_mask          : 2D bool array (e.g. full valid mask on training anchor
                          or coastal candidate_mask on transfer sites)
    exclude_water_vapor : if True, exclude atmospheric water-vapor/edge ranges

    Returns
    -------
    dict with keys: spectra (n_px, n_clean_bands), wavelengths, band_indices,
                    rows, cols, in_bounds
    """
    rows, cols = np.nonzero(pixel_mask)
    rows = rows.astype(np.int32)
    cols = cols.astype(np.int32)

    xs = target_transform.c + (cols + 0.5) * target_transform.a + (rows + 0.5) * target_transform.b
    ys = target_transform.f + (cols + 0.5) * target_transform.d + (rows + 0.5) * target_transform.e

    refl = h5_data['reflectance']
    wl = h5_data['wavelengths']
    h5_crs = h5_data['crs']
    h5_transform = h5_data['transform']
    _, h_h5, w_h5 = refl.shape

    if str(target_crs) != str(h5_crs):
        transformer = pyproj.Transformer.from_crs(
            pyproj.CRS.from_wkt(target_crs.to_wkt()),
            pyproj.CRS.from_wkt(h5_crs.to_wkt()),
            always_xy=True,
        )
        xs, ys = transformer.transform(xs, ys)

    inv_t = ~h5_transform
    h5_cols = np.floor(inv_t.c + xs * inv_t.a + ys * inv_t.b).astype(np.int32)
    h5_rows = np.floor(inv_t.f + xs * inv_t.d + ys * inv_t.e).astype(np.int32)

    in_bounds = (
        (h5_rows >= 0) & (h5_rows < h_h5)
        & (h5_cols >= 0) & (h5_cols < w_h5)
    )

    if exclude_water_vapor:
        keep_mask = select_clean_vswir_bands(wl)
    else:
        keep_mask = np.ones(len(wl), dtype=bool)
    band_indices = np.nonzero(keep_mask)[0].astype(np.int32)

    n_px = len(rows)
    n_clean = len(band_indices)
    spectra = np.full((n_px, n_clean), np.nan, dtype=np.float32)

    r_ok = h5_rows[in_bounds]
    c_ok = h5_cols[in_bounds]
    for j, b_idx in enumerate(band_indices):
        vals = refl[int(b_idx), r_ok, c_ok].astype(np.float32)
        vals[vals <= -9999.0] = np.nan
        spectra[in_bounds, j] = vals

    return {
        'spectra'     : spectra,
        'wavelengths' : wl[band_indices],
        'band_indices': band_indices,
        'rows'        : rows,
        'cols'        : cols,
        'cand_rows'   : rows,
        'cand_cols'   : cols,
        'in_bounds'   : in_bounds,
    }


def extract_candidate_spectra_from_hdf5(h5_path: str,
                                        target_transform,
                                        target_crs,
                                        candidate_mask: np.ndarray,
                                        exclude_water_vapor: bool = True,
                                        h5_data: dict = None) -> dict:
    """
    Memory-safe extraction of clean VSWIR spectra for every pixel inside
    candidate_mask directly from a Tanager-1 HDF5 file (or from an already
    loaded ``h5_data`` dict to avoid a second disk read).

    Instead of allocating a full resampled (426, H, W) cube in RAM, this maps
    each candidate pixel's center coordinate (x, y) into the HDF5 grid and
    streams one 2D band slice at a time (~2.7 MB/slice).

    Returns
    -------
    dict with keys:
        'spectra'     : np.ndarray (n_cand, n_clean_bands) float32 (NaN where invalid)
        'wavelengths' : np.ndarray (n_clean_bands,) float32
        'band_indices': np.ndarray (n_clean_bands,) int32
        'rows'        : np.ndarray (n_cand,) int32 (rows on target_transform grid)
        'cols'        : np.ndarray (n_cand,) int32 (cols on target_transform grid)
        'cand_rows'   : alias of 'rows'
        'cand_cols'   : alias of 'cols'
        'in_bounds'   : np.ndarray (n_cand,) bool
    """
    if h5_data is not None:
        return extract_masked_spectra_from_cube(
            h5_data,
            target_transform=target_transform,
            target_crs=target_crs,
            pixel_mask=candidate_mask,
            exclude_water_vapor=exclude_water_vapor,
        )

    cand_rows, cand_cols = np.nonzero(candidate_mask)
    cand_rows = cand_rows.astype(np.int32)
    cand_cols = cand_cols.astype(np.int32)

    # Pixel center coordinates in target CRS
    xs = target_transform.c + (cand_cols + 0.5) * target_transform.a + (cand_rows + 0.5) * target_transform.b
    ys = target_transform.f + (cand_cols + 0.5) * target_transform.d + (cand_rows + 0.5) * target_transform.e

    with h5py.File(h5_path, 'r') as f:
        meta = _read_hdf5_grid_meta(f)
        h_h5, w_h5 = meta['shape']
        wl = meta['wavelengths']
        h5_crs = meta['crs']
        h5_transform = meta['transform']

        # Reproject coordinates only if CRS differs
        if str(target_crs) != str(h5_crs):
            transformer = pyproj.Transformer.from_crs(
                pyproj.CRS.from_wkt(target_crs.to_wkt()),
                pyproj.CRS.from_wkt(h5_crs.to_wkt()),
                always_xy=True,
            )
            xs, ys = transformer.transform(xs, ys)

        inv_t = ~h5_transform
        h5_cols = np.floor(inv_t.c + xs * inv_t.a + ys * inv_t.b).astype(np.int32)
        h5_rows = np.floor(inv_t.f + xs * inv_t.d + ys * inv_t.e).astype(np.int32)

        in_bounds = (
            (h5_rows >= 0) & (h5_rows < h_h5)
            & (h5_cols >= 0) & (h5_cols < w_h5)
        )

        if exclude_water_vapor:
            keep_mask = select_clean_vswir_bands(wl)
        else:
            keep_mask = np.ones(len(wl), dtype=bool)
        band_indices = np.nonzero(keep_mask)[0].astype(np.int32)

        ds = f[REFLECTANCE_PATH]
        n_cand = len(cand_rows)
        n_clean = len(band_indices)
        spectra = np.full((n_cand, n_clean), np.nan, dtype=np.float32)

        r_ok = h5_rows[in_bounds]
        c_ok = h5_cols[in_bounds]

        for j, b_idx in enumerate(band_indices):
            band_2d = ds[int(b_idx), :, :].astype(np.float32)
            vals = band_2d[r_ok, c_ok]
            vals[vals <= -9999.0] = np.nan
            spectra[in_bounds, j] = vals

    return {
        'spectra'     : spectra,
        'wavelengths' : wl[band_indices],
        'band_indices': band_indices,
        'rows'        : cand_rows,
        'cols'        : cand_cols,
        'cand_rows'   : cand_rows,
        'cand_cols'   : cand_cols,
        'in_bounds'   : in_bounds,
    }


def filter_globally_valid_bands(spectra_by_site: dict,
                                min_finite_frac: float = 0.90) -> np.ndarray:
    """
    Return boolean mask of spectral bands that have >= min_finite_frac finite
    pixels across ALL sites in spectra_by_site, ensuring identical clean band
    columns for full-spectrum and PCA models.
    """
    first = next(iter(spectra_by_site.values()))
    keep = np.ones(first.shape[1], dtype=bool)
    for arr in spectra_by_site.values():
        frac = np.mean(np.isfinite(arr), axis=0)
        keep &= (frac >= min_finite_frac)
    return keep


# =============================================================================
# 3. Zero-Leakage Anchor PCA Pipeline (Baseline D1)
# =============================================================================

def fit_transform_anchor_pca(X_anchor: np.ndarray,
                             X_targets: dict,
                             n_components: int = 15,
                             random_state: int = RANDOM_STATE) -> tuple:
    """
    Fit median-imputer + StandardScaler + PCA strictly on the anchor scene
    (Sangatta) and transform all target scenes without data leakage.

    Returns
    -------
    (pca_pipeline, transformed_dict, explained_variance_ratio)
    """
    n_comp = min(int(n_components), X_anchor.shape[1], X_anchor.shape[0])
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_comp, random_state=random_state)),
    ])
    pipe.fit(X_anchor)

    transformed = {}
    for site, X_site in X_targets.items():
        transformed[site] = pipe.transform(X_site).astype(np.float32)

    evr = pipe.named_steps['pca'].explained_variance_ratio_
    return pipe, transformed, evr


# =============================================================================
# 4. Controlled Objective 3 Feature-Tier Registry
# =============================================================================

# Active native Planet Tanager-1 tiers evaluated in Objective 3 (journal workflow)
NATIVE_FEATURE_TIERS = (
    'Tier_A_Tanager_9feat',
    'Tier_C_Shape_13feat',
    'Tier_D1_PCA15',
    'Tier_D2_FullVSWIR',
)

# Full tier registry (retains archived Tier_B_S2eq_8feat key for backward compatibility)
FEATURE_TIERS = {
    'Tier_B_S2eq_8feat': {
        'label': 'Archived S2A SRF Control (8 broadband feat, no REIP)',
        'n_features_desc': '8',
    },
    'Tier_A_Tanager_9feat': {
        'label': 'Tier A: Tanager-1 Narrowband + REIP (9 feat, baseline)',
        'n_features_desc': '9',
    },
    'Tier_C_Shape_13feat': {
        'label': 'Tier C: Tier A + 4 VSWIR Spectral-Shape Features (13 feat)',
        'n_features_desc': '13',
    },
    'Tier_D1_PCA15': {
        'label': 'Tier D1: Anchor-Fitted PCA-15 (Full Clean VSWIR)',
        'n_features_desc': '15 PCs',
    },
    'Tier_D2_FullVSWIR': {
        'label': 'Tier D2: Full Clean VSWIR Reflectance (348 bands)',
        'n_features_desc': '348 bands',
    },
}
