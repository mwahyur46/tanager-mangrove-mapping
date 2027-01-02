# =============================================================================
# threshold_ablation.py
# Reference-free adaptive thresholding and unsupervised pseudo-labeling
# methods for Objective 2A (Spectral Enhancement) ablation experiments
# (notebooks/journal/01_adaptive_threshold_ablation.ipynb).
#
# Methodological notes:
#   - Evaluates alternative 1D (KDE, Li, Kittler-Illingworth, asinh-Otsu,
#     1D-GMM) and multivariate (2D-GMM, 3D-GMM) thresholding strategies (M0-M9).
#   - KDE (M1_kde_ndmi) is evaluated as an alternative 1D NDMI threshold
#     refinement and is NOT part of the final S9 hybrid configuration.
#   - 2D-GMM (M6_gmm2d_raw) supplies high-confidence target-scene pseudo-labels
#     for the in-domain branch of S6 and S9 in src/domain_calibration.py.
#
# Strict scientific guardrail:
#   Every method in this module is 100% unsupervised / reference-free.
#   GMW v4.1 (validation-only) is NEVER read or used by any function here.
#   The Objective 1 baseline (src/preprocessing.py) is preserved unchanged;
#   this module extends it for controlled Objective 2A ablations.
# =============================================================================

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from skimage.filters import threshold_li, threshold_otsu
from sklearn.mixture import GaussianMixture

from src.config import RANDOM_STATE
from src.preprocessing import detect_bimodal_threshold


EPS = 1e-10


# =============================================================================
# 1. Helper: extract valid 1D values inside candidate mask
# =============================================================================

def _extract_valid_flat(index_array: np.ndarray,
                        valid_mask: np.ndarray = None) -> np.ndarray:
    """Return finite 1D float64 values constrained to valid_mask if given."""
    if valid_mask is not None:
        mask = valid_mask & np.isfinite(index_array)
        return index_array[mask].astype(np.float64).ravel()
    return index_array[np.isfinite(index_array)].astype(np.float64).ravel()


def _apply_forward_transform(vals: np.ndarray, transform: str) -> np.ndarray:
    if transform is None or transform == 'none':
        return vals
    if transform == 'asinh':
        return np.arcsinh(vals)
    raise ValueError(f"Unsupported transform '{transform}'. Expected None/'none' or 'asinh'.")


def _apply_inverse_transform(val: float, transform: str) -> float:
    if transform is None or transform == 'none':
        return float(val)
    if transform == 'asinh':
        return float(np.sinh(val))
    raise ValueError(f"Unsupported transform '{transform}'. Expected None/'none' or 'asinh'.")


# =============================================================================
# 2. 1D Unsupervised Threshold Detectors
# =============================================================================

def detect_kde_valley_threshold(index_array: np.ndarray,
                                valid_mask: np.ndarray = None,
                                n_grid: int = 512,
                                bw_scale: float = 1.0,
                                min_prominence_frac: float = 0.02,
                                min_peak_distance_frac: float = 0.08) -> tuple:
    """
    Detect threshold at the valley between the two dominant modes of a
    Gaussian KDE-smoothed density estimate (Scott's rule bandwidth).
    Falls back to Otsu when fewer than two prominent peaks exist.

    Uses fine-grid binned Gaussian convolution, which matches exact Gaussian
    KDE to <1e-4 while running in milliseconds on 10^5+ pixels.

    References
    ----------
    Scott (1992) Multivariate Density Estimation (Scott's rule bandwidth).
    Otsu (1979) doi:10.1109/TSMC.1979.4310076 (unimodal fallback).

    Returns
    -------
    (float, str) : (threshold, method_tag in {'kde_bimodal', 'kde_otsu_fallback', 'empty'})
    """
    flat = _extract_valid_flat(index_array, valid_mask)
    if len(flat) == 0:
        return float('nan'), 'empty'

    vmin = float(np.min(flat))
    vmax = float(np.max(flat))
    if vmax - vmin <= EPS:
        return vmin, 'kde_otsu_fallback'

    # Scott's rule bandwidth for 1D Gaussian KDE
    std = float(np.std(flat, ddof=1)) if len(flat) > 1 else 0.0
    iqr = float(np.subtract(*np.percentile(flat, [75, 25])))
    # Silverman's robust scale avoids over-smoothing on skewed/heavy-tailed data
    robust_scale = min(std, iqr / 1.349) if iqr > EPS else std
    if robust_scale <= EPS:
        return float(threshold_otsu(flat)), 'kde_otsu_fallback'

    bandwidth = bw_scale * 1.06 * robust_scale * (len(flat) ** (-0.2))
    bin_width = (vmax - vmin) / float(n_grid)
    sigma_bins = max(bandwidth / max(bin_width, EPS), 1.0)

    counts, edges = np.histogram(flat, bins=n_grid, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = gaussian_filter1d(counts.astype(np.float64), sigma=sigma_bins, mode='nearest')

    min_dist = max(1, int(round(min_peak_distance_frac * n_grid)))
    min_prom = float(min_prominence_frac) * float(np.max(density))
    peaks, _ = find_peaks(density, distance=min_dist, prominence=min_prom)

    if len(peaks) >= 2:
        top2 = np.sort(peaks[np.argsort(density[peaks])[-2:]])
        valley_idx = int(np.argmin(density[top2[0]:top2[1] + 1])) + int(top2[0])
        return float(centers[valley_idx]), 'kde_bimodal'

    return float(threshold_otsu(flat)), 'kde_otsu_fallback'


def detect_li_threshold(index_array: np.ndarray,
                        valid_mask: np.ndarray = None,
                        transform: str = 'none') -> tuple:
    """
    Li's Minimum Cross-Entropy thresholding (Li & Lee, 1993; Li & Tam, 1998).
    Handles skewed and class-imbalanced histograms better than linear Otsu.

    Because cross-entropy requires strictly positive values, inputs with
    min <= 0 are shifted by a constant positive offset and shifted back.

    Reference: Li & Tam (1998) doi:10.1016/S0167-8655(98)00057-9
    """
    flat = _extract_valid_flat(index_array, valid_mask)
    if len(flat) == 0:
        return float('nan'), 'empty'

    work = _apply_forward_transform(flat, transform)
    if float(np.max(work) - np.min(work)) <= EPS:
        return _apply_inverse_transform(float(work[0]), transform), 'li_constant'

    min_val = float(np.min(work))
    offset = (-min_val + 1e-3) if min_val <= 0.0 else 0.0
    t_shifted = float(threshold_li(work + offset))
    t_work = t_shifted - offset
    t_out = _apply_inverse_transform(t_work, transform)
    tag = f'li_{transform}' if transform not in (None, 'none') else 'li'
    return t_out, tag


def detect_kittler_illingworth_threshold(index_array: np.ndarray,
                                         valid_mask: np.ndarray = None,
                                         n_bins: int = 256,
                                         transform: str = 'none') -> tuple:
    """
    Kittler & Illingworth (1986) Minimum Error Thresholding (MET).
    Minimizes the Bayes classification error criterion assuming two
    Gaussian components with unequal variances and unequal priors.

    Reference: Kittler & Illingworth (1986) doi:10.1016/0031-3203(86)90030-0
    """
    flat = _extract_valid_flat(index_array, valid_mask)
    if len(flat) == 0:
        return float('nan'), 'empty'

    work = _apply_forward_transform(flat, transform)
    vmin, vmax = float(np.min(work)), float(np.max(work))
    if vmax - vmin <= EPS:
        return _apply_inverse_transform(vmin, transform), 'ki_constant'

    counts, edges = np.histogram(work, bins=n_bins, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    probs = counts.astype(np.float64) / float(np.sum(counts))

    # Cumulative class probabilities, first moments, and second moments
    p1 = np.cumsum(probs)
    p2 = 1.0 - p1

    m1_num = np.cumsum(probs * centers)
    m2_num = m1_num[-1] - m1_num

    sq1_num = np.cumsum(probs * (centers ** 2))
    sq2_num = sq1_num[-1] - sq1_num

    # Evaluate J(T) across valid interior cutpoints
    valid = (p1 > 1e-4) & (p2 > 1e-4)
    if not np.any(valid):
        t_fallback = float(threshold_otsu(work))
        return _apply_inverse_transform(t_fallback, transform), 'ki_otsu_fallback'

    mu1 = np.divide(m1_num, p1, out=np.zeros_like(p1), where=valid)
    mu2 = np.divide(m2_num, p2, out=np.zeros_like(p2), where=valid)

    var1 = np.divide(sq1_num, p1, out=np.zeros_like(p1), where=valid) - (mu1 ** 2)
    var2 = np.divide(sq2_num, p2, out=np.zeros_like(p2), where=valid) - (mu2 ** 2)

    valid = valid & (var1 > EPS) & (var2 > EPS)
    if not np.any(valid):
        t_fallback = float(threshold_otsu(work))
        return _apply_inverse_transform(t_fallback, transform), 'ki_otsu_fallback'

    std1 = np.sqrt(np.where(valid, var1, 1.0))
    std2 = np.sqrt(np.where(valid, var2, 1.0))

    criterion = np.full(n_bins, np.inf, dtype=np.float64)
    criterion[valid] = (
        1.0
        + 2.0 * (p1[valid] * np.log(std1[valid]) + p2[valid] * np.log(std2[valid]))
        - 2.0 * (p1[valid] * np.log(p1[valid]) + p2[valid] * np.log(p2[valid]))
    )

    best_idx = int(np.argmin(criterion))
    t_work = float(edges[best_idx + 1])
    t_out = _apply_inverse_transform(t_work, transform)
    tag = f'ki_{transform}' if transform not in (None, 'none') else 'ki'
    return t_out, tag


def detect_transformed_otsu_threshold(index_array: np.ndarray,
                                      valid_mask: np.ndarray = None,
                                      transform: str = 'asinh') -> tuple:
    """
    Otsu thresholding after a monotonic variance-stabilizing transform.
    For heavy-tailed ratio indices such as MVI in [-1, 20], asinh(MVI)
    compresses extreme ratio singularities smoothly before Otsu variance
    maximization, then maps the threshold back via sinh().
    """
    flat = _extract_valid_flat(index_array, valid_mask)
    if len(flat) == 0:
        return float('nan'), 'empty'

    work = _apply_forward_transform(flat, transform)
    if float(np.max(work) - np.min(work)) <= EPS:
        return _apply_inverse_transform(float(work[0]), transform), f'otsu_{transform}'

    t_work = float(threshold_otsu(work))
    t_out = _apply_inverse_transform(t_work, transform)
    return t_out, f'otsu_{transform}'


def detect_gmm1d_threshold(index_array: np.ndarray,
                           valid_mask: np.ndarray = None,
                           transform: str = 'asinh',
                           random_state: int = RANDOM_STATE,
                           n_init: int = 5,
                           max_fit_samples: int = 50000) -> tuple:
    """
    Fit a 2-component 1D Gaussian Mixture Model (unequal means, variances,
    and mixture weights) inside valid_mask and return the Bayes decision
    threshold between the lower and upper component means where
    P(high_component | x) = 0.5.
    """
    flat = _extract_valid_flat(index_array, valid_mask)
    if len(flat) == 0:
        return float('nan'), 'empty'

    work = _apply_forward_transform(flat, transform)
    if float(np.max(work) - np.min(work)) <= EPS:
        return _apply_inverse_transform(float(work[0]), transform), f'gmm1d_{transform}'

    # Deterministic subsample for fast EM fit when N is very large
    if len(work) > max_fit_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(work), size=max_fit_samples, replace=False)
        fit_vals = work[idx].reshape(-1, 1)
    else:
        fit_vals = work.reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=2,
        covariance_type='full',
        n_init=n_init,
        random_state=random_state,
    )
    gmm.fit(fit_vals)

    means = gmm.means_.ravel()
    lo_comp = int(np.argmin(means))
    hi_comp = int(np.argmax(means))
    mu_lo, mu_hi = float(means[lo_comp]), float(means[hi_comp])

    if mu_hi - mu_lo <= EPS:
        t_work = float(threshold_otsu(work))
        return _apply_inverse_transform(t_work, transform), f'gmm1d_{transform}_fallback'

    # Dense grid between the two component means to find exact P(hi|x) = 0.5
    grid = np.linspace(mu_lo, mu_hi, 2001).reshape(-1, 1)
    probs_hi = gmm.predict_proba(grid)[:, hi_comp]
    cross_idx = int(np.argmin(np.abs(probs_hi - 0.5)))
    t_work = float(grid[cross_idx, 0])
    t_out = _apply_inverse_transform(t_work, transform)
    tag = f'gmm1d_{transform}' if transform not in (None, 'none') else 'gmm1d'
    return t_out, tag


# =============================================================================
# 3. Multivariate 2-Component GMM Unsupervised Pseudo-Labeling
# =============================================================================

def predict_multivariate_gmm_labels(indices: dict,
                                    candidate_mask: np.ndarray,
                                    feature_names: tuple = ('MVI', 'NDMI'),
                                    mvi_transform: str = 'asinh',
                                    posterior_threshold: float = 0.5,
                                    random_state: int = RANDOM_STATE,
                                    n_init: int = 5,
                                    max_fit_samples: int = 50000) -> dict:
    """
    Unsupervised 2-component full-covariance Gaussian Mixture Model inside
    candidate_mask for joint mangrove vs non-mangrove separation.

    Mangrove component identification (100% reference-free):
      All selected indices (MVI, NDMI, EMI) are positively associated with
      mangrove canopy greenness/moisture. Features are z-score standardized
      within candidate_mask, and the mangrove cluster is identified as the
      component with the larger sum of standardized component means.

    Returns
    -------
    dict with keys:
        'labels'     : 2D int8 array (1=mangrove, 0=non-mangrove, -1=invalid)
        'posterior'  : 2D float32 array P(mangrove | x) inside candidate_mask (NaN outside)
        'meta'       : dict of component weights, means, and diagnostics
    """
    ref_arr = indices[feature_names[0]]
    h, w = ref_arr.shape

    finite_all = np.ones((h, w), dtype=bool)
    raw_arrays = []
    for name in feature_names:
        arr = indices[name]
        finite_all &= np.isfinite(arr)
        raw_arrays.append(arr)

    valid_cand = candidate_mask & finite_all
    labels = np.zeros((h, w), dtype=np.int8)
    labels[~finite_all] = -1
    posterior = np.full((h, w), np.nan, dtype=np.float32)

    n_cand = int(valid_cand.sum())
    if n_cand < 10:
        return {
            'labels'   : labels,
            'posterior': posterior,
            'meta'     : {'status': 'insufficient_pixels', 'n_cand': n_cand},
        }

    # Build (n_cand, d) matrix with optional asinh transform on MVI
    cols = []
    for name, arr in zip(feature_names, raw_arrays):
        v = arr[valid_cand].astype(np.float64)
        if name == 'MVI' and mvi_transform not in (None, 'none'):
            v = _apply_forward_transform(v, mvi_transform)
        cols.append(v)
    X_raw = np.column_stack(cols)

    # Standardize inside candidate mask
    mu = np.mean(X_raw, axis=0)
    sd = np.std(X_raw, axis=0)
    sd_safe = np.where(sd > EPS, sd, 1.0)
    X_std = (X_raw - mu) / sd_safe

    # Deterministic subsample for fast EM fit when N is very large
    if n_cand > max_fit_samples:
        rng = np.random.default_rng(random_state)
        fit_idx = rng.choice(n_cand, size=max_fit_samples, replace=False)
        X_fit = X_std[fit_idx]
    else:
        X_fit = X_std

    gmm = GaussianMixture(
        n_components=2,
        covariance_type='full',
        n_init=n_init,
        random_state=random_state,
    )
    gmm.fit(X_fit)

    # Mangrove component = higher sum of standardized means across mangrove-positive indices
    comp_scores = gmm.means_.sum(axis=1)
    mang_comp = int(np.argmax(comp_scores))
    non_comp = 1 - mang_comp

    probs = gmm.predict_proba(X_std)[:, mang_comp]
    pred_mang = probs >= posterior_threshold

    labels_cand = np.where(pred_mang, 1, 0).astype(np.int8)
    labels[valid_cand] = labels_cand
    posterior[valid_cand] = probs.astype(np.float32)

    meta = {
        'status'              : 'ok',
        'feature_names'       : list(feature_names),
        'mvi_transform'       : mvi_transform,
        'n_cand'              : n_cand,
        'n_mangrove'          : int(pred_mang.sum()),
        'mangrove_weight'     : float(gmm.weights_[mang_comp]),
        'non_mangrove_weight' : float(gmm.weights_[non_comp]),
        'mangrove_mean_z'     : [round(float(x), 4) for x in gmm.means_[mang_comp]],
        'non_mangrove_mean_z' : [round(float(x), 4) for x in gmm.means_[non_comp]],
        'converged'           : bool(gmm.converged_),
    }
    return {'labels': labels, 'posterior': posterior, 'meta': meta}


# =============================================================================
# 4. Unified Step 1 Ablation Method Registry
# =============================================================================

ABLATION_METHODS = {
    'M0_baseline': {
        'label'       : 'M0: Baseline (Otsu MVI + Raw-Hist NDMI)',
        'family'      : '1D Baseline',
        'description' : 'Locked competition baseline: forced Otsu on MVI + 256-bin histogram bimodal valley on NDMI.',
    },
    'M1_kde_ndmi': {
        'label'       : 'M1: Otsu MVI + KDE NDMI',
        'family'      : '1D KDE',
        'description' : 'Isolates KDE smoothing on NDMI (Silverman/Scott rule + prominence filter) while keeping Otsu MVI.',
    },
    'M2_li_kde': {
        'label'       : 'M2: Li MVI + KDE NDMI',
        'family'      : '1D Skew-Aware',
        'description' : 'Li minimum cross-entropy on MVI + KDE bimodal valley on NDMI.',
    },
    'M3_ki_kde': {
        'label'       : 'M3: Kittler-Illingworth MVI + KDE NDMI',
        'family'      : '1D Skew-Aware',
        'description' : 'Kittler-Illingworth minimum error thresholding on asinh(MVI) + KDE bimodal valley on NDMI.',
    },
    'M4_asinh_otsu_kde': {
        'label'       : 'M4: asinh-Otsu MVI + KDE NDMI',
        'family'      : '1D Skew-Aware',
        'description' : 'Variance-stabilized Otsu on asinh(MVI) + KDE bimodal valley on NDMI.',
    },
    'M5_gmm1d_kde': {
        'label'       : 'M5: 1D-GMM asinh(MVI) + KDE NDMI',
        'family'      : '1D Mixture',
        'description' : '2-component 1D GMM Bayes boundary on asinh(MVI) + KDE bimodal valley on NDMI.',
    },
    'M6_gmm2d_raw': {
        'label'       : 'M6: 2D-GMM (MVI, NDMI) raw',
        'family'      : 'Multivariate GMM',
        'description' : 'Joint 2-component full-covariance GMM on standardized (MVI, NDMI) inside candidate mask.',
    },
    'M7_gmm2d_asinh': {
        'label'       : 'M7: 2D-GMM (asinh-MVI, NDMI)',
        'family'      : 'Multivariate GMM',
        'description' : 'Joint 2-component full-covariance GMM on standardized (asinh(MVI), NDMI) inside candidate mask.',
    },
    'M8_gmm3d_raw': {
        'label'       : 'M8: 3D-GMM (MVI, NDMI, EMI) raw',
        'family'      : 'Multivariate GMM',
        'description' : 'Joint 2-component full-covariance GMM on standardized (MVI, NDMI, EMI) inside candidate mask.',
    },
    'M9_gmm3d_asinh': {
        'label'       : 'M9: 3D-GMM (asinh-MVI, NDMI, EMI)',
        'family'      : 'Multivariate GMM',
        'description' : 'Joint 2-component full-covariance GMM on standardized (asinh(MVI), NDMI, EMI) inside candidate mask.',
    },
}


def _labels_from_1d_thresholds(indices: dict,
                               t_mvi: float,
                               t_ndmi: float,
                               candidate_mask: np.ndarray) -> np.ndarray:
    """Apply MVI > t_mvi AND NDMI > t_ndmi constrained to candidate_mask."""
    mvi = indices['MVI']
    ndmi = indices['NDMI']
    labels = np.zeros(mvi.shape, dtype=np.int8)
    valid = np.isfinite(mvi) & np.isfinite(ndmi)
    mang = (mvi > t_mvi) & (ndmi > t_ndmi) & candidate_mask & valid
    labels[mang] = 1
    labels[~valid] = -1
    return labels


def run_threshold_method(method_key: str,
                         indices: dict,
                         candidate_mask: np.ndarray,
                         random_state: int = RANDOM_STATE) -> dict:
    """
    Execute a single reference-free adaptive thresholding method inside
    candidate_mask and return binary pseudo-labels plus method diagnostics.

    Returns
    -------
    dict with keys:
        'method_key'  : str
        'labels'      : 2D int8 array (1=mangrove, 0=non-mangrove, -1=invalid)
        't_mvi'       : float (NaN for multivariate GMM)
        't_ndmi'      : float (NaN for multivariate GMM)
        'mvi_method'  : str
        'ndmi_method' : str
        'posterior'   : 2D float32 array or None (GMM methods only)
        'meta'        : dict
    """
    if method_key not in ABLATION_METHODS:
        raise KeyError(
            f"Unknown method_key '{method_key}'. "
            f"Available: {list(ABLATION_METHODS.keys())}"
        )

    mvi = indices['MVI']
    ndmi = indices['NDMI']

    if method_key == 'M0_baseline':
        t_mvi, m_mvi = detect_bimodal_threshold(mvi, valid_mask=candidate_mask, force_otsu=True)
        t_ndmi, m_ndmi = detect_bimodal_threshold(ndmi, valid_mask=candidate_mask, force_otsu=False)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M1_kde_ndmi':
        t_mvi, m_mvi = detect_bimodal_threshold(mvi, valid_mask=candidate_mask, force_otsu=True)
        t_ndmi, m_ndmi = detect_kde_valley_threshold(ndmi, valid_mask=candidate_mask)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M2_li_kde':
        t_mvi, m_mvi = detect_li_threshold(mvi, valid_mask=candidate_mask, transform='none')
        t_ndmi, m_ndmi = detect_kde_valley_threshold(ndmi, valid_mask=candidate_mask)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M3_ki_kde':
        t_mvi, m_mvi = detect_kittler_illingworth_threshold(
            mvi, valid_mask=candidate_mask, transform='asinh'
        )
        t_ndmi, m_ndmi = detect_kde_valley_threshold(ndmi, valid_mask=candidate_mask)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M4_asinh_otsu_kde':
        t_mvi, m_mvi = detect_transformed_otsu_threshold(
            mvi, valid_mask=candidate_mask, transform='asinh'
        )
        t_ndmi, m_ndmi = detect_kde_valley_threshold(ndmi, valid_mask=candidate_mask)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M5_gmm1d_kde':
        t_mvi, m_mvi = detect_gmm1d_threshold(
            mvi, valid_mask=candidate_mask, transform='asinh', random_state=random_state
        )
        t_ndmi, m_ndmi = detect_kde_valley_threshold(ndmi, valid_mask=candidate_mask)
        labels = _labels_from_1d_thresholds(indices, t_mvi, t_ndmi, candidate_mask)
        return {
            'method_key': method_key, 'labels': labels,
            't_mvi': t_mvi, 't_ndmi': t_ndmi,
            'mvi_method': m_mvi, 'ndmi_method': m_ndmi,
            'posterior': None, 'meta': {},
        }

    if method_key == 'M6_gmm2d_raw':
        out = predict_multivariate_gmm_labels(
            indices, candidate_mask,
            feature_names=('MVI', 'NDMI'),
            mvi_transform='none',
            random_state=random_state,
        )
        return {
            'method_key': method_key, 'labels': out['labels'],
            't_mvi': float('nan'), 't_ndmi': float('nan'),
            'mvi_method': 'gmm2d_raw', 'ndmi_method': 'gmm2d_raw',
            'posterior': out['posterior'], 'meta': out['meta'],
        }

    if method_key == 'M7_gmm2d_asinh':
        out = predict_multivariate_gmm_labels(
            indices, candidate_mask,
            feature_names=('MVI', 'NDMI'),
            mvi_transform='asinh',
            random_state=random_state,
        )
        return {
            'method_key': method_key, 'labels': out['labels'],
            't_mvi': float('nan'), 't_ndmi': float('nan'),
            'mvi_method': 'gmm2d_asinh', 'ndmi_method': 'gmm2d_asinh',
            'posterior': out['posterior'], 'meta': out['meta'],
        }

    if method_key == 'M8_gmm3d_raw':
        out = predict_multivariate_gmm_labels(
            indices, candidate_mask,
            feature_names=('MVI', 'NDMI', 'EMI'),
            mvi_transform='none',
            random_state=random_state,
        )
        return {
            'method_key': method_key, 'labels': out['labels'],
            't_mvi': float('nan'), 't_ndmi': float('nan'),
            'mvi_method': 'gmm3d_raw', 'ndmi_method': 'gmm3d_raw',
            'posterior': out['posterior'], 'meta': out['meta'],
        }

    if method_key == 'M9_gmm3d_asinh':
        out = predict_multivariate_gmm_labels(
            indices, candidate_mask,
            feature_names=('MVI', 'NDMI', 'EMI'),
            mvi_transform='asinh',
            random_state=random_state,
        )
        return {
            'method_key': method_key, 'labels': out['labels'],
            't_mvi': float('nan'), 't_ndmi': float('nan'),
            'mvi_method': 'gmm3d_asinh', 'ndmi_method': 'gmm3d_asinh',
            'posterior': out['posterior'], 'meta': out['meta'],
        }

    raise RuntimeError(f"Unhandled method_key: {method_key}")
