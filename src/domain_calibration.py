# =============================================================================
# domain_calibration.py
# Reference-free OOD detection (mean_SWD) and classification strategy selection
# methods for Objective 2A (Spectral Enhancement) ablation experiments
# (notebooks/journal/02_domain_shift_calibration.ipynb).
#
# Methodological distinctions (preserved strictly):
#   - OOD detection (mean_SWD > 2.0) is a strategy-selection mechanism, NOT a
#     direct spectral domain-shift correction or domain adaptation by itself.
#   - S9_ood_gated_M6_centered is an OOD-gated hybrid strategy (NOT purely
#     zero-shot): in-domain scenes (mean_SWD <= 2.0) train a local XGBoost on
#     high-confidence 2D-GMM (M6, P >= 0.8 / P <= 0.2) target pseudo-labels,
#     whereas OOD scenes (mean_SWD > 2.0) apply the threshold-centered anchor
#     XGBoost (S1) using baseline M0 thresholds.
#   - KDE (M1_kde_ndmi) is tested as an alternative strategy in S4, S5, and S7,
#     and is NOT part of the final S9 hybrid configuration.
#
# Strict scientific guardrail:
#   Every detector, alignment transform, and local self-training routine in
#   this module is 100% unsupervised / reference-free. GMW v4.1 (validation-
#   only) is NEVER accessed or used for gating, alignment, or self-training.
# =============================================================================

import numpy as np
from scipy.stats import wasserstein_distance
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.classification import build_feature_matrix, split_data


EPS = 1e-10

# Bounded spectral indices used for outlier-resistant Wasserstein shift detection
# (excludes unbounded ratio MVI in [-1, 20] and discrete wavelength REIP)
BOUNDED_INDEX_FEATURES = ('NDVI', 'MNDWI', 'NDMI', 'CMRI', 'NDRE', 'SAVI', 'EMI')

DEFAULT_SWD_GATE = 2.0      # Standard 2-sigma Standardized Wasserstein Distance gate
DEFAULT_FUSION_TAU = 1.0    # 1-sigma decay scale for continuous shift-weighted fusion


# =============================================================================
# 1. Reference-Free Spectral Domain-Shift Detector
# =============================================================================

def compute_spectral_domain_shift(anchor_indices: dict,
                                  anchor_mask: np.ndarray,
                                  target_indices: dict,
                                  target_mask: np.ndarray,
                                  feature_names: tuple = BOUNDED_INDEX_FEATURES,
                                  max_samples: int = 50000,
                                  random_state: int = RANDOM_STATE) -> dict:
    """
    Quantify unsupervised spectral domain shift between a training anchor scene
    and a target coastal scene inside their respective coastal candidate masks.

    Metrics computed (all 100% reference-free):
      - Per-feature Standardized 1D Wasserstein Distance (SWD):
          SWD_f = W_1(anchor_f, target_f) / std(anchor_f)
      - mean_swd : mean SWD across bounded spectral indices
      - max_swd  : maximum SWD across bounded spectral indices
      - maha_mean: Mahalanobis distance of the target candidate mean vector
                   from the anchor candidate distribution

    Returns
    -------
    dict with shift metrics and per-feature diagnostics.
    """
    rng = np.random.default_rng(random_state)

    anc_valid = anchor_mask.copy()
    tgt_valid = target_mask.copy()
    for f in feature_names:
        anc_valid &= np.isfinite(anchor_indices[f])
        tgt_valid &= np.isfinite(target_indices[f])

    n_anc = int(anc_valid.sum())
    n_tgt = int(tgt_valid.sum())
    if n_anc < 5 or n_tgt < 5:
        return {
            'mean_swd': float('nan'),
            'max_swd': float('nan'),
            'maha_mean': float('nan'),
            'per_feature_swd': {f: float('nan') for f in feature_names},
            'per_feature_median_shift': {f: float('nan') for f in feature_names},
            'n_anchor_px': n_anc,
            'n_target_px': n_tgt,
        }

    X_anc = np.column_stack([anchor_indices[f][anc_valid].astype(np.float64) for f in feature_names])
    X_tgt = np.column_stack([target_indices[f][tgt_valid].astype(np.float64) for f in feature_names])

    # Deterministic subsample for fast Wasserstein distance on very large scenes
    if len(X_anc) > max_samples:
        X_anc_sub = X_anc[rng.choice(len(X_anc), size=max_samples, replace=False)]
    else:
        X_anc_sub = X_anc
    if len(X_tgt) > max_samples:
        X_tgt_sub = X_tgt[rng.choice(len(X_tgt), size=max_samples, replace=False)]
    else:
        X_tgt_sub = X_tgt

    per_feat_swd = {}
    per_feat_med = {}
    for j, f in enumerate(feature_names):
        sd_a = float(np.std(X_anc[:, j]))
        wd = float(wasserstein_distance(X_anc_sub[:, j], X_tgt_sub[:, j]))
        per_feat_swd[f] = wd / max(sd_a, EPS)
        per_feat_med[f] = float(np.median(X_tgt[:, j]) - np.median(X_anc[:, j]))

    # Mahalanobis distance of target mean in anchor covariance space
    mu_a = np.mean(X_anc, axis=0)
    mu_t = np.mean(X_tgt, axis=0)
    cov_a = np.cov(X_anc, rowvar=False)
    # Regularize diagonal slightly for numerical stability on near-collinear indices
    cov_reg = cov_a + np.eye(len(feature_names)) * 1e-6
    inv_cov = np.linalg.pinv(cov_reg)
    diff = mu_t - mu_a
    maha_mean = float(np.sqrt(max(float(diff @ inv_cov @ diff), 0.0)))

    swd_vals = list(per_feat_swd.values())
    return {
        'mean_swd': float(np.mean(swd_vals)),
        'max_swd': float(np.max(swd_vals)),
        'maha_mean': maha_mean,
        'per_feature_swd': per_feat_swd,
        'per_feature_median_shift': per_feat_med,
        'n_anchor_px': n_anc,
        'n_target_px': n_tgt,
    }


def is_out_of_domain(shift_diag: dict, swd_threshold: float = DEFAULT_SWD_GATE) -> bool:
    """Return True when reference-free mean_swd exceeds the domain-shift gate."""
    val = shift_diag.get('mean_swd', float('nan'))
    return bool(np.isfinite(val) and val > swd_threshold)


# =============================================================================
# 2. Unsupervised Feature Calibration Transforms
# =============================================================================

def center_indices_by_thresholds(indices: dict,
                                 thresholds: dict,
                                 center_keys: tuple = None) -> dict:
    """
    Center each spectral index relative to its scene-specific adaptive threshold:
        index_centered = index - t_index
    """
    keys = center_keys if center_keys is not None else tuple(indices.keys())
    centered = {}
    for name, arr in indices.items():
        if name in keys and name in thresholds and np.isfinite(thresholds[name]):
            centered[name] = (arr - float(thresholds[name])).astype(np.float32)
        else:
            centered[name] = arr.astype(np.float32)
    return centered


def align_features_robust_z(anchor_indices: dict,
                            anchor_mask: np.ndarray,
                            target_indices: dict,
                            target_mask: np.ndarray,
                            anchor_extra: dict = None,
                            target_extra: dict = None) -> tuple:
    """
    Unsupervised robust location-scale alignment (median / IQR matching)
    mapping each target feature distribution inside candidate_mask onto the
    anchor scene's candidate-zone median and IQR.

    Returns
    -------
    (aligned_indices, aligned_extra)
    """
    def _align_one(anc_arr, tgt_arr):
        a_vals = anc_arr[anchor_mask & np.isfinite(anc_arr)]
        t_vals = tgt_arr[target_mask & np.isfinite(tgt_arr)]
        if len(a_vals) < 5 or len(t_vals) < 5:
            return tgt_arr.astype(np.float32)
        med_a = float(np.median(a_vals))
        iqr_a = float(np.subtract(*np.percentile(a_vals, [75, 25])))
        med_t = float(np.median(t_vals))
        iqr_t = float(np.subtract(*np.percentile(t_vals, [75, 25])))
        scale = (iqr_a / iqr_t) if (iqr_a > EPS and iqr_t > EPS) else 1.0
        out = (tgt_arr.astype(np.float64) - med_t) * scale + med_a
        return out.astype(np.float32)

    aligned_idx = {
        name: _align_one(anchor_indices[name], target_indices[name])
        for name in target_indices
    }
    aligned_ext = None
    if anchor_extra and target_extra:
        aligned_ext = {
            name: _align_one(anchor_extra[name], target_extra[name])
            for name in target_extra
        }
    return aligned_idx, aligned_ext


# =============================================================================
# 3. Probability Prediction, Local Self-Calibration, and Shift-Weighted Fusion
# =============================================================================

def predict_probabilities(model,
                          indices: dict,
                          original_shape: tuple,
                          candidate_mask: np.ndarray = None,
                          extra_features: dict = None) -> np.ndarray:
    """
    Predict per-pixel mangrove probability P(y=1 | x) across a full scene.
    Pixels outside candidate_mask are forced to 0.0; invalid pixels are NaN.
    """
    feature_arrays = [indices[f] for f in indices.keys()]
    if extra_features:
        for name, arr in extra_features.items():
            if arr.shape != original_shape:
                raise ValueError(
                    f"extra_feature '{name}' shape {arr.shape} != original_shape {original_shape}"
                )
            feature_arrays.append(arr)

    h, w = original_shape
    X_full = np.stack([arr.ravel() for arr in feature_arrays], axis=1).astype(np.float32)
    valid = np.all(np.isfinite(X_full), axis=1)

    probs = np.full(h * w, np.nan, dtype=np.float32)
    if np.any(valid):
        probs[valid] = model.predict_proba(X_full[valid])[:, 1].astype(np.float32)

    prob_map = probs.reshape(h, w)
    if candidate_mask is not None:
        outside = (~candidate_mask) & np.isfinite(prob_map)
        prob_map[outside] = 0.0
    return prob_map


def probabilities_to_extent(prob_map: np.ndarray,
                            threshold: float = 0.5,
                            candidate_mask: np.ndarray = None) -> np.ndarray:
    """Convert 2D probability map to locked int8 extent convention (1/0/-1)."""
    extent = np.full(prob_map.shape, -1, dtype=np.int8)
    valid = np.isfinite(prob_map)
    extent[valid] = (prob_map[valid] >= threshold).astype(np.int8)
    if candidate_mask is not None:
        extent[(~candidate_mask) & valid] = 0
    return extent


def train_local_self_calibrated_xgb(indices: dict,
                                    candidate_mask: np.ndarray,
                                    pseudo_labels: np.ndarray,
                                    extra_features: dict = None,
                                    xgb_params: dict = None,
                                    posterior: np.ndarray = None,
                                    confidence_threshold: float = None,
                                    random_state: int = RANDOM_STATE) -> XGBClassifier:
    """
    Train a 9-feature XGBoost classifier locally on a scene's own reference-free
    pseudo-labels (optionally retaining only high-confidence core pixels when
    GMM posteriors are provided, so the full hyperspectral feature stack resolves
    ambiguous boundary pixels).
    """
    labels_work = pseudo_labels.copy()
    if posterior is not None and confidence_threshold is not None and confidence_threshold > 0.5:
        lo_th = 1.0 - float(confidence_threshold)
        ambig = candidate_mask & np.isfinite(posterior) & (posterior > lo_th) & (posterior < confidence_threshold)
        labels_work[ambig] = -1

    X, y, _ = build_feature_matrix(indices, labels_work, extra_features=extra_features)
    X_train, _, y_train, _ = split_data(X, y, test_size=0.2, random_state=random_state)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    spw = n_neg / max(n_pos, 1)

    params = dict(xgb_params or {})
    clf = XGBClassifier(
        objective='binary:logistic',
        scale_pos_weight=spw,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
        eval_metric='logloss',
        **params,
    )
    clf.fit(X_train, y_train)
    return clf


def fuse_anchor_and_local_probabilities(p_anchor: np.ndarray,
                                        p_local: np.ndarray,
                                        domain_shift_swd: float,
                                        tau: float = DEFAULT_FUSION_TAU,
                                        candidate_mask: np.ndarray = None,
                                        decision_threshold: float = 0.5) -> dict:
    """
    Continuous domain-shift-weighted probability fusion between the pre-trained
    anchor classifier and a locally self-calibrated classifier:
        alpha   = exp(-mean_SWD / tau)
        p_fused = alpha * p_anchor + (1 - alpha) * p_local

    When domain_shift_swd == 0 (anchor site), alpha = 1.0 (pure anchor).
    As spectral domain shift grows (e.g. semi-arid Gujarat, SWD ~ 3.28),
    alpha decays smoothly toward 0, delegating smoothly to the local model.
    """
    swd = max(float(domain_shift_swd), 0.0) if np.isfinite(domain_shift_swd) else 0.0
    alpha = float(np.exp(-swd / max(float(tau), EPS)))

    p_fused = np.full(p_anchor.shape, np.nan, dtype=np.float32)
    both = np.isfinite(p_anchor) & np.isfinite(p_local)
    p_fused[both] = (alpha * p_anchor[both] + (1.0 - alpha) * p_local[both]).astype(np.float32)

    extent = probabilities_to_extent(
        p_fused, threshold=decision_threshold, candidate_mask=candidate_mask
    )
    return {
        'extent': extent,
        'prob_fused': p_fused,
        'alpha': alpha,
    }


# =============================================================================
# 4. Objective 2A Strategy-Selection & Calibration Registry (S0-S9)
# =============================================================================

CALIBRATION_METHODS = {
    'S0_raw_xgb': {
        'label': 'S0: Raw Zero-Shot XGBoost (Locked Baseline)',
        'family': 'Zero-Shot Baseline',
    },
    'S1_threshold_centered': {
        'label': 'S1: Threshold-Centered XGBoost (Always On)',
        'family': 'Global Feature Alignment',
    },
    'S2_robust_z_aligned': {
        'label': 'S2: Robust-Z Aligned XGBoost (Always On)',
        'family': 'Global Feature Alignment',
    },
    'S3_ood_gated_centered': {
        'label': 'S3: OOD-Gated (SWD>2 -> Threshold-Centered)',
        'family': 'OOD-Gated Transfer',
    },
    'S4_ood_gated_local_M1': {
        'label': 'S4: OOD-Gated (SWD>2 -> Local M1 Self-Train)',
        'family': 'OOD-Gated Transfer',
    },
    'S5_local_selftrain_M1': {
        'label': 'S5: Per-Scene Local Self-Train XGB (M1 KDE)',
        'family': 'Per-Scene Self-Training',
    },
    'S6_local_selftrain_M6_conf': {
        'label': 'S6: Per-Scene Local Self-Train XGB (M6 GMM, P>=0.8)',
        'family': 'Per-Scene Self-Training',
    },
    'S7_shift_fusion_M1': {
        'label': 'S7: Shift-Weighted Fusion (Anchor + Local M1)',
        'family': 'Continuous Shift Fusion',
    },
    'S8_shift_fusion_M6': {
        'label': 'S8: Shift-Weighted Fusion (Anchor + Local M6)',
        'family': 'Continuous Shift Fusion',
    },
    'S9_ood_gated_M6_centered': {
        'label': 'S9: Unified OOD-Gated (In-Domain Local M6 + OOD Centered)',
        'family': 'OOD-Gated Hybrid',
    },
}
