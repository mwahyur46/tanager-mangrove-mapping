import unittest
import numpy as np

from src.domain_calibration import (
    BOUNDED_INDEX_FEATURES,
    compute_spectral_domain_shift,
    is_out_of_domain,
    center_indices_by_thresholds,
    align_features_robust_z,
    probabilities_to_extent,
    fuse_anchor_and_local_probabilities,
)


class TestDomainCalibration(unittest.TestCase):
    def _make_synthetic_domain(self, shift=0.0, seed=42):
        rng = np.random.default_rng(seed)
        h, w = 40, 40
        mask = np.zeros((h, w), dtype=bool)
        mask[5:35, 5:35] = True
        indices = {}
        for i, name in enumerate(BOUNDED_INDEX_FEATURES):
            base = 0.4 + 0.05 * i - shift
            arr = rng.normal(base, 0.08, size=(h, w)).astype(np.float32)
            indices[name] = arr
        indices['MVI'] = rng.normal(3.0 - shift, 0.8, size=(h, w)).astype(np.float32)
        return indices, mask

    def test_domain_shift_detector_separates_in_and_out_of_domain(self):
        anc_idx, anc_mask = self._make_synthetic_domain(shift=0.0, seed=42)
        near_idx, near_mask = self._make_synthetic_domain(shift=0.04, seed=43)
        far_idx, far_mask = self._make_synthetic_domain(shift=0.35, seed=44)

        d_self = compute_spectral_domain_shift(anc_idx, anc_mask, anc_idx, anc_mask)
        d_near = compute_spectral_domain_shift(anc_idx, anc_mask, near_idx, near_mask)
        d_far = compute_spectral_domain_shift(anc_idx, anc_mask, far_idx, far_mask)

        self.assertAlmostEqual(d_self['mean_swd'], 0.0, places=5)
        self.assertFalse(is_out_of_domain(d_near, swd_threshold=2.0))
        self.assertTrue(is_out_of_domain(d_far, swd_threshold=2.0))
        self.assertGreater(d_far['maha_mean'], d_near['maha_mean'])

    def test_threshold_centering_and_robust_z_alignment(self):
        anc_idx, anc_mask = self._make_synthetic_domain(shift=0.0, seed=42)
        far_idx, far_mask = self._make_synthetic_domain(shift=0.35, seed=44)

        thresholds = {k: 0.2 for k in anc_idx}
        centered = center_indices_by_thresholds(anc_idx, thresholds)
        np.testing.assert_allclose(centered['NDVI'], anc_idx['NDVI'] - 0.2, atol=1e-5)

        aligned, _ = align_features_robust_z(anc_idx, anc_mask, far_idx, far_mask)
        # After robust-z alignment, target median should match anchor median closely
        med_anc = float(np.median(anc_idx['NDVI'][anc_mask]))
        med_ali = float(np.median(aligned['NDVI'][far_mask]))
        self.assertAlmostEqual(med_anc, med_ali, places=3)

    def test_shift_weighted_fusion_endpoints(self):
        mask = np.ones((4, 4), dtype=bool)
        p_anc = np.full((4, 4), 0.9, dtype=np.float32)
        p_loc = np.full((4, 4), 0.1, dtype=np.float32)

        # Zero shift -> alpha = 1 -> pure anchor
        res0 = fuse_anchor_and_local_probabilities(p_anc, p_loc, domain_shift_swd=0.0, tau=1.0, candidate_mask=mask)
        self.assertAlmostEqual(res0['alpha'], 1.0, places=6)
        self.assertTrue(np.all(res0['extent'] == 1))

        # Large shift -> alpha near 0 -> delegates to local
        res_hi = fuse_anchor_and_local_probabilities(p_anc, p_loc, domain_shift_swd=5.0, tau=1.0, candidate_mask=mask)
        self.assertLess(res_hi['alpha'], 0.02)
        self.assertTrue(np.all(res_hi['extent'] == 0))

        # NaN propagation check
        p_nan = p_anc.copy()
        p_nan[0, 0] = np.nan
        ext = probabilities_to_extent(p_nan, candidate_mask=mask)
        self.assertEqual(ext[0, 0], -1)


if __name__ == '__main__':
    unittest.main()
