import unittest
import numpy as np

from src.threshold_ablation import (
    ABLATION_METHODS,
    detect_kde_valley_threshold,
    detect_li_threshold,
    detect_kittler_illingworth_threshold,
    detect_transformed_otsu_threshold,
    detect_gmm1d_threshold,
    predict_multivariate_gmm_labels,
    run_threshold_method,
)


class TestThresholdAblation(unittest.TestCase):
    def _make_synthetic_scene(self, seed=42):
        rng = np.random.default_rng(seed)
        h, w = 80, 80
        candidate = np.zeros((h, w), dtype=bool)
        candidate[10:70, 10:70] = True

        # Ground-truth synthetic mangrove block inside candidate zone (30% prevalence)
        gt = np.zeros((h, w), dtype=bool)
        gt[10:70, 48:70] = True

        mvi = np.where(
            gt,
            rng.normal(6.0, 1.0, size=(h, w)),
            rng.normal(1.8, 0.5, size=(h, w)),
        ).astype(np.float32)
        # Inject realistic ratio-singularity outliers on a small subset
        mvi[12:15, 50:55] = 20.0
        mvi[12:14, 15:18] = -1.0

        ndmi = np.where(
            gt,
            rng.normal(0.45, 0.05, size=(h, w)),
            rng.normal(0.15, 0.06, size=(h, w)),
        ).astype(np.float32)

        emi = np.where(
            gt,
            rng.normal(0.75, 0.05, size=(h, w)),
            rng.normal(0.45, 0.06, size=(h, w)),
        ).astype(np.float32)

        # Inject a few NaN pixels
        mvi[10, 10] = np.nan
        ndmi[10, 11] = np.nan

        indices = {'MVI': mvi, 'NDMI': ndmi, 'EMI': emi}
        return indices, candidate, gt

    def test_1d_detectors_separate_synthetic_modes(self):
        indices, candidate, _ = self._make_synthetic_scene()

        t_kde, m_kde = detect_kde_valley_threshold(indices['NDMI'], valid_mask=candidate)
        self.assertEqual(m_kde, 'kde_bimodal')
        self.assertGreater(t_kde, 0.22)
        self.assertLess(t_kde, 0.38)

        t_li, _ = detect_li_threshold(indices['MVI'], valid_mask=candidate)
        self.assertGreater(t_li, 2.0)
        self.assertLess(t_li, 6.0)

        t_ki, _ = detect_kittler_illingworth_threshold(
            indices['MVI'], valid_mask=candidate, transform='asinh'
        )
        self.assertGreater(t_ki, 2.0)
        self.assertLess(t_ki, 6.0)

        t_otsu_a, _ = detect_transformed_otsu_threshold(
            indices['MVI'], valid_mask=candidate, transform='asinh'
        )
        self.assertGreater(t_otsu_a, 2.0)
        self.assertLess(t_otsu_a, 6.0)

        t_gmm1d, _ = detect_gmm1d_threshold(
            indices['MVI'], valid_mask=candidate, transform='asinh'
        )
        self.assertGreater(t_gmm1d, 2.0)
        self.assertLess(t_gmm1d, 6.0)

    def test_multivariate_gmm_and_all_ablation_methods(self):
        indices, candidate, gt = self._make_synthetic_scene()

        out_2d = predict_multivariate_gmm_labels(
            indices, candidate, feature_names=('MVI', 'NDMI'), mvi_transform='asinh'
        )
        self.assertEqual(out_2d['meta']['status'], 'ok')
        self.assertEqual(out_2d['labels'][10, 10], -1)
        self.assertEqual(out_2d['labels'][10, 11], -1)
        self.assertEqual(int(np.sum(out_2d['labels'][~candidate] == 1)), 0)

        # Every registered method must run cleanly and achieve high agreement on clean synthetic data
        valid_eval = candidate & np.isfinite(indices['MVI']) & np.isfinite(indices['NDMI'])
        for key in ABLATION_METHODS:
            res = run_threshold_method(key, indices, candidate)
            labels = res['labels']
            self.assertEqual(labels.shape, candidate.shape)
            self.assertEqual(labels.dtype, np.int8)
            acc = float(np.mean((labels[valid_eval] == 1) == gt[valid_eval]))
            self.assertGreater(acc, 0.90, msg=f'{key} accuracy too low: {acc:.4f}')

    def test_empty_mask_returns_nan(self):
        arr = np.ones((10, 10), dtype=np.float32)
        empty = np.zeros((10, 10), dtype=bool)
        t, m = detect_kde_valley_threshold(arr, valid_mask=empty)
        self.assertTrue(np.isnan(t))
        self.assertEqual(m, 'empty')


if __name__ == '__main__':
    unittest.main()
