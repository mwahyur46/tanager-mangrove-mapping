import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

from src.classification import (
    build_feature_matrix,
    generate_pseudo_labels,
    predict_extent,
    split_data,
    train_xgboost,
)
from src.evaluation import (
    build_agree_array,
    evaluate_against_gmw,
    plot_agreement_map,
    plot_confusion_matrix,
)


class TestClassificationAndEvaluation(unittest.TestCase):
    def _make_synthetic_scene(self, h=30, w=30):
        rng = np.random.default_rng(42)
        candidate = np.zeros((h, w), dtype=bool)
        candidate[:, :18] = True

        # Mangrove block: rows 5..24, cols 2..10
        is_mang = np.zeros((h, w), dtype=bool)
        is_mang[5:25, 2:11] = True

        mvi = rng.normal(1.5, 0.3, (h, w)).astype(np.float32)
        ndmi = rng.normal(0.05, 0.05, (h, w)).astype(np.float32)
        reip = rng.normal(705.0, 2.0, (h, w)).astype(np.float32)

        mvi[is_mang] = rng.normal(6.5, 0.4, is_mang.sum()).astype(np.float32)
        ndmi[is_mang] = rng.normal(0.45, 0.05, is_mang.sum()).astype(np.float32)
        reip[is_mang] = rng.normal(726.0, 1.5, is_mang.sum()).astype(np.float32)

        # Add an invalid pixel
        mvi[0, 0] = np.nan

        indices = {
            'NDVI': np.clip(ndmi + 0.3, -1, 1),
            'MNDWI': np.full((h, w), -0.3, dtype=np.float32),
            'NDMI': ndmi,
            'CMRI': np.clip(ndmi + 0.6, -2, 2),
            'NDRE': np.clip(ndmi + 0.1, -1, 1),
            'SAVI': np.clip(ndmi + 0.2, -1, 1),
            'MVI': mvi,
            'EMI': np.clip(ndmi + 0.25, -1, 1),
        }
        thresholds = {'MVI': 4.0, 'NDMI': 0.25}
        return indices, reip, candidate, thresholds, is_mang

    def test_pseudo_labels_feature_matrix_train_and_predict(self):
        indices, reip, candidate, thresholds, is_mang = self._make_synthetic_scene()
        labels = generate_pseudo_labels(indices, thresholds, candidate_mask=candidate)

        self.assertEqual(labels[0, 0], -1)
        self.assertEqual(int((labels[~candidate] == 1).sum()), 0)
        self.assertGreater(int((labels == 1).sum()), 100)

        X, y, names = build_feature_matrix(
            indices, labels, extra_features={'REIP': reip}
        )
        self.assertEqual(len(names), 9)
        self.assertEqual(names[-1], 'REIP')
        self.assertEqual(X.shape[1], 9)
        self.assertEqual(X.shape[0], y.shape[0])

        # Shape mismatch must raise ValueError
        with self.assertRaises(ValueError):
            build_feature_matrix(
                indices, labels, extra_features={'REIP': np.zeros((5, 5))}
            )

        X_tr, X_te, y_tr, y_te = split_data(X, y, test_size=0.2, random_state=42)
        model = train_xgboost(X_tr, y_tr, random_state=42)

        extent = predict_extent(
            model,
            indices,
            original_shape=reip.shape,
            candidate_mask=candidate,
            extra_features={'REIP': reip},
        )
        self.assertEqual(extent.shape, reip.shape)
        self.assertEqual(extent[0, 0], -1)
        self.assertEqual(int((extent[~candidate] == 1).sum()), 0)

        with self.assertRaises(ValueError):
            predict_extent(
                model,
                indices,
                original_shape=reip.shape,
                extra_features={'REIP': np.zeros((5, 5))},
            )

        gmw = is_mang.astype(np.uint8)
        res = evaluate_against_gmw(
            extent, gmw, eval_mask=candidate, model_name='XGBoost Tuned'
        )
        self.assertGreater(res['f1_mangrove'], 0.95)
        self.assertGreater(res['kappa'], 0.95)
        self.assertEqual(res['metrics_table']['Model'].iloc[0], 'XGBoost Tuned')

    def test_agreement_array_and_headless_plots(self):
        extent = np.array([[1, 1, 0, -1], [0, 1, 0, 0]], dtype=np.int8)
        gmw = np.array([[1, 0, 1, 1], [0, 1, 0, 0]], dtype=np.uint8)
        mask = np.array([[True, True, True, True], [True, True, False, False]])

        agree = build_agree_array(extent, gmw, eval_mask=mask)
        # (0,0)=TP(1), (0,1)=FP(2), (0,2)=FN(3), (1,0)=bg(0), (1,1)=TP(1)
        self.assertEqual(agree[0, 0], 1)
        self.assertEqual(agree[0, 1], 2)
        self.assertEqual(agree[0, 2], 3)
        self.assertEqual(agree[1, 0], 0)
        self.assertEqual(agree[1, 1], 1)

        res = evaluate_against_gmw(extent, gmw, eval_mask=mask, model_name='Test')
        # Valid inside mask: (0,0)TP, (0,1)FP, (0,2)FN, (1,0)TN, (1,1)TP
        # Precision = 2/3, Recall = 2/3, IoU = 2/4 = 0.5
        self.assertAlmostEqual(res['precision'], 2 / 3, places=5)
        self.assertAlmostEqual(res['recall'], 2 / 3, places=5)
        self.assertAlmostEqual(res['IoU'], 0.5, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            cm_png = Path(tmp) / 'cm.png'
            ag_png = Path(tmp) / 'agree.png'
            plot_confusion_matrix(
                res['confusion_matrix'], model_name='Test', save_path=str(cm_png), show=False
            )
            plot_agreement_map(
                extent, gmw, eval_mask=mask, site='Test', save_path=str(ag_png), show=False
            )
            self.assertTrue(cm_png.exists())
            self.assertTrue(ag_png.exists())


if __name__ == '__main__':
    unittest.main()
