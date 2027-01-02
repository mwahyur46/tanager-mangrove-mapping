import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.attribution import (
    EXPECTED_RESULT_FILES,
    SITE_ORDER,
    build_candidate_zone_comparison,
    build_component_attribution_summary,
    build_full_scene_attribution,
    build_persite_progression_table,
    load_experiment_outputs,
)


class TestAttribution(unittest.TestCase):
    def _make_synthetic_outputs(self):
        th_sum = pd.DataFrame([
            {'method': 'M0_baseline', 'family': '1D Baseline', 'rule_mean6_F1': 0.65, 'rule_mean6_Kappa': 0.54, 'rule_humid5_F1': 0.65, 'xgb_mean6_F1': 0.59, 'xgb_mean6_Kappa': 0.49, 'xgb_humid5_F1': 0.70},
            {'method': 'M1_kde_ndmi', 'family': '1D KDE', 'rule_mean6_F1': 0.67, 'rule_mean6_Kappa': 0.57, 'rule_humid5_F1': 0.67, 'xgb_mean6_F1': 0.57, 'xgb_mean6_Kappa': 0.47, 'xgb_humid5_F1': 0.68},
            {'method': 'M6_gmm2d_raw', 'family': 'Multivariate GMM', 'rule_mean6_F1': 0.70, 'rule_mean6_Kappa': 0.61, 'rule_humid5_F1': 0.74, 'xgb_mean6_F1': 0.50, 'xgb_mean6_Kappa': 0.37, 'xgb_humid5_F1': 0.59},
        ])
        cal_sum = pd.DataFrame([
            {'method': 'S0_raw_xgb', 'family': 'Zero-Shot Baseline', 'gujarat_F1': 0.03, 'gujarat_Kappa': 0.03, 'mean6_F1': 0.59, 'mean6_Kappa': 0.49, 'mean6_IoU': 0.46, 'humid5_F1': 0.70, 'humid5_Kappa': 0.59, 'delta_F1_vs_S0': 0.00, 'delta_Kappa_vs_S0': 0.00},
            {'method': 'S1_threshold_centered', 'family': 'Global', 'gujarat_F1': 0.64, 'gujarat_Kappa': 0.63, 'mean6_F1': 0.34, 'mean6_Kappa': 0.30, 'mean6_IoU': 0.23, 'humid5_F1': 0.28, 'humid5_Kappa': 0.23, 'delta_F1_vs_S0': -0.25, 'delta_Kappa_vs_S0': -0.19},
            {'method': 'S3_ood_gated_centered', 'family': 'OOD', 'gujarat_F1': 0.64, 'gujarat_Kappa': 0.63, 'mean6_F1': 0.69, 'mean6_Kappa': 0.59, 'mean6_IoU': 0.54, 'humid5_F1': 0.70, 'humid5_Kappa': 0.59, 'delta_F1_vs_S0': 0.10, 'delta_Kappa_vs_S0': 0.10},
            {'method': 'S5_local_selftrain_M1', 'family': 'Local', 'gujarat_F1': 0.64, 'gujarat_Kappa': 0.63, 'mean6_F1': 0.67, 'mean6_Kappa': 0.57, 'mean6_IoU': 0.51, 'humid5_F1': 0.67, 'humid5_Kappa': 0.55, 'delta_F1_vs_S0': 0.08, 'delta_Kappa_vs_S0': 0.07},
            {'method': 'S6_local_selftrain_M6_conf', 'family': 'Local', 'gujarat_F1': 0.51, 'gujarat_Kappa': 0.47, 'mean6_F1': 0.71, 'mean6_Kappa': 0.62, 'mean6_IoU': 0.57, 'humid5_F1': 0.75, 'humid5_Kappa': 0.65, 'delta_F1_vs_S0': 0.12, 'delta_Kappa_vs_S0': 0.13},
            {'method': 'S9_ood_gated_M6_centered', 'family': 'Hybrid', 'gujarat_F1': 0.64, 'gujarat_Kappa': 0.63, 'mean6_F1': 0.73, 'mean6_Kappa': 0.64, 'mean6_IoU': 0.60, 'humid5_F1': 0.75, 'humid5_Kappa': 0.65, 'delta_F1_vs_S0': 0.14, 'delta_Kappa_vs_S0': 0.15},
        ])
        cal_m = pd.DataFrame([
            {'method': m, 'site': 'gujarat', 'F1': 0.64 if m != 'S0_raw_xgb' else 0.03}
            for m in cal_sum['method']
        ])
        ft_sum = pd.DataFrame([
            {'tier': 'Tier_A_Tanager_9feat', 'n_features': 9, 'sangatta_insample_F1': 0.96, 'mean6_F1': 0.59, 'mean6_Kappa': 0.49, 'humid5_F1': 0.70, 'humid5_Kappa': 0.59, 'unseen_humid4_F1': 0.71},
            {'tier': 'Tier_C_Shape_13feat', 'n_features': 13, 'sangatta_insample_F1': 0.97, 'mean6_F1': 0.59, 'mean6_Kappa': 0.49, 'humid5_F1': 0.70, 'humid5_Kappa': 0.58, 'unseen_humid4_F1': 0.71},
            {'tier': 'Tier_D1_PCA15', 'n_features': 15, 'sangatta_insample_F1': 0.95, 'mean6_F1': 0.57, 'mean6_Kappa': 0.48, 'humid5_F1': 0.69, 'humid5_Kappa': 0.57, 'unseen_humid4_F1': 0.69},
            {'tier': 'Tier_D2_FullVSWIR', 'n_features': 348, 'sangatta_insample_F1': 0.95, 'mean6_F1': 0.595, 'mean6_Kappa': 0.50, 'humid5_F1': 0.70, 'humid5_Kappa': 0.59, 'unseen_humid4_F1': 0.71},
        ])
        ft_m = pd.DataFrame([
            {'tier': t, 'site': 'gujarat', 'F1': 0.03, 'IoU': 0.46}
            for t in ft_sum['tier']
        ])
        dem_sum = pd.DataFrame([
            {'classifier': 'S0_raw_xgb', 'variant': 'V0_baseline_500m', 'mean6_gmw_cov_pct': 71.1, 'mean6_cand_F1': 0.59, 'mean6_cand_Kappa': 0.49, 'mean6_cand_IoU': 0.46, 'mean6_full_P': 0.78, 'mean6_full_R': 0.42, 'mean6_full_F1': 0.486, 'mean6_full_IoU': 0.350, 'humid5_full_F1': 0.579},
            {'classifier': 'S0_raw_xgb', 'variant': 'V2a_gem15_dtm_5m', 'mean6_gmw_cov_pct': 78.3, 'mean6_cand_F1': 0.58, 'mean6_cand_Kappa': 0.49, 'mean6_cand_IoU': 0.46, 'mean6_full_P': 0.78, 'mean6_full_R': 0.45, 'mean6_full_F1': 0.499, 'mean6_full_IoU': 0.369, 'humid5_full_F1': 0.594},
            {'classifier': 'S9_ood_gated_M6_centered', 'variant': 'V0_baseline_500m', 'mean6_gmw_cov_pct': 71.1, 'mean6_cand_F1': 0.734, 'mean6_cand_Kappa': 0.644, 'mean6_cand_IoU': 0.596, 'mean6_full_P': 0.67, 'mean6_full_R': 0.60, 'mean6_full_F1': 0.628, 'mean6_full_IoU': 0.472, 'humid5_full_F1': 0.638},
            {'classifier': 'S9_ood_gated_M6_centered', 'variant': 'V1b_spectral_1500m', 'mean6_gmw_cov_pct': 79.1, 'mean6_cand_F1': 0.688, 'mean6_cand_Kappa': 0.626, 'mean6_cand_IoU': 0.540, 'mean6_full_P': 0.61, 'mean6_full_R': 0.68, 'mean6_full_F1': 0.631, 'mean6_full_IoU': 0.488, 'humid5_full_F1': 0.636},
            {'classifier': 'S9_ood_gated_M6_centered', 'variant': 'V2a_gem15_dtm_5m', 'mean6_gmw_cov_pct': 78.3, 'mean6_cand_F1': 0.728, 'mean6_cand_Kappa': 0.651, 'mean6_cand_IoU': 0.590, 'mean6_full_P': 0.67, 'mean6_full_R': 0.65, 'mean6_full_F1': 0.655, 'mean6_full_IoU': 0.508, 'humid5_full_F1': 0.665},
            {'classifier': 'S9_ood_gated_M6_centered', 'variant': 'V3a_gem15_5m_slope_hydro', 'mean6_gmw_cov_pct': 81.0, 'mean6_cand_F1': 0.713, 'mean6_cand_Kappa': 0.642, 'mean6_cand_IoU': 0.575, 'mean6_full_P': 0.65, 'mean6_full_R': 0.66, 'mean6_full_F1': 0.652, 'mean6_full_IoU': 0.505, 'humid5_full_F1': 0.656},
            {'classifier': 'S9_ood_gated_M6_centered', 'variant': 'V2d_glo30_dem_5m', 'mean6_gmw_cov_pct': 50.3, 'mean6_cand_F1': 0.665, 'mean6_cand_Kappa': 0.568, 'mean6_cand_IoU': 0.500, 'mean6_full_P': 0.63, 'mean6_full_R': 0.38, 'mean6_full_F1': 0.455, 'mean6_full_IoU': 0.313, 'humid5_full_F1': 0.429},
        ])
        dem_m_rows = []
        for s in SITE_ORDER:
            for clf, v, ff1, cf1, cov in [
                ('S0_raw_xgb', 'V0_baseline_500m', 0.486, 0.590, 71.1),
                ('S0_raw_xgb', 'V2a_gem15_dtm_5m', 0.499, 0.580, 78.3),
                ('S9_ood_gated_M6_centered', 'V0_baseline_500m', 0.628, 0.734, 71.1),
                ('S9_ood_gated_M6_centered', 'V2a_gem15_dtm_5m', 0.655, 0.728, 78.3),
                ('S9_ood_gated_M6_centered', 'V3a_gem15_5m_slope_hydro', 0.652, 0.713, 81.0),
                ('S9_ood_gated_M6_centered', 'V2d_glo30_dem_5m', 0.455, 0.665, 50.3),
            ]:
                dem_m_rows.append({
                    'site': s, 'classifier': clf, 'variant': v,
                    'full_F1': ff1, 'cand_F1': cf1, 'gmw_cov_pct': cov,
                })
        return {
            'threshold_summary': th_sum,
            'calibration_summary': cal_sum,
            'calibration_metrics': cal_m,
            'feature_tier_summary': ft_sum,
            'feature_tier_metrics': ft_m,
            'dem_mask_summary': dem_sum,
            'dem_mask_metrics': pd.DataFrame(dem_m_rows),
        }

    def test_domain_separated_builders_and_attribution(self):
        outputs = self._make_synthetic_outputs()
        cand_df = build_candidate_zone_comparison(outputs)
        full_df = build_full_scene_attribution(outputs)
        attr_df = build_component_attribution_summary(cand_df, full_df)
        persite_df = build_persite_progression_table(outputs)

        self.assertTrue((cand_df['eval_domain'] == 'candidate_zone_V0_500m').all())
        self.assertTrue((full_df['eval_domain'] == 'full_scene_valid').all())
        self.assertIn('paired_cand_F1', full_df.columns)
        self.assertIn('Spectral x Topographic Synergy (Interaction Term)', set(attr_df['component']))
        self.assertEqual(len(persite_df), len(SITE_ORDER) + 1)

        s9_v2a = full_df[
            (full_df['classifier'] == 'S9_ood_gated_M6_centered')
            & (full_df['mask_variant'] == 'V2a_gem15_dtm_5m')
        ].iloc[0]
        self.assertAlmostEqual(s9_v2a['delta_full_F1_vs_S0_V0'], 0.169, places=3)

    def test_load_experiment_outputs_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded, missing = load_experiment_outputs(Path(tmp))
            self.assertEqual(loaded, {})
            self.assertGreaterEqual(len(missing), 7)
            self.assertIn(EXPECTED_RESULT_FILES['dem_mask_summary'], missing)


if __name__ == '__main__':
    unittest.main()
