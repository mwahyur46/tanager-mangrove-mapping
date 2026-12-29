import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from src.dem_masking import (
    MASK_VARIANTS,
    aggregate_15m_to_tanager_grid,
    compute_dem_coastal_candidate_mask,
    compute_terrain_slope_deg,
    diagnose_gem15_site,
    estimate_local_water_datum,
    evaluate_dual_domain,
    fill_dem_voids_coastal,
    identify_marine_water,
)
from src.preprocessing import compute_coastal_candidate_mask


class TestDemMasking(unittest.TestCase):
    def _make_synthetic_coast(self, datum_offset=0.0):
        """
        Build a synthetic 60x60 coastal scene (30 m pixels):
          cols 0..9   : ocean (marine water, touching border, DTM = NaN except edge)
          cols 10..34 : flat intertidal mangrove plain (z = datum + 1.5 m)
          cols 35..59 : steep upland hill (z = datum + 20..80 m) with an inland
                        freshwater lake at rows 20..30, cols 42..50 (z = datum + 25 m)
        """
        h, w = 60, 60
        mndwi = np.full((h, w), -0.4, dtype=np.float32)
        savi = np.full((h, w), 0.6, dtype=np.float32)

        # Marine ocean on left edge
        mndwi[:, :10] = 0.6
        savi[:, :10] = -0.3

        # Inland freshwater pond at high elevation
        mndwi[20:30, 42:50] = 0.55
        savi[20:30, 42:50] = -0.2

        dtm = np.full((h, w), datum_offset + 1.5, dtype=np.float32)
        # Ocean masked as NaN except nearshore col 9 at datum_offset
        dtm[:, :9] = np.nan
        dtm[:, 9] = datum_offset
        # Steep inland hillslope starting at col 35
        for c in range(35, w):
            dtm[:, c] = datum_offset + 15.0 + (c - 35) * 3.0
        # Inland lake sits at +25 m
        dtm[20:30, 42:50] = datum_offset + 25.0
        # Add 1-px seaward-fringe void and 1-px upland stereo void
        dtm[5, 10] = np.nan
        dtm[10, 48] = np.nan

        data = {
            'transform': Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 100000.0),
            'crs': CRS.from_epsg(32650),
        }
        indices = {'MNDWI': mndwi, 'SAVI': savi}
        return data, indices, dtm

    def test_exact_2x2_aggregation_15m_to_30m(self):
        with tempfile.TemporaryDirectory() as tmp:
            h30, w30 = 8, 10
            pad30 = 2
            h15, w15 = (h30 + 2 * pad30) * 2, (w30 + 2 * pad30) * 2
            dst_t = Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 100000.0)
            src_t = Affine(15.0, 0.0, 500000.0 - pad30 * 30.0, 0.0, -15.0, 100000.0 + pad30 * 30.0)
            crs = CRS.from_epsg(32650)

            arr15 = np.full((h15, w15), 10.0, dtype=np.float32)
            # Inside target pixel (0, 0) -> 15m rows 4:6, cols 4:6: three finite + one NaN
            arr15[4:6, 4:6] = np.array([[2.0, 4.0], [6.0, np.nan]], dtype=np.float32)
            p = Path(tmp) / 'dtm15.tif'
            with rasterio.open(
                p, 'w', driver='GTiff', height=h15, width=w15, count=1,
                dtype='float32', crs=crs, transform=src_t, nodata=np.nan
            ) as dst:
                dst.write(arr15, 1)

            out30 = aggregate_15m_to_tanager_grid(str(p), (h30, w30), dst_t, crs)
            self.assertEqual(out30.shape, (h30, w30))
            self.assertAlmostEqual(float(out30[0, 0]), 4.0, places=5)
            self.assertAlmostEqual(float(out30[3, 4]), 10.0, places=5)

    def test_datum_offset_void_fill_and_slope(self):
        data, indices, dtm = self._make_synthetic_coast(datum_offset=5.2)
        water = indices['MNDWI'] > 0.0
        valid = np.ones_like(water, dtype=bool)

        marine = identify_marine_water(water, valid)
        self.assertTrue(np.all(marine[:, :10]))
        self.assertFalse(np.any(marine[20:30, 42:50]))  # inland lake excluded

        datum = estimate_local_water_datum(dtm, water, valid)
        self.assertEqual(datum['source'], 'nearshore_marine_water')
        self.assertAlmostEqual(datum['z_sea_m'], 5.2, places=4)

        filled = fill_dem_voids_coastal(dtm, water, datum['z_sea_m'])
        self.assertTrue(np.all(np.isfinite(filled)))
        # Seaward fringe void gets coastal flat elevation (~6.7 m), NOT upland
        self.assertLess(float(filled[5, 10] - datum['z_sea_m']), 2.5)
        # Upland void gets surrounding upland elevation (>40 m), NOT sea level
        self.assertGreater(float(filled[10, 48] - datum['z_sea_m']), 40.0)

        slope = compute_terrain_slope_deg(filled, pixel_size_m=30.0)
        # Flat plain has ~0 deg slope; steep hill (3 m per 30 m = 5.71 deg) > 5 deg
        self.assertLess(float(np.median(slope[:, 12:30])), 0.5)
        self.assertGreater(float(np.median(slope[:, 38:55])), 5.0)

    def test_variants_reject_inland_upland_and_preserve_baseline_parity(self):
        data, indices, dtm = self._make_synthetic_coast(datum_offset=5.2)

        # V0 bit-exact parity with locked compute_coastal_candidate_mask
        m_locked = compute_coastal_candidate_mask(data, indices, max_buffer_m=500.0)
        m_v0 = compute_dem_coastal_candidate_mask(data, indices, dtm_raw=None, variant='V0_baseline_500m')
        np.testing.assert_array_equal(m_locked, m_v0)

        # V0 includes vegetation around the elevated inland freshwater lake
        self.assertTrue(np.any(m_v0[18:32, 40:52]))

        # V2a (GEM-15 DTM <= 5 m) and V3a (DTM <= 5 m + slope <= 5 deg + hydro)
        # reject all upland vegetation around the +25 m inland lake while capturing
        # the full 750 m wide flat intertidal plain (cols 10..34)!
        m_v2a = compute_dem_coastal_candidate_mask(data, indices, dtm_raw=dtm, variant='V2a_gem15_dtm_5m')
        m_v3a, diag = compute_dem_coastal_candidate_mask(
            data, indices, dtm_raw=dtm, variant='V3a_gem15_5m_slope_hydro', return_diagnostics=True
        )
        self.assertFalse(np.any(m_v2a[:, 35:]))
        self.assertFalse(np.any(m_v3a[:, 35:]))
        self.assertTrue(np.all(m_v3a[10:50, 12:33]))
        self.assertAlmostEqual(diag['z_sea_m'], 5.2, places=3)

        # Diagnostics run cleanly
        qa = diagnose_gem15_site(data, indices, dtm_raw=dtm, dsm_raw=dtm + 4.0, glo30_raw=dtm + 3.0)
        self.assertAlmostEqual(qa['qa_dsm_minus_dtm_med_m'], 4.0, places=2)
        self.assertAlmostEqual(qa['qa_dtm_minus_glo30_med_m'], -3.0, places=2)

    def test_evaluate_dual_domain_reports_coverage_and_full_scene_f1(self):
        gmw = np.zeros((10, 10), dtype=np.uint8)
        gmw[:, :4] = 1  # 40 mangrove px total
        cand = np.zeros((10, 10), dtype=bool)
        cand[:, :2] = True  # covers only half of GMW (50%)
        ext = np.zeros((10, 10), dtype=np.int8)
        ext[:, :2] = 1  # perfect inside candidate zone

        res = evaluate_dual_domain(ext, gmw, cand)
        self.assertAlmostEqual(res['gmw_cov_pct'], 50.0, places=4)
        self.assertAlmostEqual(res['cand_F1'], 1.0, places=4)
        # Full scene has TP=20, FP=0, FN=20 -> F1 = 40/60 = 0.6667
        self.assertAlmostEqual(res['full_F1'], 2.0 / 3.0, places=4)
        self.assertIn('V3a_gem15_5m_slope_hydro', MASK_VARIANTS)


if __name__ == '__main__':
    unittest.main()
