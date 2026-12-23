import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyproj
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from src.preprocessing import (
    apply_adaptive_threshold,
    compute_all_indices,
    compute_coastal_candidate_mask,
    compute_reip,
    detect_bimodal_threshold,
    save_raster,
)


def _utm_crs(epsg: int = 32650) -> CRS:
    return CRS.from_wkt(pyproj.CRS.from_epsg(epsg).to_wkt())


class TestPreprocessing(unittest.TestCase):
    def test_compute_all_indices_values_and_guards(self):
        h, w = 8, 8
        bands = {
            'green'  : np.full((h, w), 0.08, dtype=np.float32),
            'red'    : np.full((h, w), 0.05, dtype=np.float32),
            'rededge': np.full((h, w), 0.15, dtype=np.float32),
            'nir'    : np.full((h, w), 0.45, dtype=np.float32),
            'swir1'  : np.full((h, w), 0.14, dtype=np.float32),
            'swir2'  : np.full((h, w), 0.07, dtype=np.float32),
        }
        # Inject zero pixel to test division-by-zero guard
        for arr in bands.values():
            arr[0, 0] = 0.0

        indices = compute_all_indices({'reflectance_bands': bands})
        expected_keys = {'NDVI', 'MNDWI', 'NDMI', 'CMRI', 'NDRE', 'SAVI', 'MVI', 'EMI'}
        self.assertEqual(set(indices.keys()), expected_keys)

        for name, arr in indices.items():
            self.assertEqual(arr.shape, (h, w))
            self.assertTrue(np.all(np.isfinite(arr)), f'{name} has non-finite values')

        self.assertGreater(indices['NDVI'][1, 1], 0.7)
        self.assertGreater(indices['NDMI'][1, 1], 0.4)
        self.assertGreater(indices['MVI'][1, 1], 1.0)
        self.assertLessEqual(indices['MVI'].max(), 20.0)
        self.assertGreaterEqual(indices['MVI'].min(), -1.0)

    def test_compute_reip_synthetic_red_edge(self):
        wl = np.linspace(380, 2500, 426).astype(np.float32)
        h, w = 4, 4
        # Smooth logistic rise centered at 715 nm -> peak derivative near 715 nm
        curve = 0.05 + 0.40 / (1.0 + np.exp(-(wl - 715.0) / 10.0))
        refl = np.broadcast_to(curve[:, None, None], (426, h, w)).copy().astype(np.float32)
        # Pixel (0, 0): NaN in red-edge window
        refl[:, 0, 0] = np.nan
        # Pixel (0, 1): flat spectrum (zero derivative -> masked to NaN)
        refl[:, 0, 1] = 0.10

        reip = compute_reip({'reflectance': refl, 'wavelengths': wl})
        self.assertEqual(reip.shape, (h, w))
        self.assertTrue(np.isnan(reip[0, 0]))
        self.assertTrue(np.isnan(reip[0, 1]))
        self.assertAlmostEqual(float(reip[2, 2]), 715.0, delta=6.0)

    def test_detect_bimodal_threshold_modes(self):
        rng = np.random.default_rng(42)
        bimodal = np.concatenate([
            rng.normal(-0.2, 0.12, 4000),
            rng.normal(0.5, 0.12, 4000),
        ]).reshape(80, 100)
        t_bi, method_bi = detect_bimodal_threshold(bimodal)
        self.assertEqual(method_bi, 'bimodal')
        self.assertGreater(t_bi, -0.05)
        self.assertLess(t_bi, 0.35)

        t_forced, method_forced = detect_bimodal_threshold(bimodal, force_otsu=True)
        self.assertEqual(method_forced, 'otsu_forced')
        self.assertTrue(np.isfinite(t_forced))

        # Exact uniform distribution across 256 bins has flat counts (0 peaks) -> Otsu fallback
        unimodal = np.repeat(np.linspace(0.0, 1.0, 256, dtype=np.float32), 10).reshape(64, 40)
        t_uni, method_uni = detect_bimodal_threshold(unimodal)
        self.assertEqual(method_uni, 'otsu')
        self.assertTrue(np.isfinite(t_uni))

        empty = np.full((10, 10), np.nan)
        t_emp, method_emp = detect_bimodal_threshold(empty)
        self.assertEqual(method_emp, 'empty')
        self.assertTrue(np.isnan(t_emp))

    def test_coastal_candidate_mask_hard_cap(self):
        # 20 rows x 100 cols at 30 m pixel size -> 3,000 m wide
        # Cols 0..9 = open water, Cols 10..99 = vegetation (2,700 m inland)
        h, w = 20, 100
        mndwi = np.full((h, w), -0.4, dtype=np.float32)
        mndwi[:, :10] = 0.6

        savi = np.full((h, w), 0.6, dtype=np.float32)
        savi[:, :10] = -0.2

        data = {
            'transform': Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 100000.0),
            'crs': _utm_crs(),
        }
        indices = {'MNDWI': mndwi, 'SAVI': savi}

        mask, diag = compute_coastal_candidate_mask(
            data, indices, max_buffer_m=500.0, return_diagnostics=True
        )
        self.assertTrue(diag['buffer_capped'])
        self.assertAlmostEqual(diag['buffer_t_m'], 500.0, places=3)
        # Water columns must be excluded
        self.assertFalse(mask[:, :10].any())
        # Immediate coastal strip must be included
        self.assertTrue(mask[:, 11:20].all())
        # Far inland columns (>500 m from col 9, i.e., col > 26) must be excluded
        self.assertFalse(mask[:, 30:].any())

    def test_apply_adaptive_threshold_mvi_forced_otsu(self):
        rng = np.random.default_rng(42)
        indices = {
            'MVI': np.clip(rng.exponential(2.0, (50, 50)), -1, 20).astype(np.float32),
            'NDMI': np.concatenate([
                rng.normal(-0.1, 0.05, 1250),
                rng.normal(0.4, 0.05, 1250),
            ]).reshape(50, 50).astype(np.float32),
        }
        thresholds = apply_adaptive_threshold(
            indices, scene_id='synthetic', force_otsu_indices=['MVI']
        )
        self.assertTrue(np.isfinite(thresholds['MVI']))
        self.assertTrue(np.isfinite(thresholds['NDMI']))

    def test_save_raster_signed_int8_and_float32(self):
        ref = {
            'crs': _utm_crs(),
            'transform': Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 100000.0),
        }
        arr_int = np.array([[-1, 0, 1], [1, 0, -1]], dtype=np.int8)
        arr_flt = np.array([[np.nan, 0.5], [1.2, 0.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            p_int = Path(tmp) / 'extent.tif'
            save_raster(arr_int, str(p_int), ref)
            with rasterio.open(p_int) as src:
                self.assertEqual(src.dtypes[0], 'int8')
                self.assertEqual(src.nodata, -1)
                np.testing.assert_array_equal(src.read(1), arr_int)

            p_flt = Path(tmp) / 'reip.tif'
            save_raster(arr_flt, str(p_flt), ref)
            with rasterio.open(p_flt) as src:
                self.assertEqual(src.dtypes[0], 'float32')
                read_flt = src.read(1)
                self.assertTrue(np.isnan(read_flt[0, 0]))
                self.assertAlmostEqual(float(read_flt[0, 1]), 0.5, places=5)


if __name__ == '__main__':
    unittest.main()
