import unittest

import numpy as np
import pyproj
from rasterio.crs import CRS
from rasterio.transform import Affine

import run_03
from src.spatial_viz import reproject_array_to_4326
from src.spectral_resampling import (
    S2_TARGET_BANDS,
    compute_scenario_b_indices,
    resample_hyperspectral_to_s2,
)


class TestSpectralResamplingAndViz(unittest.TestCase):
    def test_resample_hyperspectral_to_s2_and_indices(self):
        wl = np.linspace(380, 2500, 426).astype(np.float32)
        h, w = 4, 4
        # Constant reflectance per wavelength ramp
        cube = np.broadcast_to(
            np.linspace(0.05, 0.50, 426, dtype=np.float32)[:, None, None],
            (426, h, w),
        ).copy()

        # Synthetic narrow boxcar SRF around each S2 target band center
        srf_dict = {}
        for name, info in S2_TARGET_BANDS.items():
            c = float(info['center'])
            srf_wl = np.array([c - 20.0, c - 10.0, c, c + 10.0, c + 20.0], dtype=np.float32)
            srf_w = np.array([0.0, 0.5, 1.0, 0.5, 0.0], dtype=np.float32)
            srf_dict[name] = (srf_wl, srf_w)

        resampled = resample_hyperspectral_to_s2(cube, wl, srf_dict)
        self.assertEqual(set(resampled.keys()), set(S2_TARGET_BANDS.keys()))
        for arr in resampled.values():
            self.assertEqual(arr.shape, (h, w))
            self.assertTrue(np.all(np.isfinite(arr)))

        indices_b = compute_scenario_b_indices(resampled)
        expected = {'NDVI', 'MNDWI', 'NDMI', 'CMRI', 'NDRE', 'SAVI', 'MVI', 'EMI'}
        self.assertEqual(set(indices_b.keys()), expected)
        for arr in indices_b.values():
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(arr)))

    def test_reproject_array_to_4326_from_utm(self):
        crs_utm = CRS.from_wkt(pyproj.CRS.from_epsg(32650).to_wkt())
        transform = Affine(30.0, 0.0, 560000.0, 0.0, -30.0, 55000.0)
        arr = np.ones((10, 10), dtype=np.float32)

        img, extent = reproject_array_to_4326(arr, crs_utm, transform)
        left, right, bottom, top = extent
        self.assertGreater(right, left)
        self.assertGreater(top, bottom)
        # UTM zone 50N near Sangatta (~117.5 E, ~0.5 N)
        self.assertGreater(left, 117.0)
        self.assertLess(right, 118.5)
        self.assertGreater(bottom, 0.0)
        self.assertLess(top, 1.0)
        self.assertGreater(img.size, 0)

    def test_run_03_cli_argument_parsing(self):
        args = run_03.parse_args(['--sites', 'australia', 'elsalvador', '--no-plot'])
        self.assertEqual(args.sites, ['australia', 'elsalvador'])
        self.assertTrue(args.no_plot)
        self.assertEqual(args.model_name, 'XGBoost')


if __name__ == '__main__':
    unittest.main()
