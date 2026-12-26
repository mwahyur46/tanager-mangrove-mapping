import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyproj
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

import run_03
from src.spatial_viz import get_mapbox_provider, reproject_array_to_4326
from src.spectral_resampling import (
    S2_TARGET_BANDS,
    SCENARIO_B_BAND_ORDER,
    compute_scenario_b_indices,
    load_scenario_b_indices,
    resample_hyperspectral_to_s2,
    write_scenario_b_outputs,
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

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ref_tif = tmp / 'ref_bands.tif'
            crs_utm = CRS.from_wkt(pyproj.CRS.from_epsg(32650).to_wkt())
            transform = Affine(30.0, 0.0, 560000.0, 0.0, -30.0, 55000.0)
            with rasterio.open(
                ref_tif, 'w', driver='GTiff',
                height=h, width=w, count=1, dtype='float32',
                crs=crs_utm, transform=transform,
            ) as dst:
                dst.write(np.zeros((h, w), dtype=np.float32), 1)

            out_path = write_scenario_b_outputs(
                indices_b, reference_tif=ref_tif, out_dir=tmp, site_key='test_site'
            )
            loaded, meta = load_scenario_b_indices(out_path)
            self.assertEqual(list(loaded.keys()), list(SCENARIO_B_BAND_ORDER))
            self.assertEqual(meta['shape'], (h, w))
            for name in SCENARIO_B_BAND_ORDER:
                np.testing.assert_allclose(loaded[name], indices_b[name], rtol=1e-6)

            # Fallback when reference_tif does not exist yet
            missing_ref = tmp / 'missing_bands.tif'
            out_fb = write_scenario_b_outputs(
                indices_b,
                reference_tif=missing_ref,
                out_dir=tmp,
                site_key='test_site_fb',
                reference_meta={'crs': crs_utm, 'transform': transform},
            )
            loaded_fb, meta_fb = load_scenario_b_indices(out_fb)
            self.assertEqual(meta_fb['shape'], (h, w))
            self.assertEqual(meta_fb['transform'], transform)
            for name in SCENARIO_B_BAND_ORDER:
                np.testing.assert_allclose(loaded_fb[name], indices_b[name], rtol=1e-6)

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

    def test_get_mapbox_provider(self):
        provider = get_mapbox_provider(mapbox_token='pk.dummy_token', style='light-v11')
        self.assertIsNotNone(provider)
        url = provider.build_url(x=1, y=2, z=3) if hasattr(provider, 'build_url') else str(provider)
        self.assertIn('api.mapbox.com/styles/v1/mapbox/light-v11/tiles/256', url)
        self.assertIn('pk.dummy_token', url)


if __name__ == '__main__':
    unittest.main()
