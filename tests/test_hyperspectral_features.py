import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pyproj
from rasterio.crs import CRS
from rasterio.transform import Affine

from src.hyperspectral_features import (
    REFLECTANCE_PATH,
    SCENARIO_C_FEATURES,
    compute_continuum_removed_depth,
    compute_red_edge_max_derivative,
    compute_scenario_c_features,
    extract_candidate_spectra_from_hdf5,
    filter_globally_valid_bands,
    fit_transform_anchor_pca,
    load_shape_features_resampled,
    save_shape_features_geotiff,
    select_clean_vswir_bands,
)


class TestHyperspectralFeatures(unittest.TestCase):
    def _make_synthetic_cube(self, h=12, w=12):
        wl = np.linspace(380.0, 2500.0, 426).astype(np.float32)
        # Smooth vegetation-like spectrum with red-edge ramp and Gaussian absorption dips
        red_edge = 0.05 + 0.40 / (1.0 + np.exp(-(wl - 715.0) / 10.0))
        dip_970 = 0.08 * np.exp(-0.5 * ((wl - 975.0) / 20.0) ** 2)
        dip_1200 = 0.10 * np.exp(-0.5 * ((wl - 1195.0) / 25.0) ** 2)
        dip_2200 = 0.06 * np.exp(-0.5 * ((wl - 2180.0) / 30.0) ** 2)
        base_spec = (red_edge - dip_970 - dip_1200 - dip_2200).astype(np.float32)
        base_spec = np.clip(base_spec, 0.02, 0.90)

        refl = np.broadcast_to(base_spec[:, None, None], (426, h, w)).copy()
        # Flat bare-soil pixel (no red edge, no water dips)
        refl[:, 0, 0] = 0.25
        # Nodata pixel
        refl[:, 0, 1] = np.nan

        crs = CRS.from_wkt(pyproj.CRS.from_epsg(32650).to_wkt())
        transform = Affine(30.0, 0.0, 560000.0, 0.0, -30.0, 55000.0)
        return {'reflectance': refl, 'wavelengths': wl, 'crs': crs, 'transform': transform}

    def test_scenario_c_shape_features_and_geotiff_roundtrip(self):
        data = self._make_synthetic_cube()
        feats = compute_scenario_c_features(data)

        self.assertEqual(tuple(feats.keys()), SCENARIO_C_FEATURES)
        for name, arr in feats.items():
            self.assertEqual(arr.shape, (12, 12))
            self.assertTrue(np.isnan(arr[0, 1]), msg=f'{name} should be NaN on nodata pixel')

        # Vegetation pixel (5, 5) must show real absorption depths & positive red-edge slope
        self.assertGreater(float(feats['CWAD_970'][5, 5]), 0.10)
        self.assertGreater(float(feats['CWAD_1200'][5, 5]), 0.15)
        self.assertGreater(float(feats['SWIR2_AD_2200'][5, 5]), 0.05)
        self.assertGreater(float(feats['RED_MAX_DERIV'][5, 5]), 0.005)

        # Flat spectrum (0, 0) has zero absorption depth and NaN red-edge slope (<= 0)
        self.assertAlmostEqual(float(feats['CWAD_970'][0, 0]), 0.0, places=4)
        self.assertTrue(np.isnan(feats['RED_MAX_DERIV'][0, 0]))

        # GeoTIFF save + resample roundtrip
        with tempfile.TemporaryDirectory() as tmpdir:
            tif = Path(tmpdir) / 'shape_test.tif'
            save_shape_features_geotiff(feats, str(tif), data)
            loaded = load_shape_features_resampled(
                str(tif), (12, 12), data['transform'], data['crs']
            )
            self.assertEqual(set(loaded.keys()), set(SCENARIO_C_FEATURES))
            np.testing.assert_allclose(loaded['CWAD_970'][5, 5], feats['CWAD_970'][5, 5], atol=1e-5)

    def test_clean_vswir_mask_hdf5_streaming_and_pca(self):
        data = self._make_synthetic_cube(h=10, w=10)
        keep = select_clean_vswir_bands(data['wavelengths'])
        # Should drop water-vapor & edge regions cleanly (~340-360 bands kept)
        self.assertGreater(int(keep.sum()), 320)
        self.assertLess(int(keep.sum()), 390)

        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / 'synthetic_tanager.h5'
            refl_disk = data['reflectance'].copy()
            refl_disk[np.isnan(refl_disk)] = -9999.0

            with h5py.File(h5_path, 'w') as f:
                grp = f.create_group('HDFEOS/GRIDS/HYP')
                grp.attrs['epsg_code'] = 32650
                f.create_dataset(REFLECTANCE_PATH, data=refl_disk)
                meta_grp = f.create_group('HDFEOS INFORMATION')
                ul_x, ul_y = 560000.0, 55000.0
                lr_x, lr_y = ul_x + 10 * 30.0, ul_y - 10 * 30.0
                meta_str = (
                    f'XDim=10\nYDim=10\n'
                    f'UpperLeftPointMtrs=({ul_x},{ul_y})\n'
                    f'LowerRightMtrs=({lr_x},{lr_y})\n'
                ).encode('ascii')
                meta_grp.create_dataset('StructMetadata.0', data=meta_str)

            cand = np.zeros((10, 10), dtype=bool)
            cand[2:8, 2:8] = True
            extracted = extract_candidate_spectra_from_hdf5(
                str(h5_path), data['transform'], data['crs'], cand, exclude_water_vapor=True
            )
            extracted_mem = extract_candidate_spectra_from_hdf5(
                str(h5_path), data['transform'], data['crs'], cand,
                exclude_water_vapor=True, h5_data=data,
            )
            self.assertEqual(extracted['spectra'].shape, (36, int(keep.sum())))
            self.assertTrue(np.all(extracted['in_bounds']))
            np.testing.assert_allclose(extracted['spectra'], extracted_mem['spectra'], equal_nan=True)

            # Global clean band filter + zero-leakage PCA
            rng = np.random.default_rng(42)
            X_a = extracted['spectra'] + rng.normal(0, 0.01, size=extracted['spectra'].shape).astype(np.float32)
            X_b = extracted['spectra'] + rng.normal(0.02, 0.01, size=extracted['spectra'].shape).astype(np.float32)
            good_bands = filter_globally_valid_bands({'a': X_a, 'b': X_b})
            self.assertEqual(int(good_bands.sum()), X_a.shape[1])

            pipe, trans, evr = fit_transform_anchor_pca(
                X_a[:, good_bands], {'a': X_a[:, good_bands], 'b': X_b[:, good_bands]}, n_components=5
            )
            self.assertEqual(trans['a'].shape, (36, 5))
            self.assertEqual(trans['b'].shape, (36, 5))
            self.assertEqual(len(evr), 5)


if __name__ == '__main__':
    unittest.main()
