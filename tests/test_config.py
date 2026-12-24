import json
import os
import tempfile
import unittest
from pathlib import Path

from src.config import (
    ALL_SITE_LABELS,
    FORCE_OTSU_INDICES,
    MAX_BUFFER_M,
    PIXEL_AREA_HA,
    ProjectPaths,
    RANDOM_STATE,
    SCENES,
    SITE_LABELS,
    TRAIN_SCENE_ID,
    TRAIN_SITE,
    TRANSFER_SITES,
    get_project_root,
    load_config,
    load_mapbox_token,
)
from src import transferability


class TestConfig(unittest.TestCase):
    def test_locked_constants(self):
        self.assertEqual(RANDOM_STATE, 42)
        self.assertEqual(MAX_BUFFER_M, 500.0)
        self.assertEqual(FORCE_OTSU_INDICES, ('MVI',))
        self.assertAlmostEqual(PIXEL_AREA_HA, 0.09)

    def test_site_registries_consistent(self):
        self.assertEqual(TRAIN_SITE, 'sangatta')
        self.assertEqual(SCENES[TRAIN_SITE], TRAIN_SCENE_ID)
        self.assertEqual(len(TRANSFER_SITES), 5)
        self.assertEqual(len(SCENES), 6)
        self.assertEqual(set(TRANSFER_SITES.keys()), set(SITE_LABELS.keys()))
        self.assertEqual(set(SCENES.keys()), set(ALL_SITE_LABELS.keys()))
        # Backward compatibility re-export
        self.assertEqual(transferability.TRANSFER_SITES, TRANSFER_SITES)
        self.assertEqual(transferability.SITE_LABELS, SITE_LABELS)

    def test_get_project_root_local_and_override(self):
        root = get_project_root()
        self.assertTrue((root / 'src' / 'config.py').exists())

        with tempfile.TemporaryDirectory() as tmp:
            override = get_project_root(tmp)
            self.assertEqual(override, Path(tmp).resolve())

            old_env = os.environ.get('TANAGER_ROOT')
            try:
                os.environ['TANAGER_ROOT'] = tmp
                self.assertEqual(get_project_root(), Path(tmp).resolve())
            finally:
                if old_env is None:
                    os.environ.pop('TANAGER_ROOT', None)
                else:
                    os.environ['TANAGER_ROOT'] = old_env

    def test_project_paths_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = ProjectPaths.from_root(tmp)
            paths.ensure_output_dirs()
            self.assertTrue(paths.outputs_models.is_dir())
            self.assertTrue(paths.outputs_results.is_dir())
            self.assertTrue(paths.outputs_figures.is_dir())
            self.assertTrue(paths.outputs_vector.is_dir())

            self.assertEqual(
                paths.h5_path('sangatta').name,
                f'sangatta_{TRAIN_SCENE_ID}_ortho_sr_hdf5.h5',
            )
            self.assertEqual(
                paths.bands_path('australia').name,
                f'australia_{SCENES["australia"]}_bands.tif',
            )
            self.assertEqual(
                paths.reip_path('australia').name,
                f'reip_australia_{SCENES["australia"]}.tif',
            )
            self.assertEqual(
                paths.thresholds_path('gujarat').name,
                f'thresholds_gujarat_{SCENES["gujarat"]}.json',
            )
            self.assertEqual(paths.gmw_dir('v4.1').name, 'gmwv_4_1')
            self.assertEqual(paths.gmw_dir('v3').name, 'gmw_v3')
            self.assertEqual(
                paths.gmw_path('elsalvador', version='v4.1').name,
                f'gmw_elsalvador_{SCENES["elsalvador"]}.geojson',
            )
            with self.assertRaises(ValueError):
                paths.gmw_dir('v99')

    def test_load_config_and_mapbox_token(self):
        old_env = os.environ.pop('MAPBOX_TOKEN', None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_dir = Path(tmp) / 'config'
                cfg_dir.mkdir()
                # Placeholder token is ignored
                (cfg_dir / 'config.json').write_text(
                    json.dumps({'mapbox_token': 'YOUR_MAPBOX_PUBLIC_TOKEN'}),
                    encoding='utf-8',
                )
                self.assertEqual(load_mapbox_token(tmp), '')

                # Real token is loaded from config/config.json
                (cfg_dir / 'config.json').write_text(
                    json.dumps({'mapbox_token': 'pk.test_token_123'}),
                    encoding='utf-8',
                )
                self.assertEqual(load_config(tmp)['mapbox_token'], 'pk.test_token_123')
                self.assertEqual(load_mapbox_token(tmp), 'pk.test_token_123')
        finally:
            if old_env is not None:
                os.environ['MAPBOX_TOKEN'] = old_env


if __name__ == '__main__':
    unittest.main()
