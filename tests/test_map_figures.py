import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pyproj
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import box

from src.map_figures import (
    build_agreement_panel,
    build_multizoom_map,
    build_singlezoom_map,
    build_world_overview_map,
)
from src.spatial_viz import read_true_color_wgs84


class TestMapFigures(unittest.TestCase):
    def _create_synthetic_assets(self, tmp: Path):
        crs_wgs84 = CRS.from_wkt(pyproj.CRS.from_epsg(4326).to_wkt())
        transform = Affine(0.01, 0.0, 117.50, 0.0, -0.01, 0.60)
        h, w = 10, 10

        # 3-band true-color GeoTIFF
        rgb_tif = tmp / 'scene_rgb.tif'
        with rasterio.open(
            rgb_tif, 'w', driver='GTiff',
            height=h, width=w, count=3, dtype='float32',
            crs=crs_wgs84, transform=transform,
        ) as dst:
            for b in range(1, 4):
                dst.write(np.full((h, w), 0.1 * b, dtype=np.float32), b)

        # Binary extent GeoTIFF
        ext_tif = tmp / 'extent.tif'
        ext = np.zeros((h, w), dtype=np.int8)
        ext[2:7, 2:7] = 1
        with rasterio.open(
            ext_tif, 'w', driver='GTiff',
            height=h, width=w, count=1, dtype='int8',
            crs=crs_wgs84, transform=transform, nodata=-1,
        ) as dst:
            dst.write(ext, 1)

        # Candidate mask GeoTIFF
        cand_tif = tmp / 'candidate.tif'
        cand = np.ones((h, w), dtype=np.uint8)
        with rasterio.open(
            cand_tif, 'w', driver='GTiff',
            height=h, width=w, count=1, dtype='uint8',
            crs=crs_wgs84, transform=transform, nodata=0,
        ) as dst:
            dst.write(cand, 1)

        # AOI and GMW GeoJSONs
        aoi_path = tmp / 'aoi.geojson'
        gpd.GeoDataFrame(
            {'id': [1]},
            geometry=[box(117.50, 0.50, 117.60, 0.60)],
            crs='EPSG:4326',
        ).to_file(aoi_path, driver='GeoJSON')

        gmw_path = tmp / 'gmw.geojson'
        gpd.GeoDataFrame(
            {'id': [1]},
            geometry=[box(117.52, 0.53, 117.57, 0.58)],
            crs='EPSG:4326',
        ).to_file(gmw_path, driver='GeoJSON')

        return rgb_tif, ext_tif, cand_tif, aoi_path, gmw_path

    def test_read_true_color_and_all_builders_headless(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rgb_tif, ext_tif, cand_tif, aoi_path, gmw_path = self._create_synthetic_assets(tmp)

            rgba, bounds = read_true_color_wgs84(rgb_tif, rgb_bands=(1, 2, 3))
            self.assertEqual(rgba.shape, (10, 10, 4))
            self.assertEqual(len(bounds), 4)

            # Patch add_basemap so unit tests stay 100% offline and deterministic
            with patch('src.map_figures.add_basemap') as mock_bm:
                out_mz = tmp / 'multizoom.png'
                build_multizoom_map(
                    [
                        dict(
                            label='a',
                            title='Sangatta',
                            vector_path=aoi_path,
                            raster_path=rgb_tif,
                            rgb_bands=(1, 2, 3),
                            zoom_half_span_deg=(2.0, 0.15),
                        )
                    ],
                    output_path=str(out_mz),
                    dpi=72,
                    show=False,
                )
                self.assertTrue(out_mz.exists())
                self.assertGreater(out_mz.stat().st_size, 1000)

                out_sz = tmp / 'singlezoom.png'
                build_singlezoom_map(
                    [
                        dict(label='a', type='raster', path=rgb_tif, rgb_bands=(1, 2, 3)),
                        dict(label='b', type='vector', path=gmw_path, legend_label='GMW'),
                        dict(
                            label='c',
                            type='raster_vector',
                            raster_path=rgb_tif,
                            vector_path=gmw_path,
                            rgb_bands=(1, 2, 3),
                            legend_label='Extent',
                        ),
                        dict(label='d', type='extent_raster', path=ext_tif, legend_label='Pred'),
                    ],
                    n_cols=2,
                    output_path=str(out_sz),
                    dpi=72,
                    show=False,
                )
                self.assertTrue(out_sz.exists())
                self.assertGreater(out_sz.stat().st_size, 1000)

                out_ag = tmp / 'agreement.png'
                build_agreement_panel(
                    [
                        dict(
                            label='a',
                            title='Sangatta (Train)',
                            extent_path=ext_tif,
                            gmw_path=gmw_path,
                            candidate_path=cand_tif,
                            subtitle='Kappa=0.60, F1=0.67',
                        )
                    ],
                    n_cols=1,
                    output_path=str(out_ag),
                    dpi=72,
                    show=False,
                )
                self.assertTrue(out_ag.exists())
                self.assertGreater(out_ag.stat().st_size, 1000)
                self.assertGreaterEqual(mock_bm.call_count, 7)

            # World overview map (offline synthetic world polygon + close-site grouping)
            out_world = tmp / 'world.png'
            world_gdf = gpd.GeoDataFrame(
                {'name': ['TestLand']},
                geometry=[box(-100, -40, 140, 60)],
                crs='EPSG:4326',
            )
            build_world_overview_map(
                [
                    dict(label='a', lon=117.63, lat=0.54, label_offset=(6.0, 2.0)),
                    dict(label='d', lon=-88.36, lat=18.55, label_offset=(0.0, 6.0)),
                    dict(label='e', lon=-88.39, lat=18.40),
                ],
                output_path=str(out_world),
                world_gdf=world_gdf,
                dpi=72,
                show=False,
            )
            self.assertTrue(out_world.exists())
            self.assertGreater(out_world.stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
