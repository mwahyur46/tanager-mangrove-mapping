"""
Compute Global Mangrove Watch (GMW) mangrove extent area in hectares (ha)
for all configured Planet Tanager-1 study sites.

Calculates both:
  1. Vector polygon area (ha) in each site's local UTM CRS (and EPSG:6933
     World Cylindrical Equal Area as a projection cross-check).
  2. 30 m Tanager-1 rasterized grid area (ha, 0.09 ha/pixel) matching the
     evaluation protocol in src/evaluation.py:
       - Full 30 m rasterized grid (all GMW pixels in the scene grid)
       - Valid Tanager-1 footprint (excluding nodata pixels)
       - Inside the 500 m baseline coastal candidate mask (V0)

Examples
--------
    python scripts/compute_gmw_area.py
    python scripts/compute_gmw_area.py --version v3
    python scripts/compute_gmw_area.py --sites sangatta gujarat --no-save
"""

import argparse
import os
import sys
from pathlib import Path

# Prevent PROJ/GDAL database mismatch on Windows environments
try:
    import pyproj

    _proj_data = pyproj.datadir.get_data_dir()
    os.environ['PROJ_LIB'] = _proj_data
    os.environ['PROJ_DATA'] = _proj_data
except Exception:
    pass

_gdal_candidate = Path(sys.prefix) / 'Library' / 'share' / 'gdal'
if _gdal_candidate.exists():
    os.environ.setdefault('GDAL_DATA', str(_gdal_candidate))

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from src.config import (
    ALL_SITE_LABELS,
    DEFAULT_GMW_VERSION,
    GMW_VERSION_DIRS,
    PIXEL_AREA_HA,
    ProjectPaths,
    SCENES,
)


def compute_site_gmw_area(
    site: str,
    scene_id: str,
    paths: ProjectPaths,
    version: str = DEFAULT_GMW_VERSION,
) -> dict:
    """Compute vector and 30 m grid GMW mangrove extent areas (ha) for one site."""
    gmw_path = paths.gmw_path(site, scene_id, version=version)
    if not gmw_path.exists():
        raise FileNotFoundError(f'GMW file not found: {gmw_path}')

    gdf = gpd.read_file(gmw_path)
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()

    bands_path = paths.bands_path(site, scene_id)
    cand_path = paths.candidate_path(site, scene_id)

    # Determine local UTM CRS from Tanager-1 GeoTIFF if available, else estimate
    if bands_path.exists():
        with rasterio.open(bands_path) as src:
            target_crs = src.crs
            transform = src.transform
            shape = (src.height, src.width)
            valid_mask = np.isfinite(src.read(1))
    else:
        target_crs = gdf.estimate_utm_crs()
        transform = None
        shape = None
        valid_mask = None

    # 1. Vector polygon area (ha)
    gdf_utm = gdf.to_crs(target_crs)
    vec_utm_ha = float(gdf_utm.geometry.area.sum() / 10_000.0)

    gdf_ea = gdf.to_crs('EPSG:6933')
    vec_equal_area_ha = float(gdf_ea.geometry.area.sum() / 10_000.0)

    # Format compact CRS label (e.g. EPSG:32650)
    try:
        pyproj_crs = pyproj.CRS.from_user_input(target_crs)
        epsg = pyproj_crs.to_epsg()
        crs_label = f'EPSG:{epsg}' if epsg else pyproj_crs.name
    except Exception:
        crs_label = str(target_crs)

    row = {
        'site': site,
        'site_label': ALL_SITE_LABELS.get(site, site),
        'scene_id': scene_id,
        'gmw_version': version,
        'utm_crs': crs_label,
        'n_polygons': int(len(gdf)),
        'vector_utm_ha': round(vec_utm_ha, 2),
        'vector_epsg6933_ha': round(vec_equal_area_ha, 2),
        'grid30m_all_px': None,
        'grid30m_all_ha': None,
        'grid30m_valid_px': None,
        'grid30m_valid_ha': None,
        'cand500m_px': None,
        'cand500m_ha': None,
        'cand500m_cov_pct': None,
    }

    # 2. 30 m rasterized grid area (matching src/evaluation.py: all_touched=False)
    if shape is not None and transform is not None:
        shapes = ((geom, 1) for geom in gdf_utm.geometry)
        gmw_raster = rasterize(
            shapes=shapes,
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype='uint8',
            all_touched=False,
        )
        all_px = int((gmw_raster == 1).sum())
        valid_px = int(((gmw_raster == 1) & valid_mask).sum())

        row['grid30m_all_px'] = all_px
        row['grid30m_all_ha'] = round(all_px * PIXEL_AREA_HA, 2)
        row['grid30m_valid_px'] = valid_px
        row['grid30m_valid_ha'] = round(valid_px * PIXEL_AREA_HA, 2)

        if cand_path.exists():
            with rasterio.open(cand_path) as csrc:
                cand_mask = csrc.read(1) == 1
            in_cand_px = int(((gmw_raster == 1) & valid_mask & cand_mask).sum())
            cov_pct = (100.0 * in_cand_px / all_px) if all_px > 0 else 0.0
            row['cand500m_px'] = in_cand_px
            row['cand500m_ha'] = round(in_cand_px * PIXEL_AREA_HA, 2)
            row['cand500m_cov_pct'] = round(cov_pct, 1)

    return row


def compute_all_gmw_areas(
    paths: ProjectPaths,
    version: str = DEFAULT_GMW_VERSION,
    sites: list[str] | None = None,
) -> pd.DataFrame:
    """Compute GMW mangrove extent areas across selected or all study sites."""
    target_sites = sites or list(SCENES.keys())
    rows = [
        compute_site_gmw_area(site, SCENES[site], paths, version=version)
        for site in target_sites
    ]
    return pd.DataFrame(rows)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Calculate GMW mangrove extent area (ha) for Tanager-1 study sites.'
    )
    parser.add_argument(
        '--version',
        type=str,
        choices=list(GMW_VERSION_DIRS.keys()),
        default=DEFAULT_GMW_VERSION,
        help=f'GMW reference version (default: {DEFAULT_GMW_VERSION}).',
    )
    parser.add_argument(
        '--sites',
        nargs='+',
        choices=list(SCENES.keys()),
        default=None,
        help='Subset of site keys to calculate (default: all 6 study sites).',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Optional output CSV path (default: outputs/results/gmw_<version>_area_summary.csv).',
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Print table to terminal without saving CSV.',
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    paths = ProjectPaths.from_root()

    df = compute_all_gmw_areas(paths, version=args.version, sites=args.sites)

    # Build display summary with a Total row
    display_cols = [
        'site_label',
        'scene_id',
        'utm_crs',
        'vector_utm_ha',
        'vector_epsg6933_ha',
        'grid30m_all_ha',
        'grid30m_valid_ha',
        'cand500m_ha',
        'cand500m_cov_pct',
    ]
    display_df = df[display_cols].copy()

    total_row = {
        'site_label': 'TOTAL (All Sites)',
        'scene_id': '-',
        'utm_crs': '-',
        'vector_utm_ha': round(df['vector_utm_ha'].sum(), 2),
        'vector_epsg6933_ha': round(df['vector_epsg6933_ha'].sum(), 2),
        'grid30m_all_ha': round(df['grid30m_all_ha'].sum(), 2)
        if df['grid30m_all_ha'].notna().all()
        else None,
        'grid30m_valid_ha': round(df['grid30m_valid_ha'].sum(), 2)
        if df['grid30m_valid_ha'].notna().all()
        else None,
        'cand500m_ha': round(df['cand500m_ha'].sum(), 2)
        if df['cand500m_ha'].notna().all()
        else None,
        'cand500m_cov_pct': round(
            100.0 * df['cand500m_px'].sum() / df['grid30m_all_px'].sum(), 1
        )
        if df['cand500m_px'].notna().all() and df['grid30m_all_px'].sum() > 0
        else None,
    }
    display_df = pd.concat([display_df, pd.DataFrame([total_row])], ignore_index=True)

    print(f'\nGMW {args.version} Mangrove Extent Area Summary (hectares)')
    print('-' * 115)
    print(display_df.to_string(index=False))
    print('-' * 115)

    if not args.no_save:
        paths.ensure_output_dirs()
        ver_tag = args.version.replace('.', '_')
        out_path = args.output or (paths.outputs_results / f'gmw_{ver_tag}_area_summary.csv')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f'Saved CSV : {out_path}')


if __name__ == '__main__':
    main()
