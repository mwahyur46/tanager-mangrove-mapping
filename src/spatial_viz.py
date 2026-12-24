"""
Spatial Visualization Helpers

On-the-fly raster reprojection to EPSG:4326, RGB composite generation
with percentile contrast stretching, standardized geographic map-axes
formatting, and Mapbox basemap overlay - shared across all visualization
cells in the competition and journal notebooks to ensure a consistent
look across all map panels.
"""

import os
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import matplotlib.ticker as mticker

from src.config import load_mapbox_token

# Prefer rasterio's bundled proj_data when present (wheel installs on Windows/Linux)
# so GDAL/rasterio inside contextily never picks up an older conda/OSGeo4W proj.db.
_RASTERIO_PROJ_DIR = Path(rasterio.__file__).resolve().parent / 'proj_data'
if _RASTERIO_PROJ_DIR.is_dir():
    os.environ['PROJ_LIB'] = str(_RASTERIO_PROJ_DIR)
    os.environ['PROJ_DATA'] = str(_RASTERIO_PROJ_DIR)

DST_CRS = 'EPSG:4326'
DEFAULT_MAPBOX_STYLE = 'light-v11'


def reproject_raster_to_4326(src, band=1):
    """
    Reprojects a single-band raster to EPSG:4326 on-the-fly.

    Parameters
    ----------
    src  : open rasterio dataset
    band : int
        Band index to read (1-based, default 1).

    Returns
    -------
    tuple of (img_data, extent)
        img_data is a float32 2-D array; extent is
        [left, right, bottom, top] in geographic degrees.
    """
    from rasterio.crs import CRS as RasterioCRS
    import pyproj
    with rasterio.Env():
        # Bypass rasterio's PROJ DB lookup entirely by using pyproj
        _pyproj_4326 = pyproj.CRS.from_epsg(4326)
        dst_crs_obj = RasterioCRS.from_wkt(_pyproj_4326.to_wkt())
        
    if src.crs and src.crs.to_string() != DST_CRS and src.crs != dst_crs_obj:
        with rasterio.Env():
            transform, width, height = calculate_default_transform(
                src.crs, dst_crs_obj, src.width, src.height, *src.bounds
            )
            img_data = np.empty((height, width), dtype=np.float32)
            reproject(
                source=rasterio.band(src, band),
                destination=img_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs_obj,
                resampling=Resampling.nearest,
            )
        left   = transform.c
        right  = transform.c + transform.a * width
        top    = transform.f
        bottom = transform.f + transform.e * height
    else:
        img_data = src.read(band).astype(np.float32)
        left, bottom, right, top = src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top

    return img_data, [left, right, bottom, top]


def reproject_array_to_4326(arr, crs, transform):
    """
    Reprojects an in-memory single-band numpy array to EPSG:4326 on-the-fly.
    Useful when the array is already in memory (not yet written to a GeoTIFF).

    Parameters
    ----------
    arr       : np.ndarray, shape (H, W)
    crs       : rasterio CRS or anything accepted by CRS.from_user_input()
        Source coordinate reference system.
    transform : affine.Affine
        Affine transform of the source array.

    Returns
    -------
    tuple of (img_data, extent)
        img_data is a float32 2-D array; extent is
        [left, right, bottom, top] in geographic degrees.
    """
    from rasterio.crs import CRS as RasterioCRS
    import pyproj

    with rasterio.Env():
        src_crs = crs if hasattr(crs, 'to_epsg') else RasterioCRS.from_user_input(crs)
        # Bypass rasterio's PROJ DB lookup entirely by using pyproj
        _pyproj_4326 = pyproj.CRS.from_epsg(4326)
        dst_crs_obj = RasterioCRS.from_wkt(_pyproj_4326.to_wkt())

    h, w    = arr.shape
    src_arr = arr.astype(np.float32)

    left   = transform.c
    top    = transform.f
    right  = transform.c + transform.a * w
    bottom = transform.f + transform.e * h   # e is negative for north-up

    if src_crs.to_string() == DST_CRS or src_crs == dst_crs_obj:
        return src_arr, [left, right, bottom, top]

    with rasterio.Env():
        dst_transform, dst_width, dst_height = calculate_default_transform(
            src_crs, dst_crs_obj, w, h,
            left=left, bottom=bottom, right=right, top=top,
        )
        dst_arr = np.empty((dst_height, dst_width), dtype=np.float32)
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs_obj,
            resampling=Resampling.nearest,
        )
    dst_left   = dst_transform.c
    dst_right  = dst_transform.c + dst_transform.a * dst_width
    dst_top    = dst_transform.f
    dst_bottom = dst_transform.f + dst_transform.e * dst_height

    return dst_arr, [dst_left, dst_right, dst_bottom, dst_top]


def reproject_rgb_composite_to_4326(src, bands):
    """
    Extracts a 3-band composite from a raster dataset, applies a 2-98%
    contrast stretch on valid pixels, reprojects on-the-fly to EPSG:4326,
    and returns an RGBA array plus extent.

    Parameters
    ----------
    src   : open rasterio dataset
    bands : list of 3 band identifiers - integers (1-based) or strings
        such as 'B8', 'B11', 'B4'.

    Returns
    -------
    tuple of (rgba_img, extent)
        rgba_img is (H, W, 4) float32 in [0, 1]; alpha=0 for nodata pixels.
        extent is [left, right, bottom, top] in geographic degrees.
    """
    import re

    # 1. Resolve band indices
    resolved_indices = []
    descriptions = [d.lower().strip() if d else '' for d in src.descriptions]

    for identifier in bands:
        idx_found = None
        if isinstance(identifier, int) and 1 <= identifier <= src.count:
            idx_found = identifier
        else:
            id_str = str(identifier).lower().strip()
            for i, desc in enumerate(descriptions, start=1):
                if id_str == desc or desc.endswith(id_str) or id_str in desc:
                    idx_found = i
                    break
            if idx_found is None:
                digits = re.findall(r'\d+', id_str)
                if digits:
                    val = int(digits[0])
                    for i, desc in enumerate(descriptions, start=1):
                        desc_digits = re.findall(r'\d+', desc)
                        if desc_digits and int(desc_digits[-1]) == val:
                            idx_found = i
                            break
                    if idx_found is None and 1 <= val <= src.count:
                        idx_found = val
        if idx_found is None:
            print(f'[WARNING] Could not resolve band identifier "{identifier}", falling back to band 1.')
            idx_found = 1
        resolved_indices.append(idx_found)

    # 2. Reproject or read each of the 3 bands
    from rasterio.crs import CRS as RasterioCRS
    import pyproj
    _pyproj_4326 = pyproj.CRS.from_epsg(4326)
    dst_crs_obj  = RasterioCRS.from_wkt(_pyproj_4326.to_wkt())

    rgb_layers = []

    if src.crs and src.crs.to_string() != DST_CRS and src.crs != dst_crs_obj:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs_obj, src.width, src.height, *src.bounds
        )
        for b_idx in resolved_indices:
            img_data = np.empty((height, width), dtype=np.float32)
            reproject(
                source=rasterio.band(src, b_idx),
                destination=img_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs_obj,
                resampling=Resampling.nearest,
            )
            rgb_layers.append(img_data)
        left   = transform.c
        right  = transform.c + transform.a * width
        top    = transform.f
        bottom = transform.f + transform.e * height
        extent = [left, right, bottom, top]
    else:
        for b_idx in resolved_indices:
            rgb_layers.append(src.read(b_idx).astype(np.float32))
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]

    # 3. 2-98 percentile contrast stretch per channel, with nodata masking
    nodata_val = src.nodata if src.nodata is not None else -9999
    h, w       = rgb_layers[0].shape
    rgba       = np.zeros((h, w, 4), dtype=np.float32)

    stacked           = np.stack(rgb_layers, axis=-1)
    pixel_is_nodata   = np.all(stacked == 0, axis=-1) | np.all(stacked == nodata_val, axis=-1)
    valid_mask        = (~np.any(np.isnan(stacked), axis=-1)
                         & ~np.any(np.isinf(stacked), axis=-1)
                         & ~pixel_is_nodata)

    for i, layer in enumerate(rgb_layers):
        if np.any(valid_mask):
            valid_pixels = layer[valid_mask]
            p2, p98 = np.percentile(valid_pixels, [2, 98])
            norm = np.clip((layer - p2) / (p98 - p2 + 1e-10), 0.0, 1.0) if p98 > p2 \
                   else np.clip(layer, 0.0, 1.0)
        else:
            norm = np.clip(layer, 0.0, 1.0)
        rgba[:, :, i] = norm * valid_mask

    rgba[:, :, 3] = valid_mask.astype(np.float32)
    return rgba, extent


def get_mapbox_provider(
    mapbox_token=None,
    style=DEFAULT_MAPBOX_STYLE,
    root=None,
):
    """
    Build a Mapbox Static Tiles provider for contextily.

    Parameters
    ----------
    mapbox_token : str or None
        Mapbox public access token. If None, loaded automatically from
        ``config/config.json`` via ``src.config.load_mapbox_token()``.
    style : str
        Mapbox style ID under the ``mapbox`` account (e.g. ``'light-v11'``,
        ``'satellite-v9'``, ``'satellite-streets-v12'``, ``'outdoors-v12'``).
        May also be passed as ``'username/style_id'``.
    root : str or Path or None
        Optional repository root override for locating ``config/config.json``.

    Returns
    -------
    xyzservices.TileProvider or dict or None
        Tile provider accepted by ``contextily.add_basemap()``, or None if no
        valid token is available.
    """
    token = (mapbox_token or '').strip() if mapbox_token else load_mapbox_token(root)
    if not token:
        return None

    style_path = style if '/' in style else f'mapbox/{style}'
    url = (
        f'https://api.mapbox.com/styles/v1/{style_path}'
        '/tiles/256/{z}/{x}/{y}@2x?access_token={accessToken}'
    )

    try:
        import xyzservices
        return xyzservices.TileProvider(
            name=f'Mapbox.{style}',
            url=url,
            accessToken=token,
            attribution='© Mapbox © OpenStreetMap',
            max_zoom=18,
        )
    except ImportError:
        return url.replace('{accessToken}', token)


def add_basemap(
    ax,
    mapbox_token=None,
    style=DEFAULT_MAPBOX_STYLE,
    zoom='auto',
    attribution=False,
    zorder=0,
    alpha=1.0,
    root=None,
):
    """Add a Mapbox basemap behind existing data layers.

    Call this AFTER ``ax.imshow()`` / ``ax.set_xlim()`` / ``ax.set_aspect()``
    so the axes extent and aspect ratio are locked before tiles are fetched.
    The original axis limits are preserved after fetching tiles.

    Parameters
    ----------
    ax           : matplotlib.axes.Axes
        A georeferenced axes in EPSG:4326.
    mapbox_token : str or None
        Mapbox public token. If omitted, automatically loaded from
        ``config/config.json`` (or ``MAPBOX_TOKEN`` env / Colab Secrets).
    style        : str
        Mapbox style ID (default ``'light-v11'``). Common options:
        ``'light-v11'``, ``'satellite-v9'``, ``'satellite-streets-v12'``,
        ``'outdoors-v12'``, ``'streets-v12'``.
    zoom         : int or 'auto'
        Tile zoom level passed to ``contextily.add_basemap()``.
    attribution  : bool or str
        Passed to ``contextily.add_basemap()`` (default False for clean panels).
    zorder       : int
        Matplotlib draw order (default 0; data layers should use zorder >= 2).
    alpha        : float
        Basemap opacity in [0, 1] (default 1.0).
    root         : str or Path or None
        Optional repository root override for locating ``config/config.json``.
    """
    try:
        import contextily as cx
    except ImportError:
        print('  [WARNING] contextily not installed - basemap skipped')
        return

    provider = get_mapbox_provider(mapbox_token=mapbox_token, style=style, root=root)
    if provider is None:
        print(
            '  [WARNING] Mapbox token not found in config/config.json '
            '(or MAPBOX_TOKEN env) - basemap skipped'
        )
        return

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    _old_lib  = os.environ.get('PROJ_LIB')
    _old_data = os.environ.get('PROJ_DATA')
    try:
        if _RASTERIO_PROJ_DIR.is_dir():
            os.environ['PROJ_LIB']  = str(_RASTERIO_PROJ_DIR)
            os.environ['PROJ_DATA'] = str(_RASTERIO_PROJ_DIR)

        with rasterio.Env():
            cx.add_basemap(
                ax,
                crs='EPSG:4326',
                source=provider,
                zoom=zoom,
                attribution=attribution,
                zorder=zorder,
                alpha=alpha,
            )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    except Exception as e:
        print(f'  [WARNING] Mapbox basemap failed: {e}')
    finally:
        if _old_lib is None:
            os.environ.pop('PROJ_LIB', None)
        else:
            os.environ['PROJ_LIB'] = _old_lib
        if _old_data is None:
            os.environ.pop('PROJ_DATA', None)
        else:
            os.environ['PROJ_DATA'] = _old_data


def format_map_axes(ax, fontsize=11, spine_color='black', spine_width=2):
    """
    Applies standard geographic formatting to a map axes:
    longitude/latitude labels, tick locators, degree formatters,
    rotated Y-axis labels, and optional spine styling.

    Parameters
    ----------
    ax          : matplotlib.axes.Axes
    fontsize    : int
        Font size for axis labels and tick labels (default 11).
    spine_color : str or None
        Color for all four spines. Pass None to skip spine styling.
    spine_width : float
        Line width for spines (default 2).

    Returns
    -------
    None
    """
    ax.set_xlabel('Longitude', fontsize=fontsize)
    ax.set_ylabel('Latitude', fontsize=fontsize)

    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f°'))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.3f°'))

    ax.yaxis.set_tick_params(rotation=90)

    if spine_color is not None:
        for spine in ax.spines.values():
            spine.set_edgecolor(spine_color)
            spine.set_linewidth(spine_width)


# =============================================================================
# Map Layout Helpers (shared by src/map_figures.py & notebooks)
# =============================================================================

def _stretch_channel(band: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """Percentile contrast stretch ignoring non-finite pixels."""
    valid = band[np.isfinite(band)]
    if valid.size == 0:
        return np.zeros_like(band, dtype=np.float32)
    lo, hi = np.nanpercentile(valid, [lo_pct, hi_pct])
    if hi <= lo:
        return np.clip(np.nan_to_num(band, nan=0.0), 0.0, 1.0).astype(np.float32)
    out = np.clip((band - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def read_true_color_wgs84(
    raster_path,
    rgb_bands=None,
    rgb_wavelengths=(660.0, 560.0, 480.0),
    lo_pct: float = 2.0,
    hi_pct: float = 98.0,
):
    """
    Read a Tanager HDF5 (.h5) or GeoTIFF (.tif) and return a contrast-stretched
    true-color RGBA array reprojected to EPSG:4326 with transparent nodata.

    For HDF5 files, reads only the 3 requested wavelengths (default R:660 nm,
    G:560 nm, B:480 nm) without loading the full 426-band cube into memory.

    Parameters
    ----------
    raster_path     : str or Path
        Path to a Tanager ``.h5`` scene or a multiband ``.tif`` raster.
    rgb_bands       : tuple of 3 ints (1-based) or None
        Band indices for (R, G, B) when reading a GeoTIFF (default ``(1, 2, 3)``).
        Ignored for HDF5 files unless ``rgb_wavelengths`` is None.
    rgb_wavelengths : tuple of 3 floats
        Target wavelengths in nm for (R, G, B) when reading Tanager HDF5.
    lo_pct, hi_pct  : float
        Percentile stretch bounds (default 2-98%).

    Returns
    -------
    tuple of (rgba, bounds)
        rgba   : np.ndarray, shape (H, W, 4), float32 in [0, 1] (alpha=0 for nodata)
        bounds : tuple (left, bottom, right, top) in WGS84 degrees
    """
    import re
    import pyproj
    from rasterio.crs import CRS as RasterioCRS

    raster_path = Path(raster_path)
    if not raster_path.exists():
        raise FileNotFoundError(f'Raster not found: {raster_path}')

    ext = raster_path.suffix.lower()
    if ext in ('.h5', '.hdf5'):
        import h5py
        from affine import Affine

        refl_key = 'HDFEOS/GRIDS/HYP/Data Fields/surface_reflectance'
        meta_key = 'HDFEOS INFORMATION/StructMetadata.0'

        with h5py.File(str(raster_path), 'r') as f:
            ref = f[refl_key]
            n_bands = ref.shape[0]
            wl = np.linspace(380.0, 2500.0, n_bands)
            if rgb_wavelengths is not None:
                band_idx = [int(np.argmin(np.abs(wl - w))) for w in rgb_wavelengths]
            else:
                band_idx = [b - 1 for b in (rgb_bands or (50, 30, 15))]
            raw_rgb = [ref[i].astype(np.float32) for i in band_idx]
            epsg = int(f['HDFEOS/GRIDS/HYP'].attrs['epsg_code'])
            meta = f[meta_key][()]
            if isinstance(meta, bytes):
                meta = meta.decode('utf-8', errors='replace')

        for arr in raw_rgb:
            arr[arr <= -9999.0] = np.nan

        ul = re.search(r'UpperLeftPointMtrs=\(([0-9.\-]+),([0-9.\-]+)\)', meta)
        lr = re.search(r'LowerRightMtrs=\(([0-9.\-]+),([0-9.\-]+)\)', meta)
        xdim = re.search(r'XDim=(\d+)', meta)
        ul_x, ul_y = float(ul.group(1)), float(ul.group(2))
        px_size = (float(lr.group(1)) - ul_x) / int(xdim.group(1))
        src_tf = Affine(px_size, 0.0, ul_x, 0.0, -px_size, ul_y)
        src_crs = RasterioCRS.from_wkt(pyproj.CRS.from_epsg(epsg).to_wkt())
        h, w = raw_rgb[0].shape
        left_s, top_s = src_tf.c, src_tf.f
        right_s, bottom_s = src_tf.c + src_tf.a * w, src_tf.f + src_tf.e * h
        src_nodata = np.nan
    else:
        with rasterio.open(str(raster_path)) as src:
            if src.crs is None:
                raise ValueError(f'{raster_path}: raster has no CRS defined.')
            src_crs = src.crs
            src_tf = src.transform
            src_nodata = src.nodata
            h, w = src.height, src.width
            left_s, bottom_s, right_s, top_s = (
                src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top
            )
            bands_1based = list(rgb_bands or (1, 2, 3))
            raw_rgb = []
            for b in bands_1based:
                arr = src.read(b).astype(np.float32)
                if src_nodata is not None:
                    arr[arr == src_nodata] = np.nan
                raw_rgb.append(arr)

    dst_crs_obj = RasterioCRS.from_wkt(pyproj.CRS.from_epsg(4326).to_wkt())

    if src_crs.to_string() != DST_CRS and src_crs != dst_crs_obj:
        with rasterio.Env():
            dst_tf, dst_w, dst_h = calculate_default_transform(
                src_crs, dst_crs_obj, w, h,
                left=left_s, bottom=bottom_s, right=right_s, top=top_s,
            )
            reproj_rgb = []
            for arr in raw_rgb:
                dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
                reproject(
                    source=arr,
                    destination=dst_arr,
                    src_transform=src_tf,
                    src_crs=src_crs,
                    src_nodata=np.nan,
                    dst_transform=dst_tf,
                    dst_crs=dst_crs_obj,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                reproj_rgb.append(dst_arr)
        left, bottom = dst_tf * (0, dst_h)
        right, top = dst_tf * (dst_w, 0)
        bounds = (left, bottom, right, top)
    else:
        reproj_rgb = raw_rgb
        bounds = (left_s, bottom_s, right_s, top_s)

    stacked = np.stack(reproj_rgb, axis=-1)
    mask_nodata = np.any(~np.isfinite(stacked), axis=-1) | np.all(stacked <= 0, axis=-1)
    masked = stacked.copy()
    masked[mask_nodata] = np.nan

    rgb = np.dstack([_stretch_channel(masked[..., i], lo_pct, hi_pct) for i in range(3)])
    alpha = np.where(mask_nodata, 0.0, 1.0).astype(np.float32)
    rgba = np.dstack([rgb, alpha])
    return rgba, bounds


def add_north_arrow(ax, xy=(0.93, 0.78), length=0.12, fontsize=9):
    """Draw a clean north arrow for the map layout in axes-fraction coordinates."""
    x, y = xy
    ax.annotate(
        '',
        xy=(x, y + length),
        xytext=(x, y),
        xycoords='axes fraction',
        arrowprops=dict(
            facecolor='black',
            edgecolor='black',
            width=2.5,
            headwidth=9,
            headlength=9,
        ),
        zorder=8,
    )
    ax.text(
        x, y + length + 0.02, 'N',
        transform=ax.transAxes,
        ha='center', va='bottom',
        fontsize=fontsize, fontweight='bold',
        zorder=8,
        bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=0.8),
    )


def _nice_round_km(value: float) -> float:
    """Round to nearest 1 / 2 / 5 x 10^n for clean scale-bar labels."""
    import math
    if value <= 0:
        return 1.0
    exp = math.floor(math.log10(value))
    frac = value / (10 ** exp)
    if frac < 1.5:
        nf = 1
    elif frac < 3.0:
        nf = 2
    elif frac < 7.0:
        nf = 5
    else:
        nf = 10
    return nf * (10 ** exp)


def add_scale_bar_km(ax, loc=(0.04, 0.045), bar_height_frac=0.015, fontsize=7):
    """
    Draw a geodesically accurate WGS84 scale bar (km) fitted to the axes
    extent and latitude, suitable for any zoom level from national to local.
    """
    import matplotlib.patches as mpatches
    from pyproj import Geod

    geod = Geod(ellps='WGS84')
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x0 = xlim[0] + (xlim[1] - xlim[0]) * loc[0]
    y0 = ylim[0] + (ylim[1] - ylim[0]) * loc[1]

    _, _, dist_m = geod.inv(xlim[0], y0, xlim[1], y0)
    target_km = _nice_round_km((dist_m / 1000.0) * 0.28)
    lon_end, _, _ = geod.fwd(x0, y0, 90.0, target_km * 1000.0)

    bar_w = lon_end - x0
    bar_h = (ylim[1] - ylim[0]) * bar_height_frac

    for i, color in enumerate(('black', 'white')):
        seg = mpatches.Rectangle(
            (x0 + i * bar_w / 2.0, y0), bar_w / 2.0, bar_h,
            facecolor=color, edgecolor='black', linewidth=0.6, zorder=8,
        )
        ax.add_patch(seg)

    lbl_bbox = dict(facecolor='white', alpha=0.70, edgecolor='none', pad=0.6)
    ax.text(x0, y0 + bar_h * 1.8, '0', ha='center', va='bottom',
            fontsize=fontsize, zorder=8, bbox=lbl_bbox)
    ax.text(x0 + bar_w, y0 + bar_h * 1.8, f'{target_km:g} km',
            ha='center', va='bottom', fontsize=fontsize, zorder=8, bbox=lbl_bbox)


def style_map_axes(ax, fontsize=7, fmt='%.3f', show_grid=True, spine_width=0.9):
    """Apply publication degree-grid styling with rotated Y-axis tick labels."""
    import matplotlib.pyplot as plt

    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune='both'))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune='both'))
    if show_grid:
        ax.grid(True, which='major', linestyle=':', linewidth=0.5,
                color='0.35', alpha=0.65, zorder=1)
    ax.tick_params(axis='both', labelsize=fontsize, top=False, right=False)
    plt.setp(ax.get_yticklabels(), rotation=90, va='center')
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(spine_width)
        spine.set_color('black')
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
