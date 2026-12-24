"""
Publication-grade map layout builders for journal manuscripts.

Built on shared map layout helpers in ``src/spatial_viz.py`` and environment-aware
paths/credentials in ``src/config.py`` (Mapbox basemap from ``config/config.json``).

Builders:
  - ``build_world_overview_map`` : Global study-site distribution map over
                                   Natural Earth country outlines
  - ``build_multizoom_map``      : N-row x M-col multi-zoom study area map
                                   (national -> regional -> Tanager true color + scene extent)
  - ``build_singlezoom_map``     : Multi-panel single-zoom grid supporting raster
                                   (HDF5 or GeoTIFF), vector (GeoJSON/GPKG/SHP),
                                   raster + vector overlay, or binary extent raster
  - ``build_agreement_panel``    : Multi-site Commission-Omission (TP / FP / FN)
                                   error map against GMW v4.1 or GMW v3
"""

import math
from pathlib import Path
from typing import Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from src.evaluation import build_agree_array, rasterize_gmw
from src.spatial_viz import (
    DEFAULT_MAPBOX_STYLE,
    add_basemap,
    add_north_arrow,
    add_scale_bar_km,
    read_true_color_wgs84,
    reproject_array_to_4326,
    reproject_raster_to_4326,
    style_map_axes,
)


def _pad_square_bounds(left, bottom, right, top, padding_ratio=1.15, half_span=None):
    """Return square (xmin, xmax, ymin, ymax) around the data center."""
    cx = (left + right) / 2.0
    cy = (bottom + top) / 2.0
    if half_span is None:
        half_span = max(right - left, top - bottom) / 2.0 * padding_ratio
        half_span = max(half_span, 1e-4)
    return cx - half_span, cx + half_span, cy - half_span, cy + half_span


# =============================================================================
# 0. Global Study Sites Overview Map (World View)
# =============================================================================

def _load_world_countries(resolution: str = '110m') -> gpd.GeoDataFrame:
    """Load Natural Earth admin_0_countries polygons in EPSG:4326."""
    from cartopy.io import shapereader
    shp_path = shapereader.natural_earth(
        resolution=resolution,
        category='cultural',
        name='admin_0_countries',
    )
    return gpd.read_file(shp_path).to_crs(epsg=4326)


def _site_centroid_wgs84(cfg: dict) -> tuple:
    """Resolve (lon, lat) centroid from explicit coords or vector footprint."""
    if 'lon' in cfg and 'lat' in cfg:
        return float(cfg['lon']), float(cfg['lat'])
    vec_path = cfg.get('vector_path')
    if not vec_path:
        raise ValueError(
            f"Site '{cfg.get('label')}' requires either (lon, lat) or vector_path."
        )
    gdf = gpd.read_file(vec_path).to_crs(epsg=4326)
    minx, miny, maxx, maxy = gdf.total_bounds
    return (minx + maxx) / 2.0, (miny + maxy) / 2.0


def build_world_overview_map(
    sites_config: list,
    output_path: Optional[str] = None,
    xlim: tuple = (-104.0, 159.0),
    ylim: tuple = (-59.0, 73.0),
    figsize: tuple = (15.0, 7.6),
    resolution: str = '110m',
    merge_distance_deg: float = 1.0,
    scale_bar_km: float = 2000.0,
    world_gdf: Optional[gpd.GeoDataFrame] = None,
    dpi: int = 300,
    show: bool = True,
):
    """
    Build a minimalist global study-site distribution map matching a clean
    black-and-white country outline layout with dashed graticules, crimson
    point markers, bold panel letters, and a bottom-center geodesic scale bar.

    Sites closer than ``merge_distance_deg`` (e.g. adjacent Belize strips) are
    grouped into a single marker with a combined label such as ``(d,e)``.

    Each entry in ``sites_config`` is a dict with keys:
      - ``label``        : panel letter, e.g. ``'a'``
      - ``vector_path``  : path to scene footprint / AOI vector (or provide ``lon``/``lat``)
      - ``label_offset`` : optional ``(dx_deg, dy_deg)`` offset for label placement
      - ``label_ha``     : optional horizontal alignment (default ``'center'``)
      - ``label_va``     : optional vertical alignment (default ``'center'``)
    """
    import matplotlib.patches as mpatches
    import matplotlib.patheffects as patheffects
    import matplotlib.ticker as mticker
    from pyproj import Geod

    if not sites_config:
        raise ValueError('sites_config must not be empty.')

    world = world_gdf if world_gdf is not None else _load_world_countries(resolution=resolution)

    # Resolve site coordinates and merge closely spaced sites into combined labels
    points = []
    for cfg in sites_config:
        lon, lat = _site_centroid_wgs84(cfg)
        points.append({
            'labels'      : [str(cfg['label'])],
            'lons'        : [lon],
            'lats'        : [lat],
            'label_offset': cfg.get('label_offset'),
            'label_ha'    : cfg.get('label_ha', 'center'),
            'label_va'    : cfg.get('label_va', 'center'),
        })

    grouped = []
    for pt in points:
        merged = False
        for grp in grouped:
            glon = float(np.mean(grp['lons']))
            glat = float(np.mean(grp['lats']))
            dist = math.hypot(pt['lons'][0] - glon, pt['lats'][0] - glat)
            if dist <= merge_distance_deg:
                grp['labels'].extend(pt['labels'])
                grp['lons'].extend(pt['lons'])
                grp['lats'].extend(pt['lats'])
                if grp['label_offset'] is None and pt['label_offset'] is not None:
                    grp['label_offset'] = pt['label_offset']
                merged = True
                break
        if not merged:
            grouped.append(pt)

    fig, ax = plt.subplots(figsize=figsize, facecolor='white')
    ax.set_facecolor('white')

    # Country outlines (clean white fill, crisp dark strokes)
    world.plot(
        ax=ax,
        facecolor='white',
        edgecolor='#222222',
        linewidth=0.75,
        zorder=2,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box')

    # Dashed graticule grid matching reference layout
    xticks = [v for v in (-100.0, -50.0, 0.0, 50.0, 100.0, 150.0) if xlim[0] <= v <= xlim[1]]
    yticks = [v for v in (-50.0, 0.0, 50.0) if ylim[0] <= v <= ylim[1]]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
    ax.grid(
        True,
        which='major',
        linestyle=(0, (5, 4)),
        linewidth=0.8,
        color='#b0b0b0',
        alpha=0.9,
        zorder=1,
    )
    ax.tick_params(axis='both', labelsize=9.5, colors='#444444', length=3, width=0.8)
    plt.setp(ax.get_yticklabels(), rotation=90, va='center')
    ax.set_xlabel('Longitude', fontsize=10.5, labelpad=8, color='#222222')
    ax.set_ylabel('Latitude', fontsize=10.5, labelpad=8, color='#222222')

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#666666')
        spine.set_linewidth(0.85)

    # Plot red circular markers and bold labels
    halo = [patheffects.withStroke(linewidth=2.8, foreground='white')]
    for grp in grouped:
        lon = float(np.mean(grp['lons']))
        lat = float(np.mean(grp['lats']))
        label_txt = f'({",".join(grp["labels"])})'

        ax.scatter(
            [lon], [lat],
            s=115,
            facecolor='#b71c1c',
            edgecolor='#6e0d0d',
            linewidth=0.8,
            zorder=5,
        )

        dx, dy = grp['label_offset'] if grp['label_offset'] is not None else (0.0, 6.0)
        ax.text(
            lon + dx,
            lat + dy,
            label_txt,
            fontsize=15,
            fontweight='bold',
            color='#111111',
            ha=grp['label_ha'],
            va=grp['label_va'],
            zorder=6,
            path_effects=halo,
        )

    # Bottom-center alternating black/white geodesic scale bar
    geod = Geod(ellps='WGS84')
    y_bar = ylim[0] + (ylim[1] - ylim[0]) * 0.045
    bar_h = (ylim[1] - ylim[0]) * 0.017
    x_center = (xlim[0] + xlim[1]) * 0.5 - 2.0
    # Compute geodesic width at the drawn latitude
    lon_end, _, _ = geod.fwd(0.0, y_bar, 90.0, scale_bar_km * 1000.0)
    bar_w = abs(lon_end)
    x0 = x_center - bar_w / 2.0

    for idx, fc in enumerate(('#000000', '#ffffff')):
        rect = mpatches.Rectangle(
            (x0 + idx * bar_w / 2.0, y_bar),
            bar_w / 2.0,
            bar_h,
            facecolor=fc,
            edgecolor='#000000',
            linewidth=1.1,
            zorder=7,
        )
        ax.add_patch(rect)

    half_km = int(round(scale_bar_km / 2.0))
    full_km = int(round(scale_bar_km))
    fmt_half = f'{half_km:,}'.replace(',', '.')
    fmt_full = f'{full_km:,}'.replace(',', '.')
    y_lbl = y_bar + bar_h + (ylim[1] - ylim[0]) * 0.015
    for x_pos, txt in (
        (x0, '0'),
        (x0 + bar_w / 2.0, fmt_half),
        (x0 + bar_w, f'{fmt_full} km'),
    ):
        ax.text(
            x_pos, y_lbl, txt,
            ha='center', va='bottom',
            fontsize=11, color='#111111',
            zorder=7,
            path_effects=halo,
        )

    plt.tight_layout()
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f'  Saved : {out}')

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# =============================================================================
# 1. Multi-Zoom Study Area Grid (N sites x M zoom levels)
# =============================================================================

def build_multizoom_map(
    config: list,
    output_path: Optional[str] = None,
    panel_size: float = 3.6,
    raster_visible_ratio: float = 0.03,
    mapbox_style: str = DEFAULT_MAPBOX_STYLE,
    mapbox_token: Optional[str] = None,
    dpi: int = 300,
    root=None,
    show: bool = True,
):
    """
    Build an N-row x M-column multi-zoom map grid over a Mapbox basemap.

    Each entry in ``config`` is a dict with keys:
      - ``label``              : row label, e.g. ``'a'`` or ``'a - Sangatta'``
      - ``vector_path``        : path to AOI / footprint GeoJSON/SHP/GPKG
      - ``raster_path``        : path to Tanager ``.h5`` or true-color ``.tif``
      - ``zoom_half_span_deg`` : sequence of half-spans in degrees per column
      - ``rgb_bands``          : optional 1-based (R, G, B) tuple for GeoTIFF
      - ``rgb_wavelengths``    : optional (R, G, B) nm tuple for HDF5
      - ``title``              : optional human-readable site name for row header
      - ``outline_color``      : optional AOI outline color (default ``'red'``)
    """
    n_rows = len(config)
    if n_rows == 0:
        raise ValueError('config must not be empty -- provide at least one site row.')

    n_cols = len(config[0]['zoom_half_span_deg'])
    for cfg in config:
        if len(cfg['zoom_half_span_deg']) != n_cols:
            raise ValueError(
                f"Row '{cfg['label']}' has {len(cfg['zoom_half_span_deg'])} "
                f'zoom levels, expected {n_cols}.'
            )

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_size * n_cols, panel_size * n_rows),
        squeeze=False,
    )

    for row_idx, cfg in enumerate(config):
        label = cfg['label']
        print(f'  [multizoom] Row ({label}) ...')
        gdf = gpd.read_file(cfg['vector_path']).to_crs(epsg=4326)
        rgba, (r_left, r_bottom, r_right, r_top) = read_true_color_wgs84(
            cfg['raster_path'],
            rgb_bands=cfg.get('rgb_bands'),
            rgb_wavelengths=cfg.get('rgb_wavelengths', (660.0, 560.0, 480.0)),
        )
        center_lon = (r_left + r_right) / 2.0
        center_lat = (r_bottom + r_top) / 2.0
        raster_w_deg = r_right - r_left
        outline_color = cfg.get('outline_color', 'red')

        for col_idx, half_span in enumerate(cfg['zoom_half_span_deg']):
            ax = axes[row_idx, col_idx]
            ax.set_xlim(center_lon - half_span, center_lon + half_span)
            ax.set_ylim(center_lat - half_span, center_lat + half_span)
            ax.set_aspect('equal', adjustable='box')
            ax.set_autoscale_on(False)

            add_basemap(
                ax,
                mapbox_token=mapbox_token,
                style=mapbox_style,
                zorder=0,
                root=root,
            )

            view_w_deg = 2.0 * half_span
            if raster_w_deg / view_w_deg < raster_visible_ratio:
                ax.plot(
                    center_lon, center_lat,
                    marker='o', color=outline_color,
                    markersize=6, markeredgecolor='black', zorder=4,
                )
            else:
                ax.imshow(
                    rgba,
                    extent=(r_left, r_right, r_bottom, r_top),
                    origin='upper',
                    zorder=2,
                )
                gdf.boundary.plot(
                    ax=ax,
                    edgecolor=outline_color,
                    linewidth=1.6,
                    zorder=3,
                    autolim=False,
                )

            ax.set_xlim(center_lon - half_span, center_lon + half_span)
            ax.set_ylim(center_lat - half_span, center_lat + half_span)

            add_north_arrow(ax)
            add_scale_bar_km(ax)
            style_map_axes(ax, fontsize=7)
            ax.set_xlabel('Longitude', fontsize=8)
            ax.set_ylabel('Latitude', fontsize=8)

            if col_idx == 0:
                row_tag = f'({label})'
                if cfg.get('title'):
                    row_tag = f'({label})\n{cfg["title"]}'
                ax.annotate(
                    row_tag,
                    xy=(-0.24, 0.5),
                    xycoords='axes fraction',
                    fontsize=10,
                    fontweight='bold',
                    ha='right',
                    va='center',
                )

    plt.tight_layout()
    for row in axes:
        for ax in row:
            ax.set_aspect('equal', adjustable='box')

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f'  Saved : {out}')

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# =============================================================================
# 2. Single-Zoom Multi-Site Panel Grid
# =============================================================================

def _prepare_singlezoom_payload(panel: dict):
    """Load data payload and WGS84 bounds for a single-zoom panel."""
    ptype = panel['type']

    if ptype == 'raster':
        rgba, bounds = read_true_color_wgs84(
            panel['path'],
            rgb_bands=panel.get('rgb_bands'),
            rgb_wavelengths=panel.get('rgb_wavelengths', (660.0, 560.0, 480.0)),
        )
        return bounds, {'rgba': rgba}

    if ptype == 'vector':
        gdf = gpd.read_file(panel['path']).to_crs(epsg=4326)
        if gdf.empty:
            raise ValueError(f"Vector layer is empty: {panel['path']}")
        minx, miny, maxx, maxy = gdf.total_bounds
        return (minx, miny, maxx, maxy), {'gdf': gdf}

    if ptype == 'raster_vector':
        rgba, bounds = read_true_color_wgs84(
            panel['raster_path'],
            rgb_bands=panel.get('rgb_bands'),
            rgb_wavelengths=panel.get('rgb_wavelengths', (660.0, 560.0, 480.0)),
        )
        vec_path = Path(panel['vector_path'])
        gdf = gpd.read_file(vec_path).to_crs(epsg=4326) if vec_path.exists() else None
        return bounds, {'rgba': rgba, 'gdf': gdf}

    if ptype == 'extent_raster':
        with rasterio.open(panel['path']) as src:
            img, ext = reproject_raster_to_4326(src)
        left, right, bottom, top = ext
        return (left, bottom, right, top), {'extent_img': img, 'extent_box': ext}

    raise ValueError(
        f"panel '{panel.get('label')}': unsupported type {ptype!r}. "
        "Expected 'raster', 'vector', 'raster_vector', or 'extent_raster'."
    )


def build_singlezoom_map(
    panels: list,
    n_cols: int = 3,
    output_path: Optional[str] = None,
    panel_size: float = 4.2,
    padding_ratio: float = 1.15,
    mapbox_style: str = DEFAULT_MAPBOX_STYLE,
    mapbox_token: Optional[str] = None,
    suptitle: Optional[str] = None,
    dpi: int = 300,
    center_last_row: bool = False,
    root=None,
    show: bool = True,
):
    """
    Build a multi-panel single-zoom map grid over a Mapbox basemap.

    Supported panel ``type`` values:
      - ``'raster'``        : true-color HDF5 or GeoTIFF (`path`)
      - ``'vector'``        : GeoJSON / GPKG / SHP (`path`)
      - ``'raster_vector'`` : true-color raster (`raster_path`) + vector overlay (`vector_path`)
      - ``'extent_raster'`` : binary mangrove extent GeoTIFF (`path`, value == 1 highlighted)
    """
    n_panels = len(panels)
    if n_panels == 0:
        raise ValueError('panels must not be empty -- provide at least one panel.')

    n_rows = math.ceil(n_panels / n_cols)
    fig = plt.figure(figsize=(panel_size * n_cols, panel_size * n_rows))
    gs = fig.add_gridspec(n_rows, n_cols * 2)

    axes_by_panel = []
    for i in range(n_panels):
        row = i // n_cols
        col_in_row = i % n_cols
        panels_in_row = min(n_cols, n_panels - row * n_cols)
        offset = (n_cols * 2 - panels_in_row * 2) // 2 if (center_last_row and panels_in_row < n_cols) else 0
        col_start = offset + col_in_row * 2
        axes_by_panel.append(fig.add_subplot(gs[row, col_start:col_start + 2]))

    for ax, panel in zip(axes_by_panel, panels):
        label = panel['label']
        ptype = panel['type']
        print(f'  [singlezoom] Panel ({label}, {ptype}) ...')

        bounds, payload = _prepare_singlezoom_payload(panel)
        xmin, xmax, ymin, ymax = _pad_square_bounds(
            *bounds,
            padding_ratio=padding_ratio,
            half_span=panel.get('zoom_half_span_deg'),
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal', adjustable='box')
        ax.set_autoscale_on(False)

        add_basemap(
            ax,
            mapbox_token=mapbox_token,
            style=mapbox_style,
            zorder=0,
            root=root,
        )

        legend_handles = []
        if ptype == 'raster':
            left, bottom, right, top = bounds
            ax.imshow(payload['rgba'], extent=(left, right, bottom, top), origin='upper', zorder=2)

        elif ptype == 'vector':
            fc = panel.get('vector_facecolor', '#2ca02c')
            ec = panel.get('vector_edgecolor', '#1b5e20')
            lw = panel.get('vector_linewidth', 0.8)
            al = panel.get('vector_alpha', 0.85)
            payload['gdf'].plot(
                ax=ax,
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                alpha=al,
                markersize=panel.get('vector_markersize', 25),
                zorder=3,
                autolim=False,
            )
            if panel.get('legend_label'):
                legend_handles.append(
                    Patch(facecolor=fc, edgecolor=ec, alpha=al, label=panel['legend_label'])
                )

        elif ptype == 'raster_vector':
            left, bottom, right, top = bounds
            ax.imshow(payload['rgba'], extent=(left, right, bottom, top), origin='upper', zorder=2)
            fc = panel.get('vector_facecolor', '#d7f702')
            ec = panel.get('vector_edgecolor', 'none')
            al = panel.get('vector_alpha', 0.80)
            if payload['gdf'] is not None and not payload['gdf'].empty:
                payload['gdf'].plot(
                    ax=ax,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=panel.get('vector_linewidth', 0.6),
                    alpha=al,
                    zorder=3,
                    autolim=False,
                )
            if panel.get('legend_label'):
                legend_handles.append(
                    Patch(facecolor=fc, edgecolor=ec, alpha=al, label=panel['legend_label'])
                )

        elif ptype == 'extent_raster':
            color = panel.get('extent_color', '#2ca02c')
            al = panel.get('extent_alpha', 0.90)
            cmap = ListedColormap([color])
            cmap.set_bad(alpha=0)
            masked = np.ma.masked_where(payload['extent_img'] != 1, payload['extent_img'])
            ax.imshow(
                masked,
                extent=payload['extent_box'],
                origin='upper',
                cmap=cmap,
                alpha=al,
                interpolation='none',
                zorder=2,
            )
            if panel.get('legend_label'):
                legend_handles.append(Patch(facecolor=color, alpha=al, label=panel['legend_label']))

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        add_north_arrow(ax)
        add_scale_bar_km(ax)
        style_map_axes(ax, fontsize=7)
        ax.set_xlabel('Longitude', fontsize=8)
        ax.set_ylabel('Latitude', fontsize=8)

        title_txt = f'({label}) {panel["title"]}' if panel.get('title') else f'({label})'
        ax.set_title(title_txt, fontsize=10, fontweight='bold', loc='center', pad=6)

        if legend_handles:
            ax.legend(
                handles=legend_handles,
                loc='lower right',
                fontsize=7,
                framealpha=0.85,
                edgecolor='#aaa',
            )

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.01)

    plt.tight_layout()
    for ax in axes_by_panel:
        ax.set_aspect('equal', adjustable='box')

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f'  Saved : {out}')

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# =============================================================================
# 3. Multi-Site Commission-Omission Agreement Panel (TP / FP / FN)
# =============================================================================

def build_agreement_panel(
    sites_config: list,
    output_path: Optional[str] = None,
    n_cols: int = 3,
    panel_size: float = 5.0,
    padding_ratio: float = 1.08,
    mapbox_style: str = DEFAULT_MAPBOX_STYLE,
    mapbox_token: Optional[str] = None,
    reference_name: str = 'GMW v4.1',
    suptitle: Optional[str] = None,
    dpi: int = 300,
    root=None,
    show: bool = True,
):
    """
    Build a multi-site Commission-Omission (TP / FP / FN) error map panel
    over a Mapbox basemap.

    Each entry in ``sites_config`` is a dict with keys:
      - ``label``          : panel letter, e.g. ``'a'``
      - ``title``          : site display name, e.g. ``'Sangatta (Train)'``
      - ``extent_path``    : path to predicted binary extent GeoTIFF
      - ``gmw_path``       : path to GMW v4.1 or v3 GeoJSON
      - ``candidate_path`` : optional path to coastal candidate mask GeoTIFF
      - ``subtitle``       : optional metric caption (e.g. ``'Kappa=0.60, F1=0.67'``)
    """
    n_panels = len(sites_config)
    if n_panels == 0:
        raise ValueError('sites_config must not be empty.')

    n_rows = math.ceil(n_panels / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_size * n_cols, panel_size * n_rows),
        squeeze=False,
    )
    axes_flat = axes.flatten()

    cmap_agree = ListedColormap(['#2ca02c', '#d62728', '#ff7f0e'])
    cmap_agree.set_bad(alpha=0)
    norm_agree = BoundaryNorm([1, 2, 3, 4], ncolors=3)

    for ax, cfg in zip(axes_flat, sites_config):
        title = cfg.get('title', cfg['label'])
        print(f'  [agreement] ({cfg["label"]}) {title} ...')

        ext_path = Path(cfg['extent_path'])
        gmw_path = Path(cfg['gmw_path'])
        cand_path = Path(cfg['candidate_path']) if cfg.get('candidate_path') else None

        with rasterio.open(str(ext_path)) as src:
            extent_map = src.read(1)
            ext_crs = src.crs
            ext_tf = src.transform

        eval_mask = None
        if cand_path is not None and cand_path.exists():
            with rasterio.open(str(cand_path)) as src:
                eval_mask = src.read(1).astype(bool)

        gmw_raster = rasterize_gmw(
            str(gmw_path),
            reference_shape=extent_map.shape,
            transform=ext_tf,
            crs=ext_crs,
            reference_name=reference_name,
        )
        agree = build_agree_array(extent_map, gmw_raster, eval_mask=eval_mask)

        agree_img, ext_box = reproject_array_to_4326(
            agree.astype(np.float32), ext_crs, ext_tf
        )
        agree_masked = np.ma.masked_where(agree_img == 0, agree_img)

        x0, x1, y0, y1 = ext_box
        xmin, xmax, ymin, ymax = _pad_square_bounds(
            x0, y0, x1, y1, padding_ratio=padding_ratio
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal', adjustable='box')
        ax.set_autoscale_on(False)

        add_basemap(
            ax,
            mapbox_token=mapbox_token,
            style=mapbox_style,
            zorder=0,
            root=root,
        )

        ax.imshow(
            agree_masked,
            cmap=cmap_agree,
            norm=norm_agree,
            extent=ext_box,
            origin='upper',
            interpolation='none',
            zorder=2,
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        add_north_arrow(ax)
        add_scale_bar_km(ax)
        style_map_axes(ax, fontsize=8)
        ax.set_xlabel('Longitude', fontsize=8)
        ax.set_ylabel('Latitude', fontsize=8)

        ax.legend(
            handles=[
                Patch(color='#2ca02c', label='TP (correct)'),
                Patch(color='#d62728', label='FP (commission)'),
                Patch(color='#ff7f0e', label='FN (omission)'),
            ],
            loc='lower right',
            fontsize=7,
            framealpha=0.85,
            edgecolor='#aaa',
        )

        header = f'({cfg["label"]}) {title}'
        if cfg.get('subtitle'):
            header = f'{header}\n{cfg["subtitle"]}'
        ax.set_title(header, fontsize=10, fontweight='bold', pad=6)

    for ax in axes_flat[n_panels:]:
        ax.axis('off')

    if suptitle is None:
        suptitle = (
            f'Commission-Omission Error Map vs {reference_name} -- All Sites\n'
            'green=TP   red=FP (commission)   orange=FN (omission)'
        )
    fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.01)

    plt.tight_layout()
    for ax in axes_flat[:n_panels]:
        ax.set_aspect('equal', adjustable='box')

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f'  Saved : {out}')

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
