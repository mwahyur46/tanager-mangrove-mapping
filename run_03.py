"""
Standalone local runner equivalent of notebooks/03_transferability.ipynb.

Runs zero-shot transfer of the Sangatta-trained XGBoost model across all
configured transfer sites, builds the multi-site accuracy comparison table,
and optionally saves the multi-site extent figure.

Examples
--------
    python run_03.py
    python run_03.py --sites australia elsalvador --no-plot
    python run_03.py --model outputs/models/xgb_tuned_sangatta_20250302_030003_92_4001.joblib
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import rasterio

from src.config import (
    ALL_SITE_LABELS,
    DEFAULT_GMW_VERSION,
    GMW_VERSION_DIRS,
    ProjectPaths,
    TRAIN_SCENE_ID,
    TRAIN_SITE,
    TRANSFER_SITES,
)
from src.spatial_viz import add_basemap, format_map_axes, reproject_raster_to_4326
from src.transferability import run_all_transfer_sites


METRIC_COLS = ['kappa', 'precision', 'recall', 'f1', 'iou']


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run zero-shot mangrove extent transferability pipeline.'
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=None,
        help='Optional repository root override (default: auto-detected).',
    )
    parser.add_argument(
        '--model',
        type=Path,
        default=None,
        help='Path to trained .joblib model (default: Sangatta XGBoost Tuned).',
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='XGBoost',
        help='Model key used in output filenames and tables (default: XGBoost).',
    )
    parser.add_argument(
        '--sites',
        nargs='+',
        choices=list(TRANSFER_SITES.keys()),
        default=None,
        help='Subset of transfer site keys to run (default: all transfer sites).',
    )
    parser.add_argument(
        '--gmw-version',
        type=str,
        choices=list(GMW_VERSION_DIRS.keys()),
        default=DEFAULT_GMW_VERSION,
        help=f'GMW validation reference version (default: {DEFAULT_GMW_VERSION}).',
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip rendering and saving the multi-site extent panel.',
    )
    return parser.parse_args(argv)


def build_accuracy_comparison(
    paths: ProjectPaths,
    summary_df: pd.DataFrame,
    model_key: str,
    gmw_version: str = DEFAULT_GMW_VERSION,
) -> pd.DataFrame:
    """Combine Sangatta training baseline with transfer site metrics."""
    rows = []

    gmw_tag = gmw_version.replace('.', '_')
    versioned_eval = paths.outputs_results / f'gmw_{gmw_tag}_eval_{TRAIN_SITE}_{TRAIN_SCENE_ID}.csv'
    comp_path = paths.outputs_results / f'model_comparison_{TRAIN_SITE}_{TRAIN_SCENE_ID}.csv'
    eval_path = paths.gmw_eval_path(TRAIN_SITE, TRAIN_SCENE_ID)
    if versioned_eval.exists():
        baseline_path = versioned_eval
    elif comp_path.exists():
        baseline_path = comp_path
    else:
        baseline_path = eval_path

    if baseline_path.exists():
        df_s = pd.read_csv(baseline_path)
        col_map = {c.lower(): c for c in df_s.columns}
        row = {'site': 'Sangatta (train)', 'model': model_key}
        for col in METRIC_COLS:
            src_col = col_map.get(col)
            if src_col is None and col == 'f1':
                src_col = col_map.get('f1_mangrove')
            row[col] = df_s[src_col].values[0] if src_col else None
        rows.append(row)

    for _, r in summary_df.iterrows():
        row = {'site': r['site'], 'model': model_key}
        for col in METRIC_COLS:
            row[col] = r.get(col, None)
        rows.append(row)

    acc_df = pd.DataFrame(rows)
    pivot = acc_df.pivot_table(
        index='site',
        columns='model',
        values=METRIC_COLS,
        aggfunc='first',
    )
    pivot.columns = [f'{metric}_{model}' for metric, model in pivot.columns]
    pivot = pivot.reset_index()

    ordered_cols = ['site'] + [
        f'{col}_{model_key}' for col in METRIC_COLS
        if f'{col}_{model_key}' in pivot.columns
    ]
    pivot = pivot[ordered_cols]

    for col in pivot.columns[1:]:
        pivot[col] = pivot[col].apply(lambda x: f'{x:.4f}' if pd.notna(x) else '-')

    return pivot


def plot_multi_site_extent(
    paths: ProjectPaths,
    sites: dict,
    model_name: str,
    has_reip: bool,
) -> Path:
    """Plot predicted mangrove extent maps across Sangatta and transfer sites."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import numpy as np

    cmap_mangrove = ListedColormap(['#2ca02c'])
    cmap_mangrove.set_bad(alpha=0)

    all_sites = [(TRAIN_SITE, TRAIN_SCENE_ID)] + list(sites.items())
    n_sites = len(all_sites)
    fig, axes = plt.subplots(1, n_sites, figsize=(5 * n_sites, 6))
    if n_sites == 1:
        axes = [axes]

    for ax, (site, scene_id) in zip(axes, all_sites):
        extent_path = paths.extent_path(site, scene_id)
        if not extent_path.exists():
            ax.text(
                0.5, 0.5, f'{site}\nnot found',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            continue

        with rasterio.open(extent_path) as src:
            n_px = int((src.read(1) == 1).sum())
            img, ext = reproject_raster_to_4326(src)

        mangrove_masked = np.ma.masked_where(img != 1, img)
        ax.imshow(
            mangrove_masked,
            extent=ext,
            origin='upper',
            cmap=cmap_mangrove,
            interpolation='none',
            zorder=2,
        )
        ax.set_aspect('equal')
        add_basemap(ax, root=paths.root)
        ax.set_title(f'{ALL_SITE_LABELS[site]}\n({n_px:,} px)')
        format_map_axes(ax, fontsize=9)

    feat_label = '8 indices + REIP' if has_reip else '8 indices'
    plt.suptitle(
        f'Mangrove Extent -- All Sites ({model_name} trained on Sangatta, {feat_label})',
        y=1.02,
    )
    plt.tight_layout()
    out_path = paths.outputs_figures / 'transferability_extent_maps.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.root)
    paths.ensure_output_dirs()

    model_path = (
        args.model
        if args.model is not None
        else paths.outputs_models / f'xgb_tuned_{TRAIN_SITE}_{TRAIN_SCENE_ID}.joblib'
    )
    if not model_path.exists():
        raise FileNotFoundError(f'Trained model not found: {model_path}')

    selected_sites = (
        {s: TRANSFER_SITES[s] for s in args.sites}
        if args.sites
        else TRANSFER_SITES
    )

    gmw_dir = paths.gmw_dir(args.gmw_version)
    ref_label = f'GMW {args.gmw_version}'

    print(f'ROOT           : {paths.root}')
    print(f'Training site  : {TRAIN_SITE} ({TRAIN_SCENE_ID})')
    print(f'Transfer sites : {list(selected_sites.keys())}')
    print(f'Model          : {model_path.name}')
    print(f'Reference      : {ref_label} ({gmw_dir})')
    print('Features       : 9 (8 spectral indices + REIP when reip_*.tif exists)')

    t0 = time.time()
    summary_df = run_all_transfer_sites(
        processed_dir=str(paths.data_processed),
        model_path=str(model_path),
        results_dir=str(paths.outputs_results),
        gmw_dir=str(gmw_dir),
        sites=selected_sites,
        model_name=args.model_name,
        reference_name=ref_label,
    )
    summary_df['model'] = args.model_name
    elapsed = time.time() - t0
    print(f'\n  Duration : {elapsed / 60:.1f} min ({elapsed:.0f} s)')

    summary_file = f'transferability_summary_{args.model_name.lower().replace(" ", "_")}.csv'
    summary_df.to_csv(paths.outputs_results / summary_file, index=False)
    print(f'  Saved    : {summary_file}')

    pivot = build_accuracy_comparison(paths, summary_df, args.model_name, gmw_version=args.gmw_version)
    print(f'\n  Transferability accuracy -- {args.model_name} per site:')
    print(pivot.to_string(index=False))
    pivot.to_csv(paths.outputs_results / 'transferability_accuracy_comparison.csv', index=False)
    print('\n  Saved    : transferability_accuracy_comparison.csv')

    if not args.no_plot:
        has_reip = bool(summary_df['has_reip'].all()) if 'has_reip' in summary_df.columns and not summary_df.empty else False
        fig_path = plot_multi_site_extent(paths, selected_sites, args.model_name, has_reip)
        print(f'  Saved    : {fig_path.name}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
