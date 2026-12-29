"""
Centralized configuration, site registries, and environment-aware paths.

Provides a single source of truth for study-site scene IDs, pipeline
constants, and local/Colab directory layout across notebooks, CLI
scripts, and src modules.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Optional, Union


# =============================================================================
# Pipeline Constants (locked scientific defaults)
# =============================================================================

RANDOM_STATE: int = 42
MAX_BUFFER_M: float = 500.0
FORCE_OTSU_INDICES: tuple = ('MVI',)
REIP_WINDOW: tuple = (670.0, 760.0)
PIXEL_AREA_HA: float = 0.09  # 30 m x 30 m = 900 m^2 = 0.09 ha

GMW_VERSION_DIRS: dict = {
    'v3'  : 'gmw_v3',
    'v4.1': 'gmwv_4_1',
}
DEFAULT_GMW_VERSION: str = 'v4.1'

COLAB_DEFAULT_ROOT = Path(
    '/content/drive/MyDrive/PROJECT/Planet Tanager Competition 2026'
    '/tanager-mangrove-mapping'
)


# =============================================================================
# Study Site Registries
# =============================================================================

TRAIN_SITE: str = 'sangatta'
TRAIN_SCENE_ID: str = '20250302_030003_92_4001'

TRANSFER_SITES: dict = {
    'gujarat'    : '20250311_061550_53_4001',
    'elsalvador' : '20250223_165546_32_4001',
    'belize'     : '20250824_171853_67_4001',
    'belize2'    : '20250824_171857_84_4001',
    'australia'  : '20250608_014315_58_4001',
}

SCENES: dict = {
    TRAIN_SITE: TRAIN_SCENE_ID,
    **TRANSFER_SITES,
}

SITE_LABELS: dict = {
    'gujarat'    : 'Gujarat, India',
    'elsalvador' : 'El Salvador',
    'belize'     : 'Belize 1',
    'belize2'    : 'Belize 2',
    'australia'  : 'Australia',
}

ALL_SITE_LABELS: dict = {
    TRAIN_SITE: 'Sangatta (Train)',
    **SITE_LABELS,
}


# =============================================================================
# Project Root and Path Layout
# =============================================================================

def get_project_root(root: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolve the repository root directory automatically.

    Resolution priority:
      1. Explicit ``root`` argument if provided.
      2. ``TANAGER_ROOT`` environment variable if set.
      3. Standard Google Colab Drive path if running in Colab and mounted.
      4. Parent of the ``src/`` directory containing this module (local default).
    """
    if root is not None:
        return Path(root).expanduser().resolve()

    env_root = os.environ.get('TANAGER_ROOT')
    if env_root:
        return Path(env_root).expanduser().resolve()

    if 'COLAB_RELEASE_TAG' in os.environ and COLAB_DEFAULT_ROOT.exists():
        return COLAB_DEFAULT_ROOT

    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectPaths:
    """Standardized directory layout for data and outputs."""

    root: Path
    config_dir: Path
    config_file: Path
    data_raw: Path
    data_processed: Path
    data_processed_s2eq: Path
    data_gmw: Path
    data_gmw_v4: Path
    data_aoi: Path
    data_srf: Path
    data_dem_gem15: Path
    outputs_models: Path
    outputs_results: Path
    outputs_figures: Path
    outputs_vector: Path

    @classmethod
    def from_root(cls, root: Optional[Union[str, Path]] = None) -> 'ProjectPaths':
        base = get_project_root(root)
        return cls(
            root=base,
            config_dir=base / 'config',
            config_file=base / 'config' / 'config.json',
            data_raw=base / 'data' / 'raw',
            data_processed=base / 'data' / 'processed',
            data_processed_s2eq=base / 'data' / 'processed_s2eq',
            data_gmw=base / 'data' / 'gmw_v3',
            data_gmw_v4=base / 'data' / 'gmwv_4_1',
            data_aoi=base / 'data' / 'aoi',
            data_srf=base / 'data' / 'sentinel2_srf',
            data_dem_gem15=base / 'data' / 'dem_gem15',
            outputs_models=base / 'outputs' / 'models',
            outputs_results=base / 'outputs' / 'results',
            outputs_figures=base / 'outputs' / 'figures',
            outputs_vector=base / 'outputs' / 'vector',
        )

    def ensure_output_dirs(self) -> None:
        """Create output directories if they do not yet exist."""
        for directory in (
            self.outputs_models,
            self.outputs_results,
            self.outputs_figures,
            self.outputs_vector,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def h5_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_raw / f'{site}_{sid}_ortho_sr_hdf5.h5'

    def bands_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed / f'{site}_{sid}_bands.tif'

    def reip_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed / f'reip_{site}_{sid}.tif'

    def candidate_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed / f'candidate_{site}_{sid}.tif'

    def extent_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed / f'extent_mangrove_{site}_{sid}.tif'

    def thresholds_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.outputs_results / f'thresholds_{site}_{sid}.json'

    def gmw_dir(self, version: str = DEFAULT_GMW_VERSION) -> Path:
        if version not in GMW_VERSION_DIRS:
            raise ValueError(
                f"Unknown GMW version '{version}'. Expected one of {list(GMW_VERSION_DIRS)}."
            )
        return self.root / 'data' / GMW_VERSION_DIRS[version]

    def gmw_path(
        self,
        site: str,
        scene_id: Optional[str] = None,
        version: str = DEFAULT_GMW_VERSION,
    ) -> Path:
        sid = scene_id or SCENES[site]
        return self.gmw_dir(version) / f'gmw_{site}_{sid}.geojson'

    def gmw_eval_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.outputs_results / f'gmw_eval_{site}_{sid}.csv'

    def aoi_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        direct = self.data_aoi / f'aoi_{site}_{sid}.geojson'
        if direct.exists():
            return direct
        matches = sorted(self.data_aoi.glob(f'aoi_*_{sid}.geojson'))
        return matches[0] if matches else direct

    def scene_footprint_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        """Return raw Tanager-1 scene extent shapefile in data/raw/shp_scene_tanager/."""
        sid = scene_id or SCENES[site]
        shp_dir = self.data_raw / 'shp_scene_tanager'
        direct = shp_dir / f'{site}_{sid}.shp'
        if direct.exists():
            return direct
        matches = sorted(shp_dir.glob(f'*_{sid}.shp'))
        if matches:
            return matches[0]
        return self.aoi_path(site, sid)

    def vector_extent_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.outputs_vector / f'mangrove_extent_{site}_{sid}.gpkg'

    def s2eq_extent_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed_s2eq / f'extent_mangrove_s2eq_{site}_{sid}.tif'

    def s2eq_candidate_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_processed_s2eq / f'candidate_s2eq_{site}_{sid}.tif'

    def gem15_dtm_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_dem_gem15 / f'gem15_{site}_{sid}_dtm.tif'

    def gem15_dsm_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_dem_gem15 / f'gem15_{site}_{sid}_dsm.tif'

    def glo30_dem_path(self, site: str, scene_id: Optional[str] = None) -> Path:
        sid = scene_id or SCENES[site]
        return self.data_dem_gem15 / f'glo30_{site}_{sid}_dem.tif'


# =============================================================================
# Local Configuration & Credentials (config/config.json)
# =============================================================================

_PLACEHOLDER_TOKENS = {
    '',
    'YOUR_MAPBOX_PUBLIC_TOKEN',
    'YOUR_MAPBOX_TOKEN',
}


def load_config(root: Optional[Union[str, Path]] = None) -> dict:
    """Load the project JSON config from ``config/config.json`` if present."""
    cfg_path = ProjectPaths.from_root(root).config_file
    if not cfg_path.exists():
        return {}
    try:
        with open(cfg_path, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f'  [WARNING] Failed to read {cfg_path}: {exc}')
        return {}


def load_mapbox_token(root: Optional[Union[str, Path]] = None) -> str:
    """
    Resolve the Mapbox public access token.

    Resolution priority:
      1. ``config/config.json`` key ``"mapbox_token"`` (primary).
      2. ``MAPBOX_TOKEN`` environment variable.
      3. Google Colab Secrets (``MAPBOX_TOKEN``), when running in Colab.
    """
    token = str(load_config(root).get('mapbox_token', '')).strip()
    if token not in _PLACEHOLDER_TOKENS:
        return token

    env_token = os.environ.get('MAPBOX_TOKEN', '').strip()
    if env_token not in _PLACEHOLDER_TOKENS:
        return env_token

    if 'COLAB_RELEASE_TAG' in os.environ:
        try:
            from google.colab import userdata
            colab_token = str(userdata.get('MAPBOX_TOKEN') or '').strip()
            if colab_token not in _PLACEHOLDER_TOKENS:
                return colab_token
        except Exception:
            pass

    return ''
