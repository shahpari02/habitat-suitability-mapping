# config.py
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Top-level directories
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Data subdirectories
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
BACKGROUND_DIR = DATA_DIR / "background"
FIGS_DIR = PROJECT_ROOT / "figures"

# Important files / folders
GBIF_PATH = RAW_DIR / "gbif.csv"
CLIMATE_PATH = RAW_DIR / "climate"
ELEVATION_PATH = RAW_DIR / "elevation_tiles"
SD_BOUNDARY_PATH = RAW_DIR / "San_Diego_County_Boundary"
LANDCOVER_RAW_DIR = RAW_DIR / "landcover"
LANDCOVER_PROCESSED_DIR = PROCESSED_DIR / "landcover"
SOIL_PATH = RAW_DIR / "soil"
MERGED_DEM_PATH = PROCESSED_DIR / "merged_dem.tif"
NLCD_CLIPPED = PROCESSED_DIR / "nlcd_clipped_sd.tif"


# Ensure directories exist
for d in (RAW_DIR, PROCESSED_DIR, BACKGROUND_DIR, FIGS_DIR):
    d.mkdir(parents=True, exist_ok=True)