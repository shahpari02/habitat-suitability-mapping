"""
Habitat Suitability Mapping – species enrichment pipeline (scaffold)

This file provides a clean, modular scaffold you can fill in. Each enrichment
step is implemented once and reused for both presence and background data.

Usage (examples):
    from enrich_species import prepare_species_data
    df = prepare_species_data("Ceanothus verrucosus", force=False)

Notes:
- Relies on config.py for project paths.
- Assumes a cleaned GBIF file exists at data/processed/gbif_clean.geojson.
- Background points are generated within the San Diego County boundary.
- Sampling helpers keep CRS handling simple and explicit.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sys
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.sample import sample_gen
from shapely import union_all, points, bounds, covers


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROCESSED_DIR,
    CLIMATE_PATH,
    SOIL_PATH,
    SD_BOUNDARY_PATH,
)

# Constants
CLEAN_GBIF_PATH = PROCESSED_DIR / "gbif_clean.geojson"
MERGED_DEM_PATH = PROCESSED_DIR / "merged_dem.tif"
SD_BOUNDARY_FILE = SD_BOUNDARY_PATH / "San_Diego_County_Boundary.shp"
PRISM_PPT_DIR = CLIMATE_PATH / "PRISM_ppt_30yr_normal_800mM4_annual_bil"
PRISM_TMEAN_DIR = CLIMATE_PATH / "PRISM_tmean_30yr_normal_800mM5_annual_bil"
SOIL_SHAPEFILE = SOIL_PATH / "spatial" / "soilmu_a_ca638.shp"
SOIL_METADATA = SOIL_PATH / "sd_soil_metadata.xml"
LANDCOVER_PATH = PROCESSED_DIR / "nlcd_clipped_sd.tif"
DEFAULT_POINT_CRS = "EPSG:4326"  # store vectors in EPSG:4326, but reproject vectors to match a raster’s CRS when extracting raster values (safer than reprojecting the raster)
NLCD_CLASSES = {
    11: "Open Water",
    12: "Perennial Ice/Snow",
    21: "Developed, Open Space",
    22: "Developed, Low Intensity",
    23: "Developed, Medium Intensity",
    24: "Developed, High Intensity",
    31: "Barren Land (Rock/Sand/Clay)",
    41: "Deciduous Forest",
    42: "Evergreen Forest",
    43: "Mixed Forest",
    52: "Shrub/Scrub",
    71: "Grassland/Herbaceous",
    81: "Pasture/Hay",
    82: "Cultivated Crops",
    90: "Woody Wetlands",
    95: "Emergent Herbaceous Wetlands",
}


# Load GBIF
gbif_clean = gpd.read_file(CLEAN_GBIF_PATH)

# Helper
def slugify(text: str) -> str:
    """Species slug.
    Example: "Pinus Torreyana" -> "pinus_torreyana".
    """
    return (
        text.strip().lower().replace(" ", "_").replace("/", "-").replace(".", "")
    )

# Container for a species name, its slug, and all related file paths
@dataclass
class Paths:
    species: str
    species_slug: str
    presence_file: Path
    background_file: Path
    combined_file: Path


def get_paths(species: str) -> Paths:
    '''
    Create Path objects for a given species by slugifying its name, creating a directory,
    and constructing paths for presence, background, and combined files
    
     Args:
        species (str): scientific name of the species.

    Returns:
        Paths: a Dataclass containing the species name, slug, and file paths.
    '''
    slug = slugify(species)
    sp_dir = PROCESSED_DIR / slug
    sp_dir.mkdir(parents=True, exist_ok=True)
    return Paths(
        species=species,
        species_slug=slug,
        presence_file=sp_dir / f"{slug}_presence.geojson",
        background_file=sp_dir / f"{slug}_background.geojson",
        combined_file=sp_dir / f"{slug}_presence_background.geojson",
    )


# Raster sampling helper
def _sample_raster_at_points(raster_path: Path, gdf_points: gpd.GeoDataFrame, out_col: str) -> gpd.GeoDataFrame:
    """Sample a raster at location points.
    Keeps original CRS of gdf_points; reprojects on-the-fly for sampling.
    """
    if not Path(raster_path).exists():
        raise FileNotFoundError(f"Raster not found: {raster_path}")

    with rasterio.open(raster_path) as src:
        # Project points to raster CRS for sampling
        pts = gdf_points.to_crs(src.crs)
        coords = [(geom.x, geom.y) for geom in pts.geometry]
        values = [val[0] if val is not None else np.nan for val in sample_gen(src, coords)]
    gdf_points[out_col] = values
    return gdf_points


# Enrichment functions
def add_elevation(gdf: gpd.GeoDataFrame, dem_path: Path = MERGED_DEM_PATH) -> gpd.GeoDataFrame:
    """Add elevation to points from merged DEM raster."""
    if not dem_path.exists():
        raise FileNotFoundError(
            f"DEM not found at {dem_path}."
        )
    return _sample_raster_at_points(dem_path, gdf, out_col="elev_m")


def add_climate(
    gdf: gpd.GeoDataFrame,
    climate_dir: Path = CLIMATE_PATH,
    colname: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Add climate data from the PRISM .bil raster to cleaned gbif gdf.
    """
    climate_dir = Path(climate_dir)
    if not climate_dir.exists():
        raise FileNotFoundError(f"Climate directory not found: {climate_dir}")
    raster = next(climate_dir.glob("*.bil"))

    col = colname if colname else raster.stem
    return _sample_raster_at_points(raster, gdf, out_col=col)


def join_soil_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    soil = gpd.read_file(SOIL_SHAPEFILE)[["MUKEY", "MUSYM", "geometry"]]
    pts = gdf.to_crs(soil.crs)
    joined = gpd.sjoin(pts, soil, how="left", predicate="within")
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    return joined.to_crs(gdf.crs)


def join_soil_metadata(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    meta = pd.read_xml(SOIL_METADATA)
    if "mukey" not in meta.columns:
        raise KeyError(f"'mukey' not found in {SOIL_METADATA}. Got: {list(meta.columns)}")

    meta["mukey"] = meta["mukey"].astype(str)
    if "MUKEY" not in gdf.columns:
        raise KeyError("Expected 'MUKEY' on the GeoDataFrame. Run join_soil_polygons() first.")
    gdf["MUKEY"] = gdf["MUKEY"].astype(str)

    meta = meta.drop_duplicates(subset=["mukey"])
    out = gdf.merge(meta, left_on="MUKEY", right_on="mukey", how="left")

    # Drop duplicate join key and lowercase musym from metadata
    out = out.drop(columns=["mukey", "musym"], errors="ignore")

    return out


def add_landcover(
    gdf: gpd.GeoDataFrame,
    landcover_path: Path = LANDCOVER_PATH,
    colname: str = "nlcd_2019",
) -> gpd.GeoDataFrame:
    """Sample the processed NLCD raster, add class code and text description."""
    if not landcover_path.exists():
        raise FileNotFoundError(f"Processed landcover raster not found: {landcover_path}")

    # Sample numeric code
    gdf = _sample_raster_at_points(landcover_path, gdf, out_col=colname)

    # Normalize to integer codes (nullable Int64 keeps NaN)
    codes = gdf[colname].round().astype("Int64")
    gdf[colname] = codes

    # Map to human-readable description
    gdf[f"{colname}_desc"] = codes.map(NLCD_CLASSES)

    return gdf


# Generate background points
def generate_background_points(
    n_points: int,
    seed: int = 42,
    boundary_path=SD_BOUNDARY_FILE,
    out_crs: str = "EPSG:4326",
    sample_crs: str = "EPSG:26911",
) -> gpd.GeoDataFrame:
    """Uniform random background points inside AOI polygons."""

    # Read AOI and project once to a sampling CRS
    aoi = gpd.read_file(boundary_path).to_crs(sample_crs)

    # Union polygons and get bbox
    poly = union_all(aoi.geometry.values)
    minx, miny, maxx, maxy = bounds(poly)

    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_points:
        k = max(1000, (n_points - len(pts)) * 2)
        xs = rng.uniform(minx, maxx, k)
        ys = rng.uniform(miny, maxy, k)
        cand = points(xs, ys)
        keep = cand[covers(poly, cand)]
        pts.extend(keep[: n_points - len(pts)])

    return gpd.GeoDataFrame(geometry=pts, crs=sample_crs).to_crs(out_crs)


# Presence / Background enrichment wrappers
def enrich_presence(species: str, force: bool = False, n_min: int = 20) -> gpd.GeoDataFrame:
    paths = get_paths(species)
    if paths.presence_file.exists() and not force:
        return gpd.read_file(paths.presence_file)

    if "species" not in gbif_clean.columns:
        raise KeyError("Expected a 'species' column in gbif_clean.geojson.")

    # Case-insensitive exact match on 'species'
    target = species.strip().casefold()
    base = gbif_clean[
        gbif_clean["species"].astype(str).str.strip().str.casefold() == target
    ]

    if base.empty:
        raise ValueError(f"No records for species: {species}")
    if len(base) < n_min:
        raise ValueError(f"Only {len(base)} records for '{species}' (min required: {n_min}).")

    # Ensure geometry exists
    if "geometry" not in base.columns:
        base = gpd.GeoDataFrame(
            base,
            geometry=gpd.points_from_xy(base["decimalLongitude"], base["decimalLatitude"]),
            crs=DEFAULT_POINT_CRS,
        )

    gdf = base.copy()
    gdf["type"] = "presence"

    # Enrichment
    gdf = add_elevation(gdf)
    gdf = add_climate(gdf, climate_dir=PRISM_PPT_DIR,   colname="ppt_mm_30yr")
    gdf = add_climate(gdf, climate_dir=PRISM_TMEAN_DIR, colname="tmean_c_30yr")
    gdf = add_landcover(gdf)
    gdf = join_soil_polygons(gdf)
    gdf = join_soil_metadata(gdf)

    gdf.to_file(paths.presence_file, driver="GeoJSON")
    return gdf



def enrich_background(
    species: str,
    n_points: int = 2000,
    force: bool = False,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    paths = get_paths(species)
    if paths.background_file.exists() and not force:
        return gpd.read_file(paths.background_file)

    # Base generation (no enrichment yet)
    base = generate_background_points(n_points=n_points, seed=seed)

    # Copy once at pipeline entry
    gdf = base.copy()
    gdf["type"] = "background"

    # Enrichment (helpers do NOT copy internally)
    gdf = add_elevation(gdf)
    gdf = add_climate(gdf, climate_dir=PRISM_PPT_DIR,   colname="ppt_mm_30yr")
    gdf = add_climate(gdf, climate_dir=PRISM_TMEAN_DIR, colname="tmean_c_30yr")
    gdf = add_landcover(gdf)
    gdf = join_soil_polygons(gdf)
    gdf = join_soil_metadata(gdf)

    gdf.to_file(paths.background_file, driver="GeoJSON")
    return gdf


# Combine presence & background points

def combine_presence_background(species: str, force: bool = False) -> gpd.GeoDataFrame:
    paths = get_paths(species)
    if paths.combined_file.exists() and not force:
        return gpd.read_file(paths.combined_file)

    pres = gpd.read_file(paths.presence_file) if paths.presence_file.exists() else enrich_presence(species, force=force)
    bg   = gpd.read_file(paths.background_file) if paths.background_file.exists() else enrich_background(species, force=force)

    # Ensure same CRS (should already match)
    if bg.crs != pres.crs:
        bg = bg.to_crs(pres.crs)

    combo = pd.concat([pres, bg], ignore_index=True, sort=False)
    combo = gpd.GeoDataFrame(combo, geometry="geometry", crs=pres.crs)

    combo.to_file(paths.combined_file, driver="GeoJSON")
    return combo


# Orchestration
def prepare_species_data(
    species: str,
    force: bool = False,
    background_points: int = 2000,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    """Full pipeline: presence → background → combine. Uses caching unless force=True."""
    enrich_presence(species, force=force)
    enrich_background(species, n_points=background_points, force=force, seed=seed)
    return combine_presence_background(species, force=force)