# prediction_grid_pipeline.py

import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point
import rasterio
from enrich_species import extract_elevation, extract_climate, extract_land_cover


def generate_clean_prediction_grid(species_name: str, spacing_deg: float = 0.01) -> gpd.GeoDataFrame:
    """
    Generate a prediction grid in degrees using EPSG:4269 (same as your DEM).
    """
    print(f"📍 Generating clean prediction grid for {species_name}...")

    crs = "EPSG:4269"

    boundary = gpd.read_file("../data/raw/San_Diego_County_Boundary/San_Diego_County_Boundary.shp").to_crs(crs)
    minx, miny, maxx, maxy = boundary.total_bounds

    x_coords = np.arange(minx, maxx, spacing_deg)
    y_coords = np.arange(miny, maxy, spacing_deg)
    points = [Point(x, y) for x in x_coords for y in y_coords]

    grid = gpd.GeoDataFrame(geometry=points, crs=crs)
    grid = grid[grid.geometry.within(boundary.unary_union)]

    print(f"✅ Created {len(grid)} valid grid points.")
    return grid



def enrich_prediction_grid(species_name: str, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Apply elevation, climate, and land cover enrichment to a prediction grid.
    """
    print("\n🔄 Enriching grid with environmental variables...")
    grid = extract_elevation(species_name, grid)
    grid = extract_climate(species_name, grid)
    grid = extract_land_cover(species_name, grid)
    return grid


def predict_suitability(grid: gpd.GeoDataFrame, rf_model, X_reference: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Predict habitat suitability using a trained random forest model.
    """
    lc_dummies = pd.get_dummies(grid["land_cover_class"], drop_first=True)
    grid_X = pd.concat([grid[["elevation", "precip_mm", "temp_c"]], lc_dummies], axis=1)

    for col in set(X_reference.columns) - set(grid_X.columns):
        grid_X[col] = 0
    grid_X = grid_X[X_reference.columns]

    grid["suitability"] = rf_model.predict_proba(grid_X)[:, 1]
    return grid


def run_full_prediction_pipeline(species_name: str, rf_model, X_reference: pd.DataFrame, spacing_deg: float = 0.01) -> gpd.GeoDataFrame:
    """
    Full pipeline: generate grid, enrich it, predict suitability.
    """
    grid = generate_clean_prediction_grid(species_name, spacing_deg=spacing_deg)
    enriched = enrich_prediction_grid(species_name, grid)
    predicted = predict_suitability(enriched, rf_model, X_reference)
    return predicted



def plot_suitability_map(grid: gpd.GeoDataFrame):
    """
    Plot predicted habitat suitability (expects valid geometries in EPSG:4326).
    """
    import matplotlib.pyplot as plt
    import geopandas as gpd

    # 1. Drop invalid or missing geometries
    grid = grid[grid.geometry.notnull() & grid.is_valid & grid["suitability"].notnull()]

    # 2. Reproject if needed
    if grid.crs is None or grid.crs.to_epsg() != 4326:
        grid = grid.to_crs("EPSG:4326")

    # 3. Load boundary
    boundary = gpd.read_file("../data/raw/San_Diego_County_Boundary/San_Diego_County_Boundary.shp").to_crs("EPSG:4326")

    # 4. Plot
    fig, ax = plt.subplots(figsize=(10, 10))
    boundary.boundary.plot(ax=ax, color="black", linewidth=1)
    grid.plot(ax=ax, column="suitability", cmap="YlGn", markersize=8, legend=True)
    ax.set_title("Predicted Habitat Suitability – Quercus engelmannii")
    plt.axis("off")
    plt.tight_layout()
    plt.show()




