import geopandas as gpd
import glob
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from shapely.geometry import Point, box

def get_paths(species_name):
    slug = species_name.lower().replace(" ", "_")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    return {
        "raw": os.path.join(root, "data/raw/gbif.csv"),
        "cleaned": os.path.join(root, f"data/processed/{slug}_clean.csv"),
        "elevation": os.path.join(root, f"data/processed/{slug}_with_elevation.geojson"),
        "climate": os.path.join(root, f"data/processed/{slug}_with_elevation_climate.geojson"),
        "soil": os.path.join(root, f"data/processed/{slug}_with_elevation_climate_soil.geojson"),
        "landcover": os.path.join(root, f"data/processed/{slug}_with_elevation_climate_soil_landcover.geojson"),
        "background": os.path.join(root, f"data/background/bg_{slug}.geojson"),
        "background_soil": os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil.geojson"),
        "background_landcover": os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil_landcover.geojson"),
        "combined": os.path.join(root, f"data/processed/combined_{slug}.geojson")
    }


def clean_species_data(species_name):
    paths = get_paths(species_name)

    if os.path.exists(paths["cleaned"]):
        print(f"Loading cleaned data for {species_name}...")
        gdf = gpd.read_file(paths["cleaned"])
    else:
        print(f"Cleaning original GBIF data for {species_name}...")

        # Load GBIF master CSV
        df = pd.read_csv(paths["raw"], sep="\t", low_memory=False)

        # Filter to species
        species_df = df[df["species"] == species_name].copy()

        # Drop missing coordinates
        species_df = species_df.dropna(subset=["decimalLatitude", "decimalLongitude"])

        # Drop duplicates by location
        species_df = species_df.drop_duplicates(subset=["decimalLatitude", "decimalLongitude"])
        species_df = species_df.reset_index(drop=True)

        # Convert to GeoDataFrame
        gdf = gpd.GeoDataFrame(
            species_df,
            geometry=gpd.points_from_xy(species_df["decimalLongitude"], species_df["decimalLatitude"]),
            crs="EPSG:4326"
        )

        # Save
        gdf.to_file(paths["cleaned"], driver="GeoJSON")
        print(f"✅ Cleaned data saved to: {paths['cleaned']}")

    return gdf


def extract_elevation(species_name, gdf):
    paths = get_paths(species_name)
    dem_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed/merged_dem.tif"))

    if os.path.exists(paths["elevation"]):
        print(f"Loading elevation-enriched data for {species_name}...")
        gdf = gpd.read_file(paths["elevation"])
    else:
        print(f"Extracting elevation values for {species_name}...")

        # Ensure geometry exists
        if "geometry" not in gdf.columns:
            gdf["geometry"] = [Point(xy) for xy in zip(gdf["decimalLongitude"], gdf["decimalLatitude"])]
            gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326")

        # Sample from DEM
        with rasterio.open(dem_path) as src:
            coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
            elevations = [val[0] for val in src.sample(coords)]

        gdf["elevation"] = elevations

        # Save to file
        gdf.to_file(paths["elevation"], driver="GeoJSON")
        print(f"Elevation-enriched data saved to: {paths['elevation']}")

    return gdf


def extract_climate(species_name, gdf):
    paths = get_paths(species_name)

    # Paths to climate rasters (update if yours differ)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    precip_path = os.path.join(root, "data/raw/climate/PRISM_ppt_30yr_normal_800mM4_annual_bil/PRISM_ppt_30yr_normal_800mM4_annual_bil.bil")
    temp_path   = os.path.join(root, "data/raw/climate/PRISM_tmean_30yr_normal_800mM5_annual_bil/PRISM_tmean_30yr_normal_800mM5_annual_bil.bil")
    if os.path.exists(paths["climate"]):
        print(f"Loading climate-enriched data for {species_name}...")
        gdf = gpd.read_file(paths["climate"])
    else:
        print(f"Extracting climate data for {species_name}...")

        # Helper function to extract values
        def extract_raster_values(raster_path, gdf, column_name):
            with rasterio.open(raster_path) as src:
                coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
                values = [val[0] for val in src.sample(coords)]
                gdf[column_name] = values
            return gdf

        # Apply climate layers
        gdf = extract_raster_values(precip_path, gdf, "precip_mm")
        gdf = extract_raster_values(temp_path, gdf, "temp_c")

        # Save enriched output
        gdf.to_file(paths["climate"], driver="GeoJSON")
        print(f"✅ Climate-enriched data saved to: {paths['climate']}")

    return gdf


def join_soil_data(species_name, gdf):
    paths = get_paths(species_name)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    soil_shapefile_path = os.path.join(root, "data/raw/soil/spatial/soilmu_a_ca638.shp")

    if os.path.exists(paths["soil"]):
        print(f"Loading soil-enriched data for {species_name}...")
        gdf = gpd.read_file(paths["soil"])
    else:
        print(f"Joining {species_name} data with SSURGO soil polygons...")

        # Load and reproject soil shapefile
        soil = gpd.read_file(soil_shapefile_path)
        soil = soil.to_crs(gdf.crs)

        # Spatial join using nearest
        enriched = gpd.sjoin_nearest(gdf, soil, how="left", distance_col="soil_distance")

        # Deduplicate by gbifID
        if "gbifID" in enriched.columns:
            enriched = enriched.sort_values("soil_distance").drop_duplicates(subset="gbifID", keep="first")
        else:
            enriched = enriched.sort_values("soil_distance").drop_duplicates(subset=enriched.index.name or "index", keep="first")

        # Add cleaned columns
        enriched["soil_symbol"] = enriched["MUSYM"]
        enriched["soil_key"] = enriched["MUKEY"]

        # Drop raw soil columns
        enriched = enriched.drop(columns=["MUSYM", "MUKEY", "index_right"])

        # Save result
        enriched.to_file(paths["soil"], driver="GeoJSON")
        print(f"✅ Soil-enriched data saved to: {paths['soil']}")

        gdf = enriched

    return gdf


def join_soil_metadata(species_name, gdf):
    paths = get_paths(species_name)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    soil_meta_path = os.path.join(root, "data/raw/soil/sd_soil_metadata.xml")

    if "compname" in gdf.columns:
        print("✅ Soil metadata already merged.")
        return gdf

    print(f"Merging SSURGO metadata for {species_name}...")

    # Load metadata from XML
    soil_meta = pd.read_xml(soil_meta_path)

    # Deduplicate by mukey
    soil_meta = soil_meta.drop_duplicates(subset="mukey", keep="first")

    # Standardize merge keys
    gdf["soil_key"] = gdf["soil_key"].astype(str)
    soil_meta["mukey"] = soil_meta["mukey"].astype(str)

    # Merge on soil_key ↔ mukey
    gdf = gdf.merge(soil_meta, left_on="soil_key", right_on="mukey", how="left")

    # Save result
    gdf.to_file(paths["soil"], driver="GeoJSON")
    print(f"✅ Metadata-enriched soil data saved to: {paths['soil']}")

    return gdf


def extract_land_cover(species_name, gdf):
    paths = get_paths(species_name)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    nlcd_path = os.path.join(root, "data/processed/nlcd_sd_buffered_clipped.tif")


    if os.path.exists(paths["landcover"]):
        print(f"Loading land-cover-enriched data for {species_name}...")
        gdf = gpd.read_file(paths["landcover"])
    else:
        print(f"Extracting NLCD land cover values for {species_name}...")

        # Load NLCD raster and get CRS
        with rasterio.open(nlcd_path) as src:
            raster_crs = src.crs

        # Reproject input GeoDataFrame
        gdf = gdf.to_crs(raster_crs)

        # Extract land cover codes
        with rasterio.open(nlcd_path) as src:
            coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
            land_cover_values = [val[0] if val else None for val in src.sample(coords)]
        gdf["land_cover"] = land_cover_values

        # Map codes to class names
        nlcd_classes = {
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
            95: "Emergent Herbaceous Wetlands"
        }
        gdf["land_cover_class"] = gdf["land_cover"].map(nlcd_classes)

        # Save enriched GeoDataFrame
        gdf.to_file(paths["landcover"], driver="GeoJSON")
        print(f"✅ Land-cover-enriched data saved to: {paths['landcover']}")

    return gdf


def generate_background_points(species_name):
    slug = species_name.lower().replace(" ", "_")

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    bg_path = os.path.join(root, f"data/background/bg_{slug}.geojson")

    if os.path.exists(bg_path):
        print(f"Loading background points for {species_name}...")
        return gpd.read_file(bg_path)

    print(f"Generating background points for {species_name}...")

    # Step 1: Get number of presence points
    paths = get_paths(species_name)
    species_gdf = gpd.read_file(paths["landcover"])
    num_points = len(species_gdf)

    # Step 2: Get DEM CRS
    dem_path = os.path.join(root, "data/processed/merged_dem.tif")
    with rasterio.open(dem_path) as src:
        dem_crs = src.crs

    # Step 3: Load and reproject San Diego County boundary to DEM CRS
    sd_boundary = gpd.read_file(os.path.join(root, "data/raw/San_Diego_County_Boundary/San_Diego_County_Boundary.shp"))
    sd_boundary = sd_boundary.to_crs(dem_crs)

    # Step 4: Generate random points
    def generate_random_points_within_polygon(polygon, num_points):
        points = []
        minx, miny, maxx, maxy = polygon.bounds
        while len(points) < num_points:
            point = Point(np.random.uniform(minx, maxx), np.random.uniform(miny, maxy))
            if polygon.contains(point):
                points.append(point)
        return points

    polygon = sd_boundary.geometry.unary_union
    np.random.seed(42)
    random_points = generate_random_points_within_polygon(polygon, num_points)

    # Step 5: Build background GeoDataFrame
    bg_gdf = gpd.GeoDataFrame(geometry=random_points, crs=dem_crs)
    bg_gdf["presence"] = 0

    # Step 6: Add decimalLatitude and decimalLongitude
    bg_latlon = bg_gdf.to_crs("EPSG:4326")
    bg_gdf["decimalLongitude"] = bg_latlon.geometry.x
    bg_gdf["decimalLatitude"] = bg_latlon.geometry.y

    # Step 7: Ensure output directory exists
    os.makedirs(os.path.dirname(bg_path), exist_ok=True)

    # Step 8: Save to file
    bg_gdf.to_file(bg_path, driver="GeoJSON")
    print(f"✅ Saved background points to {bg_path}")

    return bg_gdf


def enrich_bg_elevation(species_name):
    slug = species_name.lower().replace(" ", "_")

    # Set up root relative to script location
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(root, f"data/background/bg_{slug}.geojson")
    output_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation.geojson")
    dem_path = os.path.join(root, "data/processed/merged_dem.tif")

    if os.path.exists(output_path):
        print(f"Loading elevation-enriched background points for {species_name}...")
        gdf = gpd.read_file(output_path)
    else:
        print(f"Extracting elevation values for background points ({species_name})...")

        # Load background points
        gdf = gpd.read_file(input_path)

        # Open DEM and sample elevation
        with rasterio.open(dem_path) as src:
            coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
            elevations = [val[0] for val in src.sample(coords)]

        gdf["elevation"] = elevations

        # Save enriched output
        gdf.to_file(output_path, driver="GeoJSON")
        print(f"✅ Saved elevation-enriched background points to {output_path}")

    return gdf


def enrich_bg_climate(species_name):
    slug = species_name.lower().replace(" ", "_")

    # Set up root relative to script location
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation.geojson")
    output_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate.geojson")
    precip_path = os.path.join(root, "data/raw/climate/PRISM_ppt_30yr_normal_800mM4_annual_bil/PRISM_ppt_30yr_normal_800mM4_annual_bil.bil")
    temp_path = os.path.join(root, "data/raw/climate/PRISM_tmean_30yr_normal_800mM5_annual_bil/PRISM_tmean_30yr_normal_800mM5_annual_bil.bil")

    if os.path.exists(output_path):
        print(f"Loading climate-enriched background points for {species_name}...")
        gdf = gpd.read_file(output_path)
    else:
        print(f"Extracting PRISM climate values for background points ({species_name})...")

        # Load elevation-enriched background points
        gdf = gpd.read_file(input_path)

        # Helper function to extract values from raster
        def extract_raster_values(raster_path, gdf, column_name):
            with rasterio.open(raster_path) as src:
                coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
                values = [val[0] for val in src.sample(coords)]
                gdf[column_name] = values
            return gdf

        # Extract precipitation and temperature
        gdf = extract_raster_values(precip_path, gdf, "precip_mm")
        gdf = extract_raster_values(temp_path, gdf, "temp_c")

        # Save result
        gdf.to_file(output_path, driver="GeoJSON")
        print(f"✅ Saved climate-enriched background points to {output_path}")

    return gdf


def enrich_bg_soil_data(species_name):
    slug = species_name.lower().replace(" ", "_")

    # Set up root relative to script location
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate.geojson")
    output_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil.geojson")
    soil_shapefile_path = os.path.join(root, "data/raw/soil/spatial/soilmu_a_ca638.shp")

    if os.path.exists(output_path):
        print(f"Loading background points with soil data for {species_name}...")
        gdf = gpd.read_file(output_path)
    else:
        print(f"Joining background points with SSURGO polygons for {species_name}...")

        # Load elevation + climate-enriched background points
        gdf = gpd.read_file(input_path)

        # Load and reproject soil shapefile
        soil = gpd.read_file(soil_shapefile_path)
        soil = soil.to_crs(gdf.crs)

        # Spatial join with nearest polygon
        enriched = gpd.sjoin_nearest(gdf, soil, how="left", distance_col="soil_distance")

        # Deduplicate just in case
        enriched = enriched.sort_values("soil_distance").loc[~enriched.index.duplicated(keep="first")]

        # Clean up soil columns
        enriched["soil_symbol"] = enriched["MUSYM"]
        enriched["soil_key"] = enriched["MUKEY"]
        enriched = enriched.drop(columns=["MUSYM", "MUKEY", "index_right"])

        # Save
        enriched.to_file(output_path, driver="GeoJSON")
        print(f"✅ Saved soil-enriched background points to {output_path}")

        gdf = enriched

    return gdf


def enrich_bg_soil_metadata(species_name):
    slug = species_name.lower().replace(" ", "_")

    # Root-relative paths
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil.geojson")
    soil_meta_path = os.path.join(root, "data/raw/soil/sd_soil_metadata.xml")

    gdf = gpd.read_file(path)

    if "compname" in gdf.columns:
        print(f"✅ Soil metadata already merged for {species_name}.")
        return gdf

    print(f"Merging SSURGO metadata into background points for {species_name}...")

    # Load and deduplicate metadata
    soil_meta = pd.read_xml(soil_meta_path)
    soil_meta = soil_meta.drop_duplicates(subset="mukey", keep="first")

    # Standardize merge keys
    gdf["soil_key"] = gdf["soil_key"].astype(str)
    soil_meta["mukey"] = soil_meta["mukey"].astype(str)

    # Merge
    gdf = gdf.merge(soil_meta, left_on="soil_key", right_on="mukey", how="left")

    # Save enriched result
    gdf.to_file(path, driver="GeoJSON")
    print(f"✅ Metadata-enriched background points saved to {path}")

    return gdf


def enrich_bg_land_cover(species_name):
    slug = species_name.lower().replace(" ", "_")
    
    # Root-relative paths
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil.geojson")
    output_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil_landcover.geojson")
    nlcd_path = os.path.join(root, "data/processed/nlcd_sd_buffered_clipped.tif")


    if os.path.exists(output_path):
        print(f"Loading background points with land cover for {species_name}...")
        gdf = gpd.read_file(output_path)
    else:
        print(f"Extracting NLCD land cover values for {species_name}...")

        # Load soil-enriched background points
        gdf = gpd.read_file(input_path)

        # Reproject to NLCD raster CRS
        with rasterio.open(nlcd_path) as src:
            raster_crs = src.crs
        gdf = gdf.to_crs(raster_crs)

        # Extract land cover codes
        with rasterio.open(nlcd_path) as src:
            coords = [(x, y) for x, y in zip(gdf.geometry.x, gdf.geometry.y)]
            land_cover_values = [val[0] if val else None for val in src.sample(coords)]
        gdf["land_cover"] = land_cover_values

        # Map to class names
        nlcd_classes = {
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
            95: "Emergent Herbaceous Wetlands"
        }
        gdf["land_cover_class"] = gdf["land_cover"].map(nlcd_classes)

        # Save enriched result
        gdf.to_file(output_path, driver="GeoJSON")
        print(f"✅ Saved background points with full environmental data to {output_path}")

    return gdf


def combine_presence_background(species_name):
    slug = species_name.lower().replace(" ", "_")
   
   # Root-relative paths
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    presence_path = os.path.join(root, f"data/processed/{slug}_with_elevation_climate_soil_landcover.geojson")
    background_path = os.path.join(root, f"data/background/bg_{slug}_with_elevation_climate_soil_landcover.geojson")
    combined_path = os.path.join(root, f"data/processed/combined_{slug}.geojson")

    if os.path.exists(combined_path):
        print(f"Combined presence/background data already exists at: {combined_path}")
        return gpd.read_file(combined_path)

    print(f"Combining presence and background data for {species_name}...")

    pt_gdf = gpd.read_file(presence_path)
    bg_gdf = gpd.read_file(background_path)

    # Ensure presence column is set
    if "presence" not in pt_gdf.columns:
        pt_gdf["presence"] = 1
    if "presence" not in bg_gdf.columns:
        bg_gdf["presence"] = 0

    # Ensure CRS match
    if pt_gdf.crs != bg_gdf.crs:
        print("⚠️ CRS mismatch detected. Reprojecting background data to match species data...")
        bg_gdf = bg_gdf.to_crs(pt_gdf.crs)

    # Define shared columns
    shared_columns = [
        "geometry", "decimalLatitude", "decimalLongitude",
        "elevation", "precip_mm", "temp_c",
        "soil_symbol", "compname", "drainagecl",
        "land_cover", "land_cover_class", "presence"
    ]

    # Combine and save
    pt_model = pt_gdf[shared_columns].copy()
    bg_model = bg_gdf[shared_columns].copy()
    combined = pd.concat([pt_model, bg_model], ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=pt_gdf.crs)

    combined.to_file(combined_path, driver="GeoJSON")
    print(f"✅ Combined modeling dataset saved to: {combined_path}")

    return combined

def prepare_species_data(species_name):
    print(f"\n🚀 Preparing full dataset for: {species_name}")

    # Step 1: Clean species occurrence data
    pt_clean = clean_species_data(species_name)
    print(f"{species_name} cleaned data preview:")
    print(pt_clean.head())

    # Step 2: Elevation
    pt_elev = extract_elevation(species_name, pt_clean)
    print(f"🗻 {species_name} elevation data preview:")
    print(pt_elev[["decimalLatitude", "decimalLongitude", "elevation"]].head())

    # Step 3: Climate
    pt_climate = extract_climate(species_name, pt_elev)
    print(f"🌧️ {species_name} climate data preview:")
    print(pt_climate[["precip_mm", "temp_c"]].head())

    # Step 4: Soil spatial join
    pt_soil = join_soil_data(species_name, pt_climate)
    print(f"🌎 {species_name} soil spatial join preview:")
    print(pt_soil[["soil_symbol", "soil_key"]].head())

    # Step 5: Soil metadata join
    pt_soil_meta = join_soil_metadata(species_name, pt_soil)
    print(f"📚 {species_name} soil metadata preview:")
    print(pt_soil_meta[["compname", "drainagecl"]].head())

    # Step 6: Landcover
    pt_landcover = extract_land_cover(species_name, pt_soil_meta)
    print(f"🌲 {species_name} landcover preview:")
    print(pt_landcover[["land_cover", "land_cover_class"]].head())

    # Step 7: Generate and enrich background points
    bg = generate_background_points(species_name)
    bg_elev = enrich_bg_elevation(species_name)
    bg_climate = enrich_bg_climate(species_name)
    bg_soil = enrich_bg_soil_data(species_name)
    bg_soil_meta = enrich_bg_soil_metadata(species_name)
    bg_landcover = enrich_bg_land_cover(species_name)
    print(f"🌍 Background points preview for {species_name}:")
    print(bg_landcover[[
        "elevation", "precip_mm", "temp_c",
        "soil_symbol", "compname",
        "land_cover", "land_cover_class", "presence"
    ]].head())

    # Step 8: Combine presence + background
    combined = combine_presence_background(species_name)
    print(f"🧩 Combined presence + background preview for {species_name}:")
    print(combined[[
        "presence", "elevation", "precip_mm", "temp_c", 
        "soil_symbol", "land_cover", "land_cover_class"
    ]].head())

    print(f"✅ Finished preparing dataset for: {species_name}\n")
    return combined
