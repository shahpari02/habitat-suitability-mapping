import os
import geopandas as gpd
import glob
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge

# Resolve paths relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
tile_dir = os.path.join(script_dir, "../data/raw/elevation_tiles")
merged_dem_path = os.path.join(script_dir, "../data/processed/merged_dem.tif")

# Merge elevation tiles if merged raster doesn't already exist
if not os.path.exists(merged_dem_path):
    print(f"🔍 Looking for .tif files in: {os.path.abspath(tile_dir)}")
    tif_files = glob.glob(os.path.join(tile_dir, "*.tif"))

    if not tif_files:
        print("⚠️ No .tif files found in the elevation tiles directory.")
        exit()

    print(f"Found {len(tif_files)} tile(s). Merging...")

    # Open all .tif files
    src_files_to_mosaic = [rasterio.open(f) for f in tif_files]

    # Merge the tiles into one raster
    mosaic, out_transform = merge(src_files_to_mosaic)

    # Copy metadata and update for new mosaic
    out_meta = src_files_to_mosaic[0].meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
        "crs": src_files_to_mosaic[0].crs
    })

    # Save the merged DEM
    with rasterio.open(merged_dem_path, "w", **out_meta) as dest:
        dest.write(mosaic)

    print(f"Merged DEM saved to: {os.path.abspath(merged_dem_path)}")

else:
    print(f"Merged DEM already exists at: {os.path.abspath(merged_dem_path)}. Skipping.")


# File paths
nlcd_raw_path = os.path.join(script_dir, "../data/raw/landcover/Annual_NLCD_LndCov_2019_CU_C1V0.tif")
sd_boundary_path = os.path.join(script_dir, "../data/raw/San_Diego_County_Boundary/San_Diego_County_Boundary.shp")
nlcd_clipped_path = os.path.join(script_dir, "../data/processed/nlcd_sd_buffered_clipped.tif")

# --- Clip NLCD raster if needed ---
if not os.path.exists(nlcd_clipped_path):
    print("Clipping NLCD land cover raster to buffered San Diego boundary...")

    # Load San Diego County boundary
    sd_boundary = gpd.read_file(sd_boundary_path)

    # Open NLCD raster and get CRS
    with rasterio.open(nlcd_raw_path) as src:
        nlcd_crs = src.crs

    # Buffer boundary and reproject
    buffer_meters = 10000
    sd_buffered = sd_boundary.to_crs(nlcd_crs).buffer(buffer_meters)
    sd_buffered_gdf = gpd.GeoDataFrame(geometry=sd_buffered, crs=nlcd_crs)

    # Clip raster
    with rasterio.open(nlcd_raw_path) as src:
        out_image, out_transform = mask(src, sd_buffered_gdf.geometry, crop=True)
        out_meta = src.meta.copy()

    # Update metadata
    out_meta.update({
        "driver": "GTiff",
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform
    })

    # Save clipped raster
    with rasterio.open(nlcd_clipped_path, "w", **out_meta) as dest:
        dest.write(out_image)

    print(f"Clipped NLCD raster saved to: {os.path.abspath(nlcd_clipped_path)}")

else:
    print(f"Clipped NLCD raster already exists at: {os.path.abspath(nlcd_clipped_path)}. Skipping.")
