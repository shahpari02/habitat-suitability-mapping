"""
Run enrichment for the top-N most common species (by 'species' column).

Usage:
    python run_enrich_species.py
    python run_enrich_species.py --top_n 7 --force
"""

import argparse
import time
import geopandas as gpd
from pathlib import Path
from enrich_species import prepare_species_data

# Path to your cleaned GBIF data
GBIF_CLEAN_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "gbif_clean.geojson"


def get_top_species(n=5):
    """Return the top-n most common species (by the 'species' column)."""
    gdf = gpd.read_file(GBIF_CLEAN_PATH)

    if "species" not in gdf.columns:
        raise KeyError("Expected a 'species' column in gbif_clean.geojson.")

    top_species = (
        gdf["species"]
        .dropna()
        .astype(str)
        .str.strip()
        .value_counts()
        .head(n)
        .index.tolist()
    )
    return top_species


def main(top_n=5, force=False):
    print("\n=== Starting run_enrich_species.py ===")

    top_species = get_top_species(top_n)
    print(f"\nSelected top {top_n} species:")
    for i, sp in enumerate(top_species, 1):
        print(f"  {i}. {sp}")

    print("\nBeginning enrichment...\n")

    for i, sp in enumerate(top_species, 1):
        t0 = time.time()
        print(f"[{i}/{top_n}] Enriching: {sp!r} ...")
        try:
            prepare_species_data(sp, force=force)
            print(f"   ✓ Finished {sp!r} in {time.time()-t0:.1f}s\n")
        except Exception as e:
            print(f"   ✗ Failed {sp!r}: {e}\n")

    print("=== Done. ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_n", type=int, default=5, help="How many species to enrich (default=5).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    main(top_n=args.top_n, force=args.force)