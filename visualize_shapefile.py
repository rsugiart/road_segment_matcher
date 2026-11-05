import tempfile
import zipfile
from pathlib import Pathll

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

#CSV 
df = pd.read_csv("Apr_12_AND_Apr_13_gps_snappings_1.csv")
# df = pd.read_csv("Mar_18_Mar_29_gps_snappings_1.csv")
# Locate the ZIP next to this script.
zip_path = Path(__file__).resolve().with_name("FW_2026_shapefile-20261015T171206Z-1-001.zip")

if not zip_path.exists():
    raise FileNotFoundError(f"ZIP file not found: {zip_path}")

#convert timestamps to the standard datetimeformat
df["timestamp"] = pd.to_datetime(df["timestamp"])

#converting csv into spatial points (EPSG:4326 WGS84 CRS)
points = gpd.GeoDataFrame(
    df,
    geometry = gpd.points_from_xy(
        df["lon"],
        df["lat"]
    ),
    crs = "EPSG:4326"
)


# The archive contains a shapefile inside a folder, so extract it first.
# This avoids the Windows GDAL '/vsizip/C:/...' issue that pyogrio raises.
with zipfile.ZipFile(zip_path) as zf:
    shp_name = next((name for name in zf.namelist() if name.lower().endswith(".shp")), None)
    if shp_name is None:
        raise ValueError(f"No .shp file found in {zip_path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        zf.extractall(tmpdir)
        shp_path = Path(tmpdir) / shp_name
        gdf = gpd.read_file(shp_path)

        print("Number of features:", len(gdf))
        print("Shapefile Coordinate reference system:", gdf.crs)
        print("CSV points CRS:", points.crs)

        print("Geometry types:", gdf.geometry.geom_type.unique())
        print(gdf.head())
       

        # Convert points to the shapefile's CRS
        print("Converting GPS points to Shapefile Coordinate reference system...")
        points = points.to_crs(gdf.crs)


# See all attribute columns
print(gdf.columns)

# Preview the segment IDs
print(gdf["Seg_ID"].head())

fig, ax = plt.subplots(figsize=(12, 8))

# Find nearest road segment and distance
matched = gpd.sjoin_nearest(
    points,
    gdf[["Seg_ID", "geometry"]],
    how="left",
    distance_col="distance_m"
)

# Compare the provided label with the nearest segment ID
matched["label_matches"] = (
    matched["label"].astype("Int64")
    == matched["Seg_ID"].astype("Int64")
)

# Save matched output to a CSV file (geometry stored as WKT text)
matched_output_path = Path("matched_points_with_segments.csv")
matched_to_save = matched.copy()
matched_to_save["geometry_wkt"] = matched_to_save.geometry.to_wkt()
matched_to_save.drop(columns=["geometry"]).to_csv(matched_output_path, index=False)
print(f"Saved matched data to: {matched_output_path.resolve()}")

print("Total GPS points:", len(matched))
print("Matching labels:", matched["label_matches"].sum())
print("Mismatch rate:", (~matched["label_matches"]).mean())

# Inspect potential errors
mismatches = matched[matched["label_matches"] == False]

print(mismatches[
    ["lat", "lon", "label", "Seg_ID", "distance_m"]
])

mismatch_seg_ids = mismatches["Seg_ID"].dropna().unique()

gdf[~gdf["Seg_ID"].isin(mismatch_seg_ids)].plot(
    ax=ax,
    color="gray",
    edgecolor="black",
    linewidth=0.6,
)

gdf[gdf["Seg_ID"].isin(mismatch_seg_ids)].plot(
    ax=ax,
    color="red",
    edgecolor="black",
    linewidth=0.6,
)

# All GPS points in gray (already in same CRS as shapefile)
matched.plot(
    ax=ax,
    color="lightgray",
    markersize=10,
)

# Mismatched points in red
mismatches.plot(
    ax=ax,
    color="red",
    markersize=25,
)

legend_handles = [
    Patch(facecolor="gray", edgecolor="black", label="Other segments"),
    Patch(facecolor="red", edgecolor="black", label="Mismatched segments"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgray", markersize=6, label="Other GPS points"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="red", markersize=8, label="Mismatched GPS points"),
]

ax.set_xlabel("X coordinate")
ax.set_ylabel("Y coordinate")
ax.set_title("GPS Points and Mismatched Segment Labels")
ax.set_aspect("equal", adjustable="datalim")
ax.legend(handles=legend_handles, loc="best")

plt.tight_layout()
plt.savefig("shapefile_map.png", dpi=300, bbox_inches="tight")
plt.show()

