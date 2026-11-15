import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import geopandas as gpd
import folium

# ---------------------------------------------------------------------------
# Load GPS CSV
# ---------------------------------------------------------------------------
# df = pd.read_csv("Apr_12_AND_Apr_13_gps_snappings_1.csv")
df = pd.read_csv("Mar_18_Mar_29_gps_snappings_1.csv")

# Locate the ZIP next to this script.
zip_path = Path(__file__).resolve().with_name("FW_2026_shapefile-20261015T171206Z-1-001.zip")

if not zip_path.exists():
    raise FileNotFoundError(f"ZIP file not found: {zip_path}")

# Convert timestamps to standard datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Convert CSV into spatial points (EPSG:4326 WGS84 CRS)
points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["lon"], df["lat"]),
    crs="EPSG:4326",
)

# ---------------------------------------------------------------------------
# Load shapefile from ZIP
# ---------------------------------------------------------------------------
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

        # Convert points to the shapefile's CRS (needed for accurate nearest-segment matching)
        print("Converting GPS points to Shapefile Coordinate reference system...")
        points = points.to_crs(gdf.crs)

print(gdf.columns)
print(gdf["Seg_ID"].head())

# ---------------------------------------------------------------------------
# Match each GPS point to its nearest segment
# ---------------------------------------------------------------------------
matched = gpd.sjoin_nearest(
    points,
    gdf[["Seg_ID", "geometry"]],
    how="left",
    distance_col="distance_m",
)

# Compare the provided label with the nearest segment ID
matched["label_matches"] = (
    matched["label"].astype("Int64") == matched["Seg_ID"].astype("Int64")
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

mismatch_mask = matched["label_matches"] == False  # noqa: E712 (keeps NA rows out)
mismatches = matched[mismatch_mask]
good_points = matched[~mismatch_mask]

print(mismatches[["lat", "lon", "label", "Seg_ID", "distance_m"]])

mismatch_seg_ids = set(mismatches["Seg_ID"].dropna().unique())

# ---------------------------------------------------------------------------
# Build interactive map (Leaflet via folium)
# ---------------------------------------------------------------------------
# Web maps need WGS84 lat/lon, so reproject the segments for display.
# (Points keep their original lat/lon columns, which are already WGS84.)
segments_wgs = gdf[["Seg_ID", "geometry"]].to_crs("EPSG:4326")

minx, miny, maxx, maxy = segments_wgs.total_bounds
m = folium.Map(
    location=[(miny + maxy) / 2, (minx + maxx) / 2],
    zoom_start=14,
    tiles=None,  # no background tiles -> no tile server is contacted at all
    control_scale=True,
)
m.fit_bounds([[miny, minx], [maxy, maxx]])

# Plain light-gray background behind the segments and points
m.get_root().header.add_child(
    folium.Element(".leaflet-container { background: #f2f2f2; }")
)

# Set to True if you also want a street basemap underneath (no API key needed)
USE_BASEMAP = False
if USE_BASEMAP:
    folium.TileLayer("CartoDB positron", name="Street basemap").add_to(m)


def segment_layer(data, name, color):
    """GeoJson layer of segments with a hover tooltip showing Seg_ID."""
    return folium.GeoJson(
        data,
        name=name,
        style_function=lambda _f, c=color: {
            "color": c,
            "weight": 3,
            "opacity": 0.9,
            "fillColor": c,
            "fillOpacity": 0.3,
        },
        highlight_function=lambda _f: {"weight": 6, "color": "#0066ff"},
        tooltip=folium.GeoJsonTooltip(
            fields=["Seg_ID"],
            aliases=["Segment ID:"],
            sticky=True,
        ),
    )


other_segments = segments_wgs[~segments_wgs["Seg_ID"].isin(mismatch_seg_ids)]
bad_segments = segments_wgs[segments_wgs["Seg_ID"].isin(mismatch_seg_ids)]

segment_layer(other_segments, "Other segments", "gray").add_to(m)
segment_layer(bad_segments, "Mismatched segments", "red").add_to(m)


def fmt(val):
    return "n/a" if pd.isna(val) else str(val)


def point_layer(data, name, color, radius):
    """FeatureGroup of circle markers with lon/lat/segment-ID hover tooltips."""
    group = folium.FeatureGroup(name=name)
    for row in data.itertuples(index=False):
        tooltip_html = (
            f"<b>Longitude:</b> {row.lon:.6f}<br>"
            f"<b>Latitude:</b> {row.lat:.6f}<br>"
            f"<b>Given label (segment):</b> {fmt(row.label)}<br>"
            f"<b>Nearest Seg_ID:</b> {fmt(row.Seg_ID)}<br>"
            f"<b>Distance to segment:</b> {fmt(round(row.distance_m, 2))}<br>"
            f"<b>Timestamp:</b> {row.timestamp}"
        )
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=radius,
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            tooltip=folium.Tooltip(tooltip_html, sticky=True),
        ).add_to(group)
    return group


# Draw matching points first, mismatched on top so they stay visible
point_layer(good_points, "Other GPS points", "#a0a0a0", 4).add_to(m)
point_layer(mismatches, "Mismatched GPS points", "red", 6).add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

html_path = Path("interactive_map.html")
m.save(html_path)
print(f"Saved interactive map to: {html_path.resolve()}")