import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import MousePosition
from dotenv import load_dotenv
from hmm_matcher import HMMMapMatcher, to_meters
from emission import EmissionModel

import os 
MAX_DIST_FT = 25
load_dotenv()  
api_key = os.getenv("CARTO_API_KEY")
print(api_key)
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CSV_PATH = "Apr_12_AND_Apr_13_gps_snappings_1.csv"
# CSV_PATH = "Mar_18_Mar_29_gps_snappings_1.csv"
ZIP_PATH = Path(__file__).resolve().with_name("FW_2026_shapefile-20261015T171206Z-1-001.zip")
OUT_HTML = Path("gps_map.html")
OUT_CSV = Path("matched_points_with_segments.csv")

# Light geometry simplification (in degrees; ~1e-5 deg is about 1 m). Keeps panning snappy.
SIMPLIFY_TOL = 0.00001

if not ZIP_PATH.exists():
    raise FileNotFoundError(f"ZIP file not found: {ZIP_PATH}")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["lon"], df["lat"]),
    crs="EPSG:4326",
)

# Extract the shapefile first (avoids the Windows GDAL '/vsizip/C:/...' issue).
with zipfile.ZipFile(ZIP_PATH) as zf:
    shp_name = next((n for n in zf.namelist() if n.lower().endswith(".shp")), None)
    if shp_name is None:
        raise ValueError(f"No .shp file found in {ZIP_PATH}")
    with tempfile.TemporaryDirectory() as tmpdir:
        zf.extractall(tmpdir)
        gdf = gpd.read_file(Path(tmpdir) / shp_name)

print("Number of features:", len(gdf))
print("Shapefile CRS:", gdf.crs)
print("Geometry types:", gdf.geometry.geom_type.unique())

# # Do the matching in the shapefile's CRS so distance_m is in the shapefile's units
# points = points.to_crs(gdf.crs)

# ---------------------------------------------------------------------------
# Nearest-segment match
# ---------------------------------------------------------------------------
# Make sure we measure distance in a projected CRS, then convert to feet.
# HMM needs a metric CRS (meters)
gdf_m = to_meters(gdf)
pts_m = points.to_crs(gdf_m.crs)

matcher = HMMMapMatcher(gdf_m, seg_id_col="Seg_ID", emission=EmissionModel(sigma=8.0))
res = matcher.match(pts_m, time_col="timestamp")   # add group_col="vehicle_id" if you have one

# Work in the original shapefile CRS from here on, as before
matched = points.to_crs(gdf.crs).join(res)

matched["Seg_ID"] = matched["hmm_Seg_ID"]
matched["nearest_Seg_ID"] = matched["Seg_ID"]
matched["distance_ft"] = matched["hmm_dist_m"] / 0.3048

too_far = matched["hmm_offroad"] | (matched["distance_ft"] > MAX_DIST_FT)
matched.loc[too_far, "Seg_ID"] = pd.NA

# Three-way status: match / mismatch / unlabeled
seg_int = matched["Seg_ID"].astype("Int64")
lab_int = matched["label"].astype("Int64")
matched["label_matches"] = (lab_int == seg_int).fillna(False).astype(bool)

matched["status"] = "mismatch"
matched.loc[matched["label_matches"], "status"] = "match"
matched.loc[too_far, "status"] = "unlabeled"
# the rest of your status / label_matches logic stays the same


# matched = gpd.sjoin_nearest(
#     points,
#     gdf[["Seg_ID", "geometry"]],
#     how="left",
#     distance_col="distance_raw",
# )
# matched = matched[~matched.index.duplicated(keep="first")]

# # Distance in feet regardless of the CRS's native unit
# matched["distance_ft"] = matched["distance_raw"] * meters_per_unit / 0.3048
# matched = matched.drop(columns=["distance_raw"])

# # Keep the raw nearest segment for debugging, then blank out far-away matches
# matched["nearest_Seg_ID"] = matched["Seg_ID"]
# too_far = matched["distance_ft"] > MAX_DIST_FT
# matched.loc[too_far, "Seg_ID"] = pd.NA

# # Three-way status: match / mismatch / unlabeled
# seg_int = matched["Seg_ID"].astype("Int64")
# lab_int = matched["label"].astype("Int64")
# matched["label_matches"] = (lab_int == seg_int).fillna(False).astype(bool)

# matched["status"] = "mismatch"
# matched.loc[matched["label_matches"], "status"] = "match"
# matched.loc[too_far, "status"] = "unlabeled"


# matched = gpd.sjoin_nearest(
#     points,
#     gdf[["Seg_ID", "geometry"]],
#     how="left",
#     distance_col="distance_m",
# )
# # Equidistant ties can create duplicate rows; keep one row per original point
# matched = matched[~matched.index.duplicated(keep="first")]

# matched["label_matches"] = (
#     matched["label"].astype("Int64") == matched["Seg_ID"].astype("Int64")
# )

to_save = matched.copy()
to_save["geometry_wkt"] = to_save.geometry.to_wkt()
to_save.drop(columns=["geometry"]).to_csv(OUT_CSV, index=False)

mismatches = matched[matched["status"] == "mismatch"]
assigned = matched[matched["status"] != "unlabeled"]

print("Total GPS points:", len(matched))
print(matched["status"].value_counts())
print("Mismatch rate (among assigned points):", len(mismatches) / max(len(assigned), 1))
print(mismatches[["lat", "lon", "label", "Seg_ID", "distance_ft"]])

mismatch_seg_ids = set(mismatches["Seg_ID"].dropna().astype("Int64"))
# # Save matched output (geometry as WKT)
# to_save = matched.copy()
# to_save["geometry_wkt"] = to_save.geometry.to_wkt()
# to_save.drop(columns=["geometry"]).to_csv(OUT_CSV, index=False)
# print(f"Saved matched data to: {OUT_CSV.resolve()}")

# mismatches = matched[~matched["label_matches"].fillna(False)]
# print("Total GPS points:", len(matched))
# print("Matching labels:", int(matched["label_matches"].sum()))
# print("Mismatch rate:", (~matched["label_matches"].fillna(False)).mean())
# print(mismatches[["lat", "lon", "label", "Seg_ID", "distance_m"]])

# mismatch_seg_ids = set(mismatches["Seg_ID"].dropna().astype("Int64"))

# ---------------------------------------------------------------------------
# Prepare lightweight layers for the web map (EPSG:4326)
# Only the columns shown on hover are embedded, which keeps the HTML small.
# ---------------------------------------------------------------------------
segs = gdf[["Seg_ID", "geometry"]].copy().to_crs("EPSG:4326")
segs["geometry"] = segs.geometry.simplify(SIMPLIFY_TOL, preserve_topology=True)
try:
    import shapely
    segs["geometry"] = shapely.set_precision(segs.geometry.values, 1e-6)  # trim coordinate digits
except Exception:
    pass
segs["Seg_ID"] = segs["Seg_ID"].astype("Int64").astype(str)
segs["is_mismatch"] = segs["Seg_ID"].isin({str(s) for s in mismatch_seg_ids})


pts = matched.to_crs("EPSG:4326")[
    ["lat", "lon", "label", "Seg_ID", "nearest_Seg_ID", "distance_ft", "status", "geometry"]
].copy()
pts["lat"] = pts["lat"].round(6)
pts["lon"] = pts["lon"].round(6)
pts["label"] = pts["label"].astype("Int64").astype(str)
pts["Seg_ID"] = pts["Seg_ID"].astype("Int64").astype(str).replace("<NA>", "None")
pts["nearest_Seg_ID"] = pts["nearest_Seg_ID"].astype("Int64").astype(str)
pts["distance_ft"] = pts["distance_ft"].round(1)

# pts = matched.to_crs("EPSG:4326")[
#     ["lat", "lon", "label", "Seg_ID", "distance_m", "label_matches", "geometry"]
# ].copy()
# pts["lat"] = pts["lat"].round(6)
# pts["lon"] = pts["lon"].round(6)
# pts["label"] = pts["label"].astype("Int64").astype(str)
# pts["Seg_ID"] = pts["Seg_ID"].astype("Int64").astype(str)
# pts["distance_m"] = pts["distance_m"].round(2)
# pts["label_matches"] = pts["label_matches"].fillna(False).astype(bool)


print("matched rows:", len(matched))
print("pts rows:", len(pts))
print("pts bounds:", pts.total_bounds)
print("segments bounds:", segs.total_bounds)
print(pts.head())

# ---------------------------------------------------------------------------
# Build the map
# ---------------------------------------------------------------------------
# Use the full combined bounds so the view includes both segments and GPS points.
combined_bounds = None
for g in [segs, pts]:
    if not g.empty:
        b = g.total_bounds
        combined_bounds = b if combined_bounds is None else [
            min(combined_bounds[0], b[0]),
            min(combined_bounds[1], b[1]),
            max(combined_bounds[2], b[2]),
            max(combined_bounds[3], b[3]),
        ]

m = folium.Map(
    tiles=None,
    prefer_canvas=True,
    zoom_control=True,
    control_scale=True,
)

if combined_bounds is not None:
    minx, miny, maxx, maxy = combined_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]])

folium.TileLayer(
    tiles=f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={api_key}",
    attr="© OpenStreetMap contributors © CARTO",
    name="CARTO Voyager",
).add_to(m)

# Segments: draw first so points sit on top.
def seg_style(feature):
    bad = feature["properties"].get("is_mismatch", False)
    return {
        "color": "red" if bad else "#555555",
        "weight": 4 if bad else 2,
        "opacity": 0.9,
        "fillOpacity": 0.0,
    }

folium.GeoJson(
    segs,
    name="Road segments",
    style_function=seg_style,
    highlight_function=lambda f: {"weight": 7, "color": "#1f78ff", "opacity": 1.0},
    tooltip=folium.GeoJsonTooltip(
        fields=["Seg_ID"], aliases=["Segment ID:"], sticky=True
    ),
    smooth_factor=1.5,
    show=True,
).add_to(m)

# Points: draw last so they remain visible on top of segment lines.
point_tooltip = folium.GeoJsonTooltip(
    fields=["lat", "lon", "Seg_ID", "label", "distance_m"],
    aliases=["Lat:", "Lon:", "Snapped segment ID:", "Provided label:", "Distance (m):"],
    sticky=True,
)


from folium.map import CustomPane

CustomPane("points_pane", z_index=650).add_to(m)   # above overlayPane (400)

def add_points(frame, name, color, radius, show=True):
    if frame.empty:
        return
    fg = folium.FeatureGroup(name=name, show=show)
    for row in frame.itertuples():
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=radius,
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            pane="points_pane",
            tooltip=(
                f"Lat: {row.lat}<br>Lon: {row.lon}<br>"
                f"Snapped segment ID: {row.Seg_ID}<br>"
                f"Nearest segment (any distance): {row.nearest_Seg_ID}<br>"
                f"Provided label: {row.label}<br>"
                f"Distance (ft): {row.distance_ft}"
            ),
        ).add_to(fg)
    fg.add_to(m)

add_points(pts[pts["status"] == "match"],     "GPS points (match)",     "#2b8cbe", 7)
add_points(pts[pts["status"] == "mismatch"],  "GPS points (mismatch)",  "red",     8)
add_points(pts[pts["status"] == "unlabeled"], f"GPS points (unlabeled, >{MAX_DIST_FT} ft)", "#999999", 7)

# def add_points(frame, name, color, radius, show=True):
#     if frame.empty:
#         return
#     fg = folium.FeatureGroup(name=name, show=show)
#     for row in frame.itertuples():
#         folium.CircleMarker(
#             location=[row.geometry.y, row.geometry.x],
#             radius=radius,
#             color=color,
#             weight=1,
#             fill=True,
#             fill_color=color,
#             fill_opacity=0.9,
#             pane="points_pane",
#             tooltip=(
#                 f"Lat: {row.lat}<br>Lon: {row.lon}<br>"
#                 f"Snapped segment ID: {row.Seg_ID}<br>"
#                 f"Provided label: {row.label}<br>"
#                 f"Distance (m): {row.distance_m}"
#             ),
#         ).add_to(fg)
#     fg.add_to(m)

# add_points(pts[pts["label_matches"]], "GPS points (match)", "#2b8cbe", 7)
# add_points(pts[~pts["label_matches"]], "GPS points (mismatch)", "red", 8)

# Live cursor lat/lon readout (also useful when hovering over segments)
MousePosition(
    position="bottomleft",
    separator=" | ",
    num_digits=6,
    prefix="Lat | Lon:",
).add_to(m)

# Legend
legend_html = """
<div style="position: fixed; bottom: 30px; right: 10px; z-index: 9999;
            background: white; padding: 8px 12px; border: 1px solid #999;
            border-radius: 4px; font-size: 13px; line-height: 1.6;">
  <span style="color:#555">&#9473;</span> Other segments<br>
  <span style="color:red">&#9473;</span> Mismatched segments<br>
  <span style="color:#2b8cbe">&#9679;</span> GPS points (label matches)<br>
  <span style="color:red">&#9679;</span> GPS points (mismatch)
  <span style="color:#999999">&#9679;</span> Unlabeled (&gt; 30 ft from any segment)
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))

folium.LayerControl(collapsed=False).add_to(m)

m.save(OUT_HTML)
print(f"Saved interactive map to: {OUT_HTML.resolve()}")
print("GPS bounds:", points.total_bounds)
print("Shapefile bounds in EPSG:4326:", gdf.to_crs("EPSG:4326").total_bounds)