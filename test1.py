import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import MousePosition
from folium.map import CustomPane
from dotenv import load_dotenv
import shapely 

from emission import EmissionModel
from transition import TransitionModel
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_DIST_FT = 30        # beyond this, a point is "unlabeled"
SEARCH_RADIUS_M = 50.0    # candidate segments considered per point
SIGMA = 8.0
SIMPLIFY_TOL = 0.00001
DELTA_TIME = 5          # s; older previous points are ignored for heading
MIN_MOVE_M = 1.0        # m; below this, bearing is jitter, so ignore it
SIGMA_HEADING = 30.0    # deg
DIRECTED = False        # False: segment direction is ambiguous (two-way roads)
W_DISTANCE = 1.0
W_HEADING = 3.0

CSV_PATH = "Feb_27_Mar_16_gps_snappings_6.csv"
# CSV_PATH = "Apr_12_AND_Apr_13_gps_snappings_1.csv"
# CSV_PATH = "Mar_15_gps_snappings_1.csv"
# CSV_PATH = "Mar_18_Mar_29_gps_snappings_1.csv"
ZIP_PATH = Path(__file__).resolve().with_name("FW_2026_shapefile-20261015T171206Z-1-001.zip")
OUT_HTML = Path("gps_map.html")
OUT_CSV = Path("matched_points_with_segments.csv")
OUT_CANDIDATES_CSV = Path("emission_candidates.csv")   # every point/segment pair + score
if not ZIP_PATH.exists():
    raise FileNotFoundError(f"ZIP file not found: {ZIP_PATH}")

#configuring the map background 
load_dotenv()
import os
api_key = os.getenv("CARTO_API_KEY")

#initalize emission model 
emission = EmissionModel(sigma=SIGMA, sigma_heading=SIGMA_HEADING, directed=DIRECTED, w_distance=W_DISTANCE, w_heading=W_HEADING)

#----------------------------------------------------------------------------
#helper functions for adding heading information to emission model and map
#----------------------------------------------------------------------------

def bearing_deg(dx, dy):
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0   # 0 = north, clockwise

def point_headings(pts_m, delta_time, min_move_m):
    """Bearing prev->current, NaN where unavailable."""
    s = pts_m.sort_values("timestamp", kind="stable")   # add groupby("trip_id") if you have one
    dx, dy = s.geometry.x.diff(), s.geometry.y.diff()
    dt = s["timestamp"].diff().dt.total_seconds()
    ok = (dt > 0) & (dt <= delta_time) & (np.hypot(dx, dy) >= min_move_m)
    h = pd.Series(bearing_deg(dx, dy), index=s.index).where(ok)
    return h.reindex(pts_m.index)

def segment_bearing_at_point(seg_geoms, pt_geoms, half_window=2.0):
    """Local direction of each segment at the point nearest to pt (vectorized)."""
    pos = shapely.line_locate_point(seg_geoms, pt_geoms)
    length = shapely.length(seg_geoms)
    a = shapely.line_interpolate_point(seg_geoms, np.maximum(pos - half_window, 0))
    b = shapely.line_interpolate_point(seg_geoms, np.minimum(pos + half_window, length))
    return bearing_deg(shapely.get_x(b) - shapely.get_x(a),
                       shapely.get_y(b) - shapely.get_y(a))

#---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
print(df["timestamp"].head())

points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["lon"], df["lat"]),
    crs="EPSG:4326",
)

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

# ---------------------------------------------------------------------------
# Emission-only matching (per point, no sequence/transition model)
# ---------------------------------------------------------------------------
metric_crs = gdf.estimate_utm_crs()
segs_m = gdf[["Seg_ID", "geometry"]].to_crs(metric_crs).reset_index(drop=True)
pts_m = points.to_crs(metric_crs).reset_index(drop=True)

# Candidate generation: every segment within SEARCH_RADIUS_M of each point
buf = pts_m[["geometry"]].copy()
buf["geometry"] = buf.geometry.buffer(SEARCH_RADIUS_M)
cand = gpd.sjoin(buf, segs_m, how="inner", predicate="intersects")
cand = cand.rename_axis("pt_idx").reset_index()
cand = cand.rename(columns={"index_right": "seg_idx"})[["pt_idx", "seg_idx", "Seg_ID"]]

# Exact point-to-segment distance (meters)
p_geom = gpd.GeoSeries(pts_m.geometry.loc[cand["pt_idx"]].values, crs=metric_crs)
s_geom = gpd.GeoSeries(segs_m.geometry.loc[cand["seg_idx"]].values, crs=metric_crs)
cand["dist_m"] = p_geom.distance(s_geom, align=False).values

# # Emission score for each candidate
# cand["emission"] = [emission_score(d) for d in cand["dist_m"]]
pt_heading = point_headings(pts_m, DELTA_TIME, MIN_MOVE_M)
cand["pt_heading"]  = pt_heading.loc[cand["pt_idx"]].values
cand["seg_heading"] = segment_bearing_at_point(s_geom.to_numpy(), p_geom.to_numpy())

d_m   = cand["dist_m"].values
pt_h  = cand["pt_heading"].values
seg_h = cand["seg_heading"].values

cand["heading_diff"]     = emission.angle_diff(pt_h, seg_h)
cand["emission_dist"]    = emission.log_probability(d_m)
cand["emission_heading"] = emission.log_probability_heading(pt_h, seg_h)
cand["emission"]         = emission.log_probability_total(d_m, pt_h, seg_h)

cand["offset"] = shapely.line_locate_point(s_geom.to_numpy(), p_geom.to_numpy())

trans = TransitionModel(segs_m, beta=20.0, snap_tol=1.0)
order = pts_m["timestamp"].sort_values(kind="stable").index
path = trans.viterbi(
    cand,
    pts_xy=np.column_stack([pts_m.geometry.x, pts_m.geometry.y]),
    order=order,
    timestamps=pts_m["timestamp"],
    max_gap_s=30,
).set_index("pt_idx")

cand.to_csv(OUT_CANDIDATES_CSV, index=False)


# Best candidate per point = highest emission score
best = cand.merge(path.reset_index(), on=["pt_idx", "seg_idx"]).set_index("pt_idx")
emit_best = cand.loc[cand.groupby("pt_idx")["emission"].idxmax()].set_index("pt_idx")
closest = cand.loc[cand.groupby("pt_idx")["dist_m"].idxmin()].set_index("pt_idx")

matched = points.copy().reset_index(drop=True)
matched["pt_heading"] = pt_heading.values

matched["closest_Seg_ID"] = closest["Seg_ID"].reindex(matched.index)
matched["nearest_Seg_ID"] = best["Seg_ID"].reindex(matched.index)
matched["emission_Seg_ID"] = emit_best["Seg_ID"].reindex(matched.index)
matched["distance_ft"] = best["dist_m"].reindex(matched.index) / 0.3048
matched["emission"] = best["emission"].reindex(matched.index)
matched["emission_matches_closest"] = (
    matched["nearest_Seg_ID"].astype("Int64") == matched["closest_Seg_ID"].astype("Int64")
).fillna(False).astype(bool)
matched["emission_diff_from_closest"] = (~matched["emission_matches_closest"]).astype(bool)
matched["Seg_ID"] = matched["nearest_Seg_ID"]

too_far = matched["Seg_ID"].isna() | (matched["distance_ft"] > MAX_DIST_FT)
# matched.loc[too_far, "Seg_ID"] = pd.NA

# Three-way status: match / mismatch / unlabeled
seg_int = matched["Seg_ID"].astype("Int64")
lab_int = matched["label"].astype("Int64")
matched["label_matches"] = (lab_int == seg_int).fillna(False).astype(bool)

matched["status"] = "mismatch"
matched.loc[matched["label_matches"], "status"] = "match"
matched.loc[too_far, "status"] = "unlabeled"

to_save = matched.copy()
to_save["geometry_wkt"] = to_save.geometry.to_wkt()
to_save.drop(columns=["geometry"]).to_csv(OUT_CSV, index=False)

mismatches = matched[matched["status"] == "mismatch"]
assigned = matched[matched["status"] != "unlabeled"]

print("Total GPS points:", len(matched))
print(matched["status"].value_counts())
print("Mismatch rate (among assigned points):", len(mismatches) / max(len(assigned), 1))
print(mismatches[["lat", "lon", "label", "Seg_ID", "distance_ft", "emission"]])

mismatch_seg_ids = set(mismatches["Seg_ID"].dropna().astype("Int64"))
emission_diff_seg_ids = set(
    matched.loc[~matched["emission_matches_closest"], "nearest_Seg_ID"].dropna().astype("Int64")
)

# ---------------------------------------------------------------------------
# Prepare lightweight layers for the web map (EPSG:4326)
# ---------------------------------------------------------------------------
segs = gdf[["Seg_ID", "geometry"]].copy().to_crs("EPSG:4326")
segs["geometry"] = segs.geometry.simplify(SIMPLIFY_TOL, preserve_topology=True)
try:
    segs["geometry"] = shapely.set_precision(segs.geometry.values, 1e-6)
except Exception:
    pass
segs["Seg_ID"] = segs["Seg_ID"].astype("Int64").astype(str)
segs["is_mismatch"] = segs["Seg_ID"].isin({str(s) for s in mismatch_seg_ids})
segs["is_emission_diff"] = segs["Seg_ID"].isin({str(s) for s in emission_diff_seg_ids})


pts = matched.to_crs("EPSG:4326")[
    ["lat", "lon", "label", "Seg_ID", "nearest_Seg_ID", "emission_Seg_ID", "distance_ft",
     "emission", "status", "geometry", "timestamp", "pt_heading"]
].copy()
pts["timestamp"] = pts["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
pts["pt_heading"] = pts["pt_heading"].round(1)
pts["lat"] = pts["lat"].round(6)
pts["lon"] = pts["lon"].round(6)
pts["label"] = pts["label"].astype("Int64").astype(str)
pts["Seg_ID"] = pts["Seg_ID"].astype("Int64").astype(str).replace("<NA>", "None")
pts["nearest_Seg_ID"] = pts["nearest_Seg_ID"].astype("Int64").astype(str).replace("<NA>", "None")
pts["distance_ft"] = pts["distance_ft"].round(1)
pts["emission"] = pts["emission"].round(3)
pts["emission_Seg_ID"] = pts["emission_Seg_ID"].astype("Int64").astype(str).replace("<NA>", "None")
print("pts bounds:", pts.total_bounds)
print("segments bounds:", segs.total_bounds)

# ---------------------------------------------------------------------------
# Build the map
# ---------------------------------------------------------------------------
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

m = folium.Map(tiles=None, prefer_canvas=True, zoom_control=True, control_scale=True)

if combined_bounds is not None:
    minx, miny, maxx, maxy = combined_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]])

folium.TileLayer(
    tiles=f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={api_key}",
    attr="© OpenStreetMap contributors © CARTO",
    name="CARTO Voyager",
).add_to(m)


def seg_style(feature):
    bad = feature["properties"].get("is_mismatch", False)
    emission_diff = feature["properties"].get("is_emission_diff", False)
    if emission_diff:
        color = "orange"
        weight = 5
    elif bad:
        color = "red"
        weight = 4
    else:
        color = "#555555"
        weight = 2
    return {
        "color": color,
        "weight": weight,
        "opacity": 0.9,
        "fillOpacity": 0.0,
    }


folium.GeoJson(
    segs,
    name="Road segments",
    style_function=seg_style,
    highlight_function=lambda f: {"weight": 7, "color": "#1f78ff", "opacity": 1.0},
    tooltip=folium.GeoJsonTooltip(fields=["Seg_ID"], aliases=["Segment ID:"], sticky=True),
    smooth_factor=1.5,
    show=True,
).add_to(m)

CustomPane("points_pane", z_index=650).add_to(m)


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
                f"Viterbi segment: {row.nearest_Seg_ID}<br>"
                f"Emission-only segment: {row.emission_Seg_ID}<br>"
                f"Provided label: {row.label}<br>"
                f"Final assigned segment: {row.Seg_ID}<br>"
                f"Distance (ft): {row.distance_ft}<br>"
                f"Emission score: {row.emission}<br>"
                f"Point heading: {row.pt_heading}<br>"
                f"Timestamp: {row.timestamp}"
            ),
        ).add_to(fg)
    fg.add_to(m)

add_points(pts[pts["status"] == "match"],     "GPS points (Viterbi = label)",   "#2b8cbe", 5)
add_points(pts[pts["status"] == "mismatch"],  "GPS points (Viterbi ≠ label)",   "purple",  5)
add_points(pts[pts["status"] == "unlabeled"], f"GPS points (no Viterbi label, >{MAX_DIST_FT} ft)", "#999999", 5)

MousePosition(position="bottomleft", separator=" | ", num_digits=6, prefix="Lat | Lon:").add_to(m)

legend_html = f"""
<div style="position: fixed; bottom: 30px; right: 10px; z-index: 9999;
            background: white; padding: 8px 12px; border: 1px solid #999;
            border-radius: 4px; font-size: 13px; line-height: 1.6;">
  <span style="color:#555">&#9473;</span> Other segments<br>
  <span style="color:red">&#9473;</span> Segments with a Viterbi/label mismatch<br>
  <span style="color:orange">&#9473;</span> Viterbi picked a non-closest segment<br>
  <span style="color:#2b8cbe">&#9679;</span> Viterbi label matches provided label<br>
  <span style="color:purple">&#9679;</span> Viterbi label differs from provided label<br>
  <span style="color:#999999">&#9679;</span> No Viterbi label (&gt; {MAX_DIST_FT} ft from any segment)
</div>
"""

m.get_root().html.add_child(folium.Element(legend_html))
folium.LayerControl(collapsed=False).add_to(m)

m.save(OUT_HTML)
print(f"Saved interactive map to: {OUT_HTML.resolve()}")