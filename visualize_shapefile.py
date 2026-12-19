import argparse
import os
from pathlib import Path

import pandas as pd
import folium
from folium.plugins import MousePosition
from folium.map import CustomPane
from dotenv import load_dotenv
import shapely

# The algorithm and ALL its parameters (SIGMA, BETA, MAX_DIST_FT, ...) live in matching.py
from matching import match_gps, MAX_DIST_FT, ZIP_PATH

# ---------------------------------------------------------------------------
# Config (map / output only)
# ---------------------------------------------------------------------------
SIMPLIFY_TOL = 0.00001

# Used when no CSV is given on the command line
DEFAULT_CSV_PATH = "Feb_27_Mar_16_gps_snappings_6.csv"
# DEFAULT_CSV_PATH = "Apr_12_AND_Apr_13_gps_snappings_1.csv"
# DEFAULT_CSV_PATH = "Mar_15_gps_snappings_1.csv"
# DEFAULT_CSV_PATH = "Mar_18_Mar_29_gps_snappings_1.csv"

parser = argparse.ArgumentParser(description="Match GPS points to road segments and build an interactive map.")
parser.add_argument("csv", nargs="?", default=DEFAULT_CSV_PATH,
                    help=f"GPS points CSV (default: {DEFAULT_CSV_PATH})")
args = parser.parse_args()
CSV_PATH = args.csv
if not Path(CSV_PATH).is_file():
    raise SystemExit(f"GPS CSV not found: {CSV_PATH}")

OUT_HTML = Path("gps_map.html")
OUT_CSV = Path("matched_points_with_segments.csv")
OUT_CANDIDATES_CSV = Path("emission_candidates.csv")   # every point/segment pair + score

#configuring the map background
load_dotenv()
api_key = os.getenv("CARTO_API_KEY")

# ---------------------------------------------------------------------------
# Run the matching pipeline (load data, emission scoring, Viterbi, statuses)
# ---------------------------------------------------------------------------
result = match_gps(CSV_PATH, ZIP_PATH)
matched = result.matched
gdf = result.gdf
cand_full = result.cand_full
cand = result.cand
keep_idx = result.keep_idx

cand.to_csv(OUT_CANDIDATES_CSV, index=False)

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

# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
provided_label_present = matched["label"].notna()
originally_labeled = matched.loc[provided_label_present].copy()

mismatch_mask = (
    provided_label_present
    & matched["Seg_ID"].notna()
    & ~matched["label_matches"]
)
mismatch_count = int(mismatch_mask.sum())
mismatch_pct_originally_labeled = (
    mismatch_count / len(originally_labeled) * 100 if len(originally_labeled) else 0.0
)

viterbi_assigned_count = int(matched["Seg_ID"].notna().sum())
previously_nan_assigned_count = int(
    (matched["Seg_ID"].notna() & matched["label"].isna()).sum()
)
stat4_numerator = mismatch_count + previously_nan_assigned_count
stat4_pct_assigned = (
    stat4_numerator / viterbi_assigned_count * 100
    if viterbi_assigned_count else 0.0
)

no_viterbi_count = int(matched["Seg_ID"].isna().sum())
no_viterbi_pct = no_viterbi_count / len(matched) * 100 if len(matched) else 0.0
points_with_candidates = set(cand_full["pt_idx"].unique())
no_candidate_count = int(sum(idx not in points_with_candidates for idx in range(len(matched))))
no_candidate_pct = no_candidate_count / len(matched) * 100 if len(matched) else 0.0

originally_unlabeled_count = int((~provided_label_present).sum())
originally_unlabeled_pct = (
    originally_unlabeled_count / len(matched) * 100 if len(matched) else 0.0
)

print("\n--- Summary statistics ---")
print(f"1. Viterbi label differs from provided label: "
      f"{mismatch_count} / {len(originally_labeled)} originally labeled points "
      f"({mismatch_pct_originally_labeled:.2f}%)")
print(f"2. Points with no Viterbi label: {no_viterbi_count} / {len(matched)} "
      f"({no_viterbi_pct:.2f}%)")
print(f"   Points with no candidate road segments: {no_candidate_count} / {len(matched)} "
      f"({no_candidate_pct:.2f}%)")
print(f"3. Originally unlabeled points (provided label missing): "
      f"{originally_unlabeled_count} / {len(matched)} "
      f"({originally_unlabeled_pct:.2f}%)")
print(f"4. Viterbi mismatches incl. originally unlabeled: "
      f"({mismatch_count} differing originally-labeled points + "
      f"{previously_nan_assigned_count} originally-unlabeled points) / "
      f"{viterbi_assigned_count} Viterbi-labeled points "
      f"= {stat4_numerator} / {viterbi_assigned_count} "
      f"({stat4_pct_assigned:.2f}%)")