import pandas as pd
import folium

csv_path = r"E:\FW_PASER_2026_RAW_DATA\Drive H\Mar_15_gps_snappings_1.csv"
out_path = "gps_snappings_map_v2.html"

# Pick one basemap. "CartoDB positron" is a light street map.
# Use "Esri.WorldImagery" for satellite view.
BASEMAP = "CartoDB positron"

df = pd.read_csv(csv_path)
df = df.dropna(subset=["lat", "lon"])

map_view = folium.Map(
    location=[df["lat"].mean(), df["lon"].mean()],
    zoom_start=13,
    tiles=BASEMAP,
)

for _, row in df.iterrows():
    folium.CircleMarker(
    location=[row["lat"], row["lon"]],
    radius=2,
    color="blue",
    fill=True,
    fill_opacity=0.7,
    ).add_to(map_view)

map_view.save(out_path)
print(f"Saved {out_path} with {len(df)} points")

sindex = road_segments.sindex

for idx, gps_point in tqdm(enumerate(gps_gdf.geometry), total=len(gps_gdf), desc="Snapping"):

    possible_matches_index = list(sindex.intersection(gps_point.buffer(max_distance_units).bounds))
    possible_matches = road_segments.iloc[possible_matches_index]

    if possible_matches.empty:
        road_id = None
        snapped_point = None
    else:
        distances = possible_matches.geometry.distance(gps_point)
        min_distance = distances.min()

        if min_distance > max_distance_units:
            road_id = None
            snapped_point = None
        else:
            subset_label_idx = distances.idxmin()
            closest_row = road_segments.loc[subset_label_idx]
            closest_line = closest_row.geometry

            snapped_point = nearest_points(gps_point, closest_line)[1]
            road_id = closest_row.get("Seg_ID", f"Unknown_{subset_label_idx}")

    csv_rows.append(input_data[idx] + [road_id])
