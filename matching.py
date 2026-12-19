"""Shared map-matching pipeline (emission model + transition model + Viterbi).

Single source of truth for the algorithm and its parameters. Both test1.py
(map + statistics) and test_sample_audit.py (sampling + review) call
`match_gps`, so changing a parameter or the models here changes both.

    from matching import match_gps
    result = match_gps("my_points.csv")
    result.matched      # GeoDataFrame, one row per GPS point (EPSG:4326)
    result.gdf          # road segments as read from the shapefile
    result.cand_full    # every scored (point, segment) pair
    result.cand         # top-K candidates that went into Viterbi
    result.keep_idx     # pt_idx values sent to the HMM
"""
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

from emission import EmissionModel, point_headings
from transition import TransitionModel

# ---------------------------------------------------------------------------
# Parameters -- tune the algorithm HERE
# ---------------------------------------------------------------------------
MAX_DIST_FT = 31        # beyond this, a point is "unlabeled"
MAX_DIST_M = MAX_DIST_FT * 0.3048
SIGMA = 8.0             # expected GPS error (m)
SEARCH_RADIUS_M = 4 * SIGMA   # candidate segments considered per point
MAX_CANDIDATES = 5      # per point, after scoring all within SEARCH_RADIUS_M
DELTA_TIME = 5          # s; older previous points are ignored for heading
MIN_MOVE_M = 1.0        # m; below this, bearing is jitter, so ignore it
SIGMA_HEADING = 30.0    # deg
DIRECTED = False        # False: segment direction is ambiguous (two-way roads)
W_DISTANCE = 1.0
W_HEADING = 1.5
BETA = 20.0             # transition model: tolerated |network - GPS| distance (m)
SNAP_TOL = 5.0          # transition model: endpoints closer than this are one node (m)
MAX_GAP_S = 30          # Viterbi chain restarts after a time gap larger than this

ZIP_PATH = Path(__file__).resolve().with_name("FW_2026_shapefile-20261015T171206Z-1-001.zip")


@dataclass
class MatchResult:
    matched: gpd.GeoDataFrame
    gdf: gpd.GeoDataFrame
    cand_full: pd.DataFrame
    cand: pd.DataFrame
    keep_idx: pd.Index


def load_segments(zip_path=ZIP_PATH, verbose=False):
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        shp_name = next((n for n in zf.namelist() if n.lower().endswith(".shp")), None)
        if shp_name is None:
            raise ValueError(f"No .shp file found in {zip_path}")
        with tempfile.TemporaryDirectory() as tmpdir:
            zf.extractall(tmpdir)
            gdf = gpd.read_file(Path(tmpdir) / shp_name)
    if verbose:
        print("Number of features:", len(gdf))
        print("Shapefile CRS:", gdf.crs)
        print("Geometry types:", gdf.geometry.geom_type.unique())
    return gdf


def match_gps(csv_path, zip_path=ZIP_PATH, gdf=None, verbose=True):
    """Run the full pipeline on a GPS CSV (lon, lat, timestamp[unix s], label)."""
    # ---- load data --------------------------------------------------------
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    if "label" not in df.columns:
        df["label"] = np.nan
    if verbose:
        print(df["timestamp"].head())

    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    if gdf is None:
        gdf = load_segments(zip_path, verbose=verbose)

    # ---- emission scoring -------------------------------------------------
    emission = EmissionModel(sigma=SIGMA, sigma_heading=SIGMA_HEADING, directed=DIRECTED,
                             w_distance=W_DISTANCE, w_heading=W_HEADING)

    metric_crs = gdf.estimate_utm_crs()
    segs_m = gdf[["Seg_ID", "geometry"]].to_crs(metric_crs).reset_index(drop=True)
    pts_m = points.to_crs(metric_crs).reset_index(drop=True)

    pt_geoms = pts_m.geometry.to_numpy()
    seg_geoms = segs_m.geometry.to_numpy()

    pt_heading = point_headings(pts_m, DELTA_TIME, MIN_MOVE_M)

    # All segments within radius -> score all (vectorized) -> keep top-K for Viterbi
    cand_full = EmissionModel.build_candidates(pt_geoms, seg_geoms, SEARCH_RADIUS_M)
    cand_full = emission.score_candidates(cand_full, pt_geoms, seg_geoms, pt_heading.to_numpy())
    cand_full["Seg_ID"] = segs_m["Seg_ID"].to_numpy()[cand_full["seg_idx"].to_numpy()]
    # Nearest-segment distance per point (over all candidates, before top-K).
    # Points with no candidate inside SEARCH_RADIUS_M never appear in cand_full,
    # so they are excluded automatically.
    nearest_dist_m = cand_full.groupby("pt_idx")["dist_m"].min()
    keep_idx = nearest_dist_m.index[nearest_dist_m <= MAX_DIST_M]
    if verbose:
        print(f"Points sent to HMM: {len(keep_idx)} / {len(pts_m)} "
              f"({len(pts_m) - len(keep_idx)} excluded, > {MAX_DIST_FT} ft from nearest segment)")

    # Only candidates of kept points go to top-K / Viterbi
    cand_hmm = cand_full[cand_full["pt_idx"].isin(keep_idx)]
    cand = EmissionModel.top_k(cand_hmm, k=MAX_CANDIDATES)

    # ---- transition model + Viterbi ---------------------------------------
    trans = TransitionModel(segs_m, beta=BETA, snap_tol=SNAP_TOL)

    # Time-ordered sequence containing only the kept points
    order = pts_m["timestamp"].sort_values(kind="stable").index
    order = order[order.isin(keep_idx)]

    path = trans.viterbi(
        cand,
        pts_xy=np.column_stack([pts_m.geometry.x, pts_m.geometry.y]),
        order=order,
        timestamps=pts_m["timestamp"],
        max_gap_s=MAX_GAP_S,
    ).set_index("pt_idx")

    # ---- assemble per-point results ---------------------------------------
    # Best candidate per point = highest emission score
    best = cand.merge(path.reset_index(), on=["pt_idx", "seg_idx"]).set_index("pt_idx")
    emit_best = cand_full.loc[cand_full.groupby("pt_idx")["emission"].idxmax()].set_index("pt_idx")
    closest = cand_full.loc[cand_full.groupby("pt_idx")["dist_m"].idxmin()].set_index("pt_idx")

    matched = points.copy().reset_index(drop=True)
    matched["pt_heading"] = pt_heading.values

    matched["closest_Seg_ID"] = closest["Seg_ID"].reindex(matched.index)
    matched["nearest_Seg_ID"] = best["Seg_ID"].reindex(matched.index)
    matched["emission_Seg_ID"] = emit_best["Seg_ID"].reindex(matched.index)
    matched["distance_ft"] = best["dist_m"].reindex(matched.index) / 0.3048
    matched["excluded_from_hmm"] = ~matched.index.isin(keep_idx)
    matched.loc[matched["excluded_from_hmm"], "distance_ft"] = (
        closest["dist_m"].reindex(matched.index)[matched["excluded_from_hmm"]] / 0.3048
    )

    matched["emission"] = best["emission"].reindex(matched.index)
    matched["emission_matches_closest"] = (
        matched["nearest_Seg_ID"].astype("Int64") == matched["closest_Seg_ID"].astype("Int64")
    ).fillna(False).astype(bool)
    matched["emission_diff_from_closest"] = (~matched["emission_matches_closest"]).astype(bool)
    matched["Seg_ID"] = matched["nearest_Seg_ID"]

    too_far = matched["Seg_ID"].isna() | (matched["distance_ft"] > MAX_DIST_FT)
    matched.loc[too_far, "Seg_ID"] = pd.NA

    # Three-way status: match / mismatch / unlabeled
    seg_int = matched["Seg_ID"].astype("Int64")
    lab_int = matched["label"].astype("Int64")
    matched["label_matches"] = (lab_int == seg_int).fillna(False).astype(bool)

    matched["status"] = "mismatch"
    matched.loc[matched["label_matches"], "status"] = "match"
    matched.loc[too_far, "status"] = "unlabeled"

    return MatchResult(matched=matched, gdf=gdf, cand_full=cand_full, cand=cand, keep_idx=keep_idx)