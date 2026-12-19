"""Vectorized emission model for HMM map matching.

Everything operates on arrays of (point, segment) candidate pairs, so one call
scores every candidate for every GPS point. No Python loops over candidates.

log P(obs | segment) = w_distance * log P(distance) + w_heading * log P(heading)

Normalisation constants are dropped on purpose: within a time step they are the
same for every candidate, so they cancel in Viterbi. An unknown heading
contributes 0 (neutral) to every candidate of that point.
"""
import numpy as np
import pandas as pd
import shapely

W_DISTANCE = 1.0
W_HEADING = 2.0


# ---------------------------------------------------------------------------
# Geometry helpers (vectorized, metric CRS expected)
# ---------------------------------------------------------------------------
def bearing_deg(dx, dy):
    """0 = north, clockwise."""
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0


def point_headings(pts_m, delta_time, min_move_m, group_col=None):
    """Bearing previous->current point, NaN where unavailable.

    pts_m: GeoDataFrame (metric CRS) with a datetime 'timestamp' column.
    group_col: e.g. 'trip_id' so headings are not computed across trips.
    """
    s = pts_m.sort_values("timestamp", kind="stable")
    x, y, t = s.geometry.x, s.geometry.y, s["timestamp"]
    if group_col is not None:
        g = s[group_col]
        dx, dy = x.groupby(g).diff(), y.groupby(g).diff()
        dt = t.groupby(g).diff().dt.total_seconds()
    else:
        dx, dy, dt = x.diff(), y.diff(), t.diff().dt.total_seconds()
    ok = (dt > 0) & (dt <= delta_time) & (np.hypot(dx, dy) >= min_move_m)
    h = pd.Series(bearing_deg(dx, dy), index=s.index).where(ok)
    return h.reindex(pts_m.index)


def segment_bearing_at_point(seg_geoms, pt_geoms, half_window=2.0):
    """Local direction of each segment at the point nearest to its paired point.
    Returns NaN where the window has zero length."""
    pos = shapely.line_locate_point(seg_geoms, pt_geoms)
    length = shapely.length(seg_geoms)
    a = shapely.line_interpolate_point(seg_geoms, np.maximum(pos - half_window, 0.0))
    b = shapely.line_interpolate_point(seg_geoms, np.minimum(pos + half_window, length))
    dx = shapely.get_x(b) - shapely.get_x(a)
    dy = shapely.get_y(b) - shapely.get_y(a)
    h = bearing_deg(dx, dy)
    return np.where(np.hypot(dx, dy) < 1e-9, np.nan, h)


# ---------------------------------------------------------------------------
class EmissionModel:
    def __init__(self, sigma=10.0, sigma_heading=30.0, directed=False,
                 w_distance=W_DISTANCE, w_heading=W_HEADING,
                 heading_half_window=2.0):
        """
        sigma: expected GPS error (m).
        sigma_heading: heading tolerance (deg).
        directed: False -> segment direction ambiguous, angle diff folded into [0, 90].
        """
        self.sigma = sigma
        self.sigma_heading = sigma_heading
        self.directed = directed
        self.w_distance = w_distance
        self.w_heading = w_heading
        self.heading_half_window = heading_half_window

    # ------------------------- candidate generation -----------------------
    @staticmethod
    def build_candidates(pts_geoms, seg_geoms, radius):
        """All (point, segment) pairs within `radius` metres.

        pts_geoms / seg_geoms: arrays of shapely geometries (metric CRS).
        Row position == pt_idx / seg_idx.
        """
        tree = shapely.STRtree(seg_geoms)
        pt_idx, seg_idx = tree.query(pts_geoms, predicate="dwithin", distance=radius)
        cand = pd.DataFrame({"pt_idx": pt_idx, "seg_idx": seg_idx})
        return cand.sort_values(["pt_idx", "seg_idx"], kind="stable").reset_index(drop=True)

    # ----------------------------- components -----------------------------
    def log_probability(self, distance):
        """log P(distance | segment), unnormalised Gaussian."""
        distance = np.asarray(distance, dtype=float)
        return -0.5 * (distance / self.sigma) ** 2

    def angle_diff(self, point_heading, seg_heading):
        d = np.abs(np.asarray(point_heading, dtype=float)
                   - np.asarray(seg_heading, dtype=float)) % 360.0
        d = np.where(d > 180, 360 - d, d)
        return d if self.directed else np.minimum(d, 180 - d)

    def log_probability_heading(self, point_heading, seg_heading):
        """log P(heading | segment). NaN on either side -> 0 (no information)."""
        diff = self.angle_diff(point_heading, seg_heading)
        return np.where(np.isnan(diff), 0.0, -0.5 * (diff / self.sigma_heading) ** 2)

    def log_probability_total(self, distance, point_heading, seg_heading):
        return (self.w_distance * self.log_probability(distance)
                + self.w_heading * self.log_probability_heading(point_heading, seg_heading))

    # ------------------------- batch scoring (main API) --------------------
    def score_candidates(self, cand, pts_geoms, seg_geoms, pt_heading):
        """Score every candidate pair in one vectorized pass.

        cand: DataFrame with pt_idx, seg_idx.
        pts_geoms: array of Points, positioned by pt_idx.
        seg_geoms: array of LineStrings, positioned by seg_idx.
        pt_heading: array/Series of point headings (deg, NaN if unknown), by pt_idx.

        Returns a copy of cand with: dist_m, offset, pt_heading, seg_heading,
        heading_diff, emission_dist, emission_heading, emission.
        """
        pts_geoms = np.asarray(pts_geoms)
        seg_geoms = np.asarray(seg_geoms)
        pt_h_all = np.asarray(pt_heading, dtype=float)

        pi = cand["pt_idx"].to_numpy()
        si = cand["seg_idx"].to_numpy()
        p, s = pts_geoms[pi], seg_geoms[si]

        out = cand.copy()
        out["dist_m"] = shapely.distance(p, s)
        out["offset"] = shapely.line_locate_point(s, p)
        out["pt_heading"] = pt_h_all[pi]
        out["seg_heading"] = segment_bearing_at_point(s, p, self.heading_half_window)

        d, ph, sh = out["dist_m"].to_numpy(), out["pt_heading"].to_numpy(), out["seg_heading"].to_numpy()
        out["heading_diff"] = self.angle_diff(ph, sh)
        out["emission_dist"] = self.log_probability(d)
        out["emission_heading"] = self.log_probability_heading(ph, sh)
        out["emission"] = self.log_probability_total(d, ph, sh)
        return out

    @staticmethod
    def top_k(cand, k=5, by="emission"):
        """Keep the k best-scoring candidates per point (all of them if fewer).

        Score all candidates first (cheap), then prune before the transition
        model, which is where the cost is (roughly k^2 per time step).
        """
        return (cand.sort_values(["pt_idx", by], ascending=[True, False], kind="stable")
                    .groupby("pt_idx", sort=False)
                    .head(k)
                    .sort_values(["pt_idx", "seg_idx"], kind="stable")
                    .reset_index(drop=True))

    def calculate(self, gps_point, road_geometry, point_heading=np.nan):
        """Single-pair convenience wrapper around the vectorized path."""
        p = np.array([gps_point], dtype=object)
        s = np.array([road_geometry], dtype=object)
        cand = pd.DataFrame({"pt_idx": [0], "seg_idx": [0]})
        return float(self.score_candidates(cand, p, s, [point_heading])["emission"].iloc[0])