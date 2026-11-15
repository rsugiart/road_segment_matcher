"""
HMM map matcher (Viterbi) that uses timestamps to resolve ambiguous points,
e.g. points in the middle of an intersection.

States     : candidate road segments near each GPS point (+ an "off-road" state)
Emission   : Gaussian on GPS-to-segment distance (your EmissionModel)
Transition : combines
               1. route-vs-straight-line distance consistency (Newson & Krumm)
               2. implied speed from timestamps (route_dist / dt)
               3. a switch penalty for changing segments, which relaxes as dt grows
               4. heading agreement between the direction of travel and the segment

Why this fixes intersections: at the middle of an intersection the emission
probabilities for the horizontal and vertical segments are nearly equal. The
transition terms break the tie: staying on the previous segment costs nothing,
switching costs a penalty, and the direction of motion (prev point -> this point)
must agree with the segment's bearing.

All geometry must be in a projected CRS with METERS. Use to_meters() below.
"""
import heapq
from collections import defaultdict

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge

from emission import EmissionModel  # the class you posted

OFFROAD = -1


def to_meters(gdf):
    """Reproject to a metric CRS (UTM estimate) so distances are in meters."""
    return gdf.to_crs(gdf.estimate_utm_crs())


def _as_line(geom):
    if isinstance(geom, MultiLineString):
        geom = linemerge(geom)
        if isinstance(geom, MultiLineString):  # still disjoint: take longest part
            geom = max(geom.geoms, key=lambda g: g.length)
    return geom


class HMMMapMatcher:
    def __init__(
        self,
        segments,                     # GeoDataFrame in meters with seg_id_col + geometry
        seg_id_col="Seg_ID",
        emission=None,
        search_radius=30.0,           # m, candidate search radius
        max_candidates=8,
        beta=15.0,                    # m, tolerance for |route - straight-line| distance
        switch_penalty=3.0,           # nats, cost of changing segment (at small dt)
        switch_tau=30.0,              # s, penalty decays as exp(-dt/tau) for long gaps
        heading_weight=3.0,           # nats, strength of heading agreement term
        min_move=4.0,                 # m, ignore heading if the GPS barely moved
        max_speed=35.0,               # m/s (~78 mph), soft cap on implied speed
        offroad_penalty=6.0,          # nats, cost to enter/leave the off-road state
        max_gap=120.0,                # s, break the trip into independent chunks
        snap_tol=0.5,                 # m, endpoints within this are treated as connected
        route_cutoff=800.0,           # m, max route search distance
    ):
        self.emission = emission or EmissionModel(sigma=8.0)
        self.seg_id_col = seg_id_col
        self.search_radius = search_radius
        self.max_candidates = max_candidates
        self.beta = beta
        self.switch_penalty = switch_penalty
        self.switch_tau = switch_tau
        self.heading_weight = heading_weight
        self.min_move = min_move
        self.max_speed = max_speed
        self.offroad_penalty = offroad_penalty
        self.max_gap = max_gap
        self.snap_tol = snap_tol
        self.route_cutoff = route_cutoff

        self.segs = segments.reset_index(drop=True).copy()
        self.segs["geometry"] = self.segs.geometry.apply(_as_line)
        self.lines = list(self.segs.geometry)
        self.seg_ids = self.segs[seg_id_col].to_numpy()
        self.lengths = np.array([l.length for l in self.lines])
        self.sindex = self.segs.sindex
        self._build_graph()
        self._sp_cache = {}

    # ------------------------------------------------------------------ graph
    def _node(self, xy):
        t = self.snap_tol
        return (round(xy[0] / t), round(xy[1] / t))

    def _build_graph(self):
        self.G = nx.Graph()
        self.seg_nodes = []
        for i, line in enumerate(self.lines):
            a = self._node(line.coords[0])
            b = self._node(line.coords[-1])
            self.seg_nodes.append((a, b))
            w = self.lengths[i]
            if self.G.has_edge(a, b):
                w = min(w, self.G[a][b]["weight"])
            self.G.add_edge(a, b, weight=w)

    def _sp_from(self, node):
        if node not in self._sp_cache:
            self._sp_cache[node] = nx.single_source_dijkstra_path_length(
                self.G, node, cutoff=self.route_cutoff, weight="weight"
            )
        return self._sp_cache[node]

    def _route_dist(self, ci, cj):
        """Shortest travel distance between two projected positions (m)."""
        si, oi = ci["seg"], ci["off"]
        sj, oj = cj["seg"], cj["off"]
        if si == sj:
            return abs(oi - oj)
        ai, bi = self.seg_nodes[si]
        aj, bj = self.seg_nodes[sj]
        best = np.inf
        for ni, di in ((ai, oi), (bi, self.lengths[si] - oi)):
            sp = self._sp_from(ni)
            for nj, dj in ((aj, oj), (bj, self.lengths[sj] - oj)):
                if nj in sp:
                    best = min(best, di + sp[nj] + dj)
        return best

    # ------------------------------------------------------------- candidates
    def _candidates(self, pt):
        idx = self.sindex.query(pt.buffer(self.search_radius), predicate="intersects")
        cands = []
        for i in idx:
            d = pt.distance(self.lines[i])
            if d <= self.search_radius:
                cands.append(
                    {"seg": int(i), "off": self.lines[i].project(pt), "dist": d}
                )
        cands.sort(key=lambda c: c["dist"])
        cands = cands[: self.max_candidates]
        cands.append({"seg": OFFROAD, "off": 0.0, "dist": self.search_radius})
        return cands

    def _bearing_vec(self, c):
        """Unit direction vector of the segment at the candidate's position."""
        line = self.lines[self.segs.index[c["seg"]]]
        L = line.length
        o0, o1 = max(c["off"] - 2.0, 0.0), min(c["off"] + 2.0, L)
        p0, p1 = line.interpolate(o0), line.interpolate(o1)
        v = np.array([p1.x - p0.x, p1.y - p0.y])
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    # ------------------------------------------------------------- HMM pieces
    def _emission_logp(self, cands):
        return np.array([self.emission.log_probability(c["dist"]) for c in cands])

    def _transition_logp(self, prev, cur, p_prev, p_cur, dt):
        """Matrix (len(prev), len(cur)) of log transition probabilities."""
        dt = max(dt, 1e-3)
        d_gc = p_prev.distance(p_cur)
        move = np.array([p_cur.x - p_prev.x, p_cur.y - p_prev.y])
        move_unit = move / np.linalg.norm(move) if d_gc >= self.min_move else None
        switch_pen = self.switch_penalty * np.exp(-dt / self.switch_tau)

        T = np.full((len(prev), len(cur)), -np.inf)
        for j, cj in enumerate(cur):
            # heading agreement depends only on the *current* candidate
            head = 0.0
            if cj["seg"] != OFFROAD and move_unit is not None:
                head = -self.heading_weight * (1.0 - abs(float(np.dot(move_unit, self._bearing_vec(cj)))))
            for i, ci in enumerate(prev):
                if ci["seg"] == OFFROAD and cj["seg"] == OFFROAD:
                    T[i, j] = 0.0
                elif ci["seg"] == OFFROAD or cj["seg"] == OFFROAD:
                    T[i, j] = -self.offroad_penalty
                else:
                    d_route = self._route_dist(ci, cj)
                    if not np.isfinite(d_route):
                        continue
                    lp = -abs(d_route - d_gc) / self.beta
                    speed = d_route / dt
                    if speed > self.max_speed:
                        lp -= (speed - self.max_speed) * 0.5
                    if ci["seg"] != cj["seg"]:
                        lp -= switch_pen
                    T[i, j] = lp + head
        return T

    # ---------------------------------------------------------------- Viterbi
    def _viterbi(self, pts, times):
        cands = [self._candidates(p) for p in pts]
        score = self._emission_logp(cands[0])
        back = []
        for t in range(1, len(pts)):
            dt = (times[t] - times[t - 1])
            T = self._transition_logp(cands[t - 1], cands[t], pts[t - 1], pts[t], dt)
            total = score[:, None] + T                      # (prev, cur)
            bp = np.argmax(total, axis=0)
            score = total[bp, np.arange(total.shape[1])] + self._emission_logp(cands[t])
            back.append(bp)
        k = int(np.argmax(score))
        path = [k]
        for bp in reversed(back):
            k = int(bp[k])
            path.append(k)
        path.reverse()
        return [cands[t][k] for t, k in enumerate(path)]

    # ------------------------------------------------------------- public API
    def match(self, points, time_col="timestamp", group_col=None):
        """
        points: GeoDataFrame in the SAME meter CRS as the segments.
        group_col: optional column (vehicle / trip id); each group is matched separately.
        Returns a DataFrame indexed like `points` with hmm_Seg_ID, hmm_dist_m, hmm_offroad.
        """
        out = pd.DataFrame(
            index=points.index,
            columns=["hmm_Seg_ID", "hmm_dist_m", "hmm_offroad"],
            dtype=object,
        )
        groups = [(None, points)] if group_col is None else points.groupby(group_col)
        for _, g in groups:
            g = g.sort_values(time_col)
            times = g[time_col].astype("int64").to_numpy() / 1e9  # seconds
            geoms = list(g.geometry)
            # split into chunks wherever the time gap is too large
            breaks = [0] + [i for i in range(1, len(g)) if times[i] - times[i - 1] > self.max_gap] + [len(g)]
            for s, e in zip(breaks[:-1], breaks[1:]):
                if e - s == 0:
                    continue
                res = self._viterbi(geoms[s:e], times[s:e])
                for idx, c in zip(g.index[s:e], res):
                    if c["seg"] == OFFROAD:
                        out.loc[idx] = [pd.NA, np.nan, True]
                    else:
                        out.loc[idx] = [self.seg_ids[c["seg"]], c["dist"], False]
        out["hmm_dist_m"] = out["hmm_dist_m"].astype(float)
        out["hmm_offroad"] = out["hmm_offroad"].astype(bool)
        return out
