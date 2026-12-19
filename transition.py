"""Transition model (and Viterbi decoder) for HMM map matching.

P(z_t=j | z_{t-1}=i)  ∝  exp(-| d_network(i,j) - d_gps | / beta)

* d_gps      : straight-line distance between consecutive GPS points (metric CRS).
* d_network  : shortest route between the two points *projected onto* their
               candidate segments (not endpoint-to-endpoint).
Rows are normalised over the next-state candidates, all in log space.
Segments are treated as undirected (matches DIRECTED = False in test1.py).
"""
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


class TransitionModel:
    def __init__(self, segs_m, beta=20.0, snap_tol=1.0, search_margin=10.0,
                 max_diff=60.0, w_trans=1.0):
        """
        segs_m: GeoDataFrame in a METRIC CRS, reset_index(drop=True), LineString geometries.
                Row position == seg_idx used everywhere below.
        beta: tolerated |network - GPS| difference in meters.
        snap_tol: endpoints closer than this (m) are treated as the same intersection.
        search_margin: Dijkstra is cut off at gps_dist + search_margin * beta (+ segment lengths).
        """
        geoms = segs_m.geometry.to_numpy()
        if not np.isin(shapely.get_type_id(geoms), (1, 5)).all():
            raise ValueError("Segments must be LineStrings or MultiLineStrings.")
        self.beta = beta
        self.search_margin = search_margin
        self.geoms = geoms
        self.length = shapely.length(geoms)      # offsets from line_locate_point are along the original geometry
        self.max_diff = max_diff
        self.w_trans = w_trans

        # --- connectivity: cluster endpoints within snap_tol into graph nodes ---
        # MultiLineStrings: merge touching parts; if parts stay disjoint, use first part's start / last part's end.
        merged = shapely.line_merge(geoms)
        first = shapely.get_geometry(merged, 0)
        last = shapely.get_geometry(merged, shapely.get_num_geometries(merged) - 1)
        p0, p1 = shapely.get_point(first, 0), shapely.get_point(last, -1)
        xy = np.column_stack([np.r_[shapely.get_x(p0), shapely.get_x(p1)],
                              np.r_[shapely.get_y(p0), shapely.get_y(p1)]])
        n = len(geoms)
        pairs = cKDTree(xy).query_pairs(snap_tol, output_type="ndarray")
        adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(2 * n, 2 * n))
        self.n_nodes, node = connected_components(adj, directed=False)
        self.node_start, self.node_end = node[:n], node[n:]

        # --- node graph; parallel edges keep the shortest, self-loops dropped ---
        e = pd.DataFrame({"u": self.node_start, "v": self.node_end, "w": np.maximum(self.length, 1e-6)})
        e = e[e.u != e.v]
        e = e.assign(a=np.minimum(e.u, e.v), b=np.maximum(e.u, e.v)).groupby(["a", "b"], as_index=False).w.min()
        self.graph = coo_matrix((e.w, (e.a, e.b)), shape=(self.n_nodes,) * 2).tocsr()

    # ------------------------------------------------------------------
    def network_distance(self, seg_a, off_a, seg_b, off_b, limit):
        """(A,B) shortest route length between positions (segment, offset-along-segment).
        inf where unreachable within `limit` (offsets from shapely.line_locate_point)."""
        seg_a, off_a, seg_b, off_b = map(np.asarray, (seg_a, off_a, seg_b, off_b))
        # distance from each position to its segment's two endpoints, and those endpoint nodes
        pa = np.stack([off_a, self.length[seg_a] - off_a], 1)                  # (A,2)
        na = np.stack([self.node_start[seg_a], self.node_end[seg_a]], 1)       # (A,2)
        pb = np.stack([off_b, self.length[seg_b] - off_b], 1)                  # (B,2)
        nb = np.stack([self.node_start[seg_b], self.node_end[seg_b]], 1)       # (B,2)

        src, inv = np.unique(na, return_inverse=True)                          # one Dijkstra per unique node
        D = dijkstra(self.graph, directed=False, indices=src, limit=limit)     # (U,N)
        D = D[inv.reshape(na.shape)][..., nb]                                  # (A,2,B,2)
        total = (pa[:, :, None, None] + D + pb[None, None]).min(axis=(1, 3))   # (A,B)

        same = seg_a[:, None] == seg_b[None, :]                                # same segment: direct offset gap
        return np.where(same, np.abs(off_a[:, None] - off_b[None, :]), total)



    def log_matrix(self, seg_a, off_a, seg_b, off_b, gps_dist):
        """(A,B) log transition score. Unreachable pairs get the max penalty, not -inf."""
        limit = gps_dist + self.search_margin * self.beta + self.length[seg_a].max() + self.length[seg_b].max()
        net = self.network_distance(seg_a, off_a, seg_b, off_b, limit)
        diff = np.minimum(np.abs(net - gps_dist), self.max_diff)   # inf -> max_diff
        return -diff / self.beta

    # def log_matrix(self, seg_a, off_a, seg_b, off_b, gps_dist):
    #     """(A,B) log P(z_t=j | z_{t-1}=i), each row normalised over the B next-state candidates."""
    #     limit = gps_dist + self.search_margin * self.beta + self.length[seg_a].max() + self.length[seg_b].max()
    #     net = self.network_distance(seg_a, off_a, seg_b, off_b, limit)
    #     with np.errstate(invalid="ignore"):
    #         score = np.where(np.isfinite(net), -np.abs(net - gps_dist) / self.beta, -np.inf)
    #     mx = score.max(axis=1, keepdims=True)
    #     dead = ~np.isfinite(mx[:, 0])                                          # no reachable next state
    #     mx[dead] = 0.0
    #     with np.errstate(divide="ignore"):
    #         logp = score - (mx + np.log(np.exp(score - mx).sum(axis=1, keepdims=True)))
    #     logp[dead] = -np.log(len(seg_b))                                       # fallback: uniform (path break)
    #     return logp

    # ------------------------------------------------------------------
    def viterbi(self, cand, pts_xy, order, timestamps=None, max_gap_s=None):
        """
        cand: DataFrame with columns pt_idx, seg_idx, offset (line_locate_point), emission (log).
        pts_xy: (N,2) metric coords of the points, indexed by pt_idx.
        order: pt_idx values in time order.
        timestamps: optional (N,) datetimes; if gap > max_gap_s the chain restarts (emission only).
        Returns DataFrame[pt_idx, seg_idx] for points that have candidates.
        """
        groups = {k: g for k, g in cand.groupby("pt_idx", sort=False)}
        steps = [k for k in order if k in groups]
        if not steps:
            return pd.DataFrame(columns=["pt_idx", "seg_idx"])

        seg = [groups[k].seg_idx.to_numpy() for k in steps]
        off = [groups[k].offset.to_numpy() for k in steps]
        em = [groups[k].emission.to_numpy(dtype=float) for k in steps]

        score, back = em[0].copy(), [None]
        for t in range(1, len(steps)):
            p, c = steps[t - 1], steps[t]
            if max_gap_s is not None and timestamps is not None and \
                    (timestamps[c] - timestamps[p]).total_seconds() > max_gap_s:
                trans = np.zeros((len(seg[t - 1]), len(seg[t])))               # restart: no transition info
            else:
                gps = float(np.hypot(*(pts_xy[c] - pts_xy[p])))
                trans = self.log_matrix(seg[t - 1], off[t - 1], seg[t], off[t], gps)
            cum = score[:, None] + self.w_trans * trans                                     # (A,B)
            back.append(cum.argmax(axis=0))
            score = cum.max(axis=0) + em[t]

        k = int(score.argmax())
        path = [0] * len(steps)
        for t in range(len(steps) - 1, -1, -1):
            path[t] = k
            if t:
                k = int(back[t][k])
        return pd.DataFrame({"pt_idx": steps, "seg_idx": [seg[t][path[t]] for t in range(len(steps))]})