"""Interactive audit of map-matching results.

Three steps:

1. create  -- draw a geographically spread sample of purple points (Viterbi
              segment != provided label) and gray points (no Viterbi segment)
              and FREEZE it in a CSV (the "sample set").
2. review  -- step through every sampled point in a window. Each point is drawn
              with the surrounding road segments and its neighbouring GPS
              points. Mark it Correct / Incorrect / Unsure; verdicts are saved
              after every click, so you can quit and resume.
3. report  -- print % correct for purple and gray (per algorithm run).

Typical use
-----------
    # once: build the sample set from a CSV (runs the matching pipeline)
    python test_sample_audit.py create Feb_27_Mar_16_gps_snappings_6.csv --run baseline

    # judge the baseline algorithm
    python test_sample_audit.py review --run baseline

    # later: change emission.py / transition.py / the config, then judge the
    # SAME points again under a new run name
    python test_sample_audit.py review --run new_algo

    # compare all runs
    python test_sample_audit.py report

The algorithm itself is matching.py (the same code test1.py uses), so edit the
parameters / models there. Run names keep results of different algorithms apart. The first `review` with a
new run name re-runs the pipeline on the source CSV (with your current code) and
caches the result; use --rerun to force that again under an existing run name.

Files (all next to the sample set, default audit_samples/)
    sample_set.csv                   the frozen sample (never changes)
    sample_set_matched_<run>.csv     cached pipeline output for that run
    sample_set_reviews_<run>.csv     your verdicts for that run
    sample_set_summary.csv           written by `report`

Two verdicts per sample
-----------------------
Each sample is judged twice: (1) is the ALGORITHM's segment (red) the right road, and (2) is the
CLOSEST segment (green) the right road. `report` compares the two percentages. When both are the
same segment, one verdict counts for both; when there is no closest segment it is not counted.
A third verdict judges the PROVIDED GPS LABEL (blue): is the label itself the right road? When
the point has NO provided label you are still asked (like the algorithm's "left unlabeled"
case): mark Incorrect if a road should have been labeled, Correct if no road really matches.
Whenever two of the three are the same
segment, one verdict covers both.
Review CSV: `verdict` = algorithm, `closest_verdict` = closest segment, `label_verdict` = provided label.
(The older `--ui tk` window only records the algorithm verdict.)

What "correct" means in the window
----------------------------------
* The algorithm assigned a segment (shown in RED): is that the right road?
* The algorithm left the point unlabeled: is it right that no road matches?
Percentages are correct / (correct + incorrect); "unsure" is left out.

The default review is a page in your browser that looks like the test1.py map (CARTO street
basemap, hover tooltips, same point colours). `--ui tk` gives the older plain desktop window.

Keys in the review window:  C correct | I incorrect | U unsure | <- back | -> next | S save image
Mouse wheel zooms, the toolbar pans/zooms; segment labels follow the view.
Every segment crossing the view is labeled with its Seg_ID (and its role: GPS label /
algorithm / closest), the image title compares GPS label vs algorithm vs closest, and a
"Segments in view" list is drawn too. 'Save image' writes <set>_reviews_<run>_screenshots/<id>.png.
"""
import argparse
import os
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy.spatial import cKDTree

# The algorithm and ALL its parameters live in matching.py (shared with test1.py)
from matching import match_gps, load_segments, ZIP_PATH, MAX_DIST_FT, MAX_DIST_M

DEFAULT_ZIP = ZIP_PATH
DEFAULT_SET = Path("audit_samples") / "sample_set.csv"

PURPLE = "purple_mismatch"
GRAY = "gray_unlabeled"
TYPE_COLOR = {PURPLE: "purple", GRAY: "#777777"}
TYPE_TEXT = {PURPLE: "PURPLE (algorithm segment differs from provided label)",
             GRAY: "GRAY (algorithm gave no segment)"}
# (key in SampleView.roles, name shown on the plot, colour)
ROLES = (("viterbi", "algorithm", "#d62728"),
         ("closest", "closest", "#2ca02c"),
         ("label", "GPS label", "#1f78ff"))
STATUS_COLOR = {"match": "#2b8cbe", "mismatch": "purple", "unlabeled": "#999999"}

TRAIL_N = 8             # neighbouring GPS points shown on each side
TRAIL_SECONDS = 60      # ...as long as they are within this many seconds
# `verdict` = verdict on the ALGORITHM's segment; `closest_verdict` = verdict on the CLOSEST segment
# ("na" when there is no closest segment, so it is not counted).
# `label_verdict` = verdict on the PROVIDED LABEL's segment (also asked when the point has no label).
REVIEW_COLS = ["sample_id", "sample_type", "verdict", "closest_verdict", "label_verdict", "run",
               "shown_Seg_ID", "shown_closest_Seg_ID", "shown_label_Seg_ID",
               "closest_distance_ft", "label_distance_ft", "shown_status", "reviewed_at"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def to_int(v):
    """int(v), or None for NaN / None / unparsable."""
    try:
        if v is None or pd.isna(v):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def fmt_id(v):
    v = to_int(v)
    return "none" if v is None else str(v)


def parse_ts(s):
    """Unix seconds (raw CSV) or date strings (matched CSV) -> datetime."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="s")
    return pd.to_datetime(s)


def cache_path(set_path, run):
    return set_path.with_name(f"{set_path.stem}_matched_{run}.csv")


def reviews_path(set_path, run):
    return set_path.with_name(f"{set_path.stem}_reviews_{run}.csv")


# ---------------------------------------------------------------------------
# Matching results (pipeline itself lives in matching.py)
# ---------------------------------------------------------------------------
def get_matched(csv_path, zip_path, cache, rerun=False, validate=None):
    """Matching results for csv_path.

    * CSV already has a `status` column (e.g. matched_points_with_segments.csv)
      -> used as is.
    * else cached pipeline output if present (and not rerun)
    * else run the pipeline now and cache it.
    `validate(m)` may raise; it runs before a fresh result is written to the
    cache, so a wrong CSV never leaves a bad cache behind.
    """
    header = pd.read_csv(csv_path, nrows=0).columns
    fresh = False
    if "status" in header:
        print(f"{csv_path}: already matched, using it as is.")
        m = pd.read_csv(csv_path)
    elif cache.exists() and not rerun:
        print(f"Using cached matching results: {cache}")
        m = pd.read_csv(cache)
    else:
        print(f"Running the matching pipeline on {csv_path} ...")
        m = match_gps(csv_path, zip_path).matched.drop(columns="geometry")
        fresh = True
    m["timestamp"] = parse_ts(m["timestamp"])
    if "label" not in m.columns:
        m["label"] = np.nan
    m = m.reset_index(drop=True)
    if validate is not None:
        validate(m)
    if fresh:
        cache.parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(cache, index=False)
        print(f"Cached results to {cache}")
    return m


# ---------------------------------------------------------------------------
# Geographic spreading
# ---------------------------------------------------------------------------
def metric_crs_for(frame):
    pts = gpd.GeoSeries(gpd.points_from_xy(frame["lon"], frame["lat"]), crs="EPSG:4326")
    return pts.estimate_utm_crs()


def add_metric_xy(frame, crs):
    pts = gpd.GeoSeries(gpd.points_from_xy(frame["lon"], frame["lat"]), crs="EPSG:4326").to_crs(crs)
    out = frame.copy()
    out["x_m"], out["y_m"] = pts.x.to_numpy(), pts.y.to_numpy()
    return out


def spread_sample(frame, n, seed):
    """Pick up to n rows spread across the map (grid-stratified, round-robin).

    The grid is refined until at least n cells hold points; sampling then cycles
    over the cells (random order) taking one random point per cell per pass."""
    if len(frame) <= n:
        return frame.copy()

    rng = np.random.default_rng(seed)
    x, y = frame["x_m"].to_numpy(), frame["y_m"].to_numpy()
    extent = max(np.ptp(x), np.ptp(y), 1e-6)

    g = int(np.ceil(np.sqrt(n)))
    while True:
        size = extent / g
        cell = (np.floor((x - x.min()) / size).astype(np.int64) * 1_000_003
                + np.floor((y - y.min()) / size).astype(np.int64))
        if len(np.unique(cell)) >= n or g >= 4000:
            break
        g = int(g * 1.2) + 1

    shuffled = rng.permutation(len(frame))
    f = frame.iloc[shuffled].copy()
    f["_cell"] = cell[shuffled]
    f["_rank"] = f.groupby("_cell").cumcount()
    cells = f["_cell"].unique()
    f["_ckey"] = f["_cell"].map(pd.Series(rng.random(len(cells)), index=cells))
    picked = f.sort_values(["_rank", "_ckey"]).head(n)
    return picked.drop(columns=["_cell", "_rank", "_ckey"])


def spread_report(name, population, sample):
    line = f"{name}: sampled {len(sample)} of {len(population)} candidates"
    if len(sample) >= 2:
        xy = sample[["x_m", "y_m"]].to_numpy()
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        line += f" | nearest-neighbour spacing: min {nn.min():.0f} m, median {np.median(nn):.0f} m"
    print(line)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def summarize(sset, reviews, col="verdict"):
    """Rows for purple / gray / overall. % = correct / (correct + incorrect).

    col="verdict" scores the algorithm, col="closest_verdict" scores the closest segment.
    "unsure" and "na" (no closest segment) are left out of the percentage."""
    if len(reviews) and col in reviews.columns:
        rv = reviews[["sample_id", col]].rename(columns={col: "v"})
    else:
        rv = pd.DataFrame({"sample_id": [], "v": []})
    d = sset[["sample_id", "sample_type"]].merge(rv, on="sample_id", how="left")
    rows = []
    for name, mask in (("purple", d["sample_type"] == PURPLE),
                       ("gray", d["sample_type"] == GRAY),
                       ("overall", d["sample_type"].notna())):
        sub = d[mask]
        c = int((sub["v"] == "correct").sum())
        w = int((sub["v"] == "incorrect").sum())
        u = int((sub["v"] == "unsure").sum())
        n = int((sub["v"] == "na").sum())
        rows.append(dict(group=name, total=len(sub), reviewed=c + w + u + n, correct=c,
                         incorrect=w, unsure=u, na=n,
                         pct_correct=100.0 * c / (c + w) if (c + w) else float("nan")))
    return pd.DataFrame(rows)


def summary_text(table):
    parts = []
    for r in table.itertuples():
        pct = "n/a" if np.isnan(r.pct_correct) else f"{r.pct_correct:.1f}%"
        extra = f", no segment {r.na}" if r.na else ""
        parts.append(f"{r.group.capitalize()}: {r.correct}/{r.correct + r.incorrect} correct ({pct})"
                     f"  [reviewed {r.reviewed}/{r.total}, unsure {r.unsure}{extra}]")
    return "\n".join(parts)


def short_summary(table):
    """One line: Purple 12/20 (60.0%) | Gray ... | Overall ..."""
    out = []
    for r in table.itertuples():
        pct = "n/a" if np.isnan(r.pct_correct) else f"{r.pct_correct:.1f}%"
        out.append(f"{r.group.capitalize()} {r.correct}/{r.correct + r.incorrect} ({pct})")
    done = int(table.set_index("group").loc["overall", "reviewed"])
    tot = int(table.set_index("group").loc["overall", "total"])
    return "   |   ".join(out) + f"   [reviewed {done}/{tot}]"


def head_to_head(sset, reviews, a_col="verdict", b_col="closest_verdict"):
    """Points where BOTH methods got a correct/incorrect verdict.
    Columns: first_only = only the first method (a_col) was right, second_only = only b_col."""
    if not len(reviews) or not {a_col, b_col} <= set(reviews.columns):
        return None
    d = sset[["sample_id", "sample_type"]].merge(reviews[["sample_id", a_col, b_col]], on="sample_id")
    d = d[d[a_col].isin(["correct", "incorrect"]) & d[b_col].isin(["correct", "incorrect"])]
    rows = []
    for name, mask in (("purple", d["sample_type"] == PURPLE), ("gray", d["sample_type"] == GRAY),
                       ("overall", d["sample_type"].notna())):
        s = d[mask]
        a_ok, b_ok = s[a_col] == "correct", s[b_col] == "correct"
        rows.append(dict(group=name, compared=len(s), both_correct=int((a_ok & b_ok).sum()),
                         first_only=int((a_ok & ~b_ok).sum()), second_only=int((~a_ok & b_ok).sum()),
                         neither=int((~a_ok & ~b_ok).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Drawing one sample (no GUI toolkit needed, so it can be tested headless)
# ---------------------------------------------------------------------------
class SampleView:
    def __init__(self, matched, gdf, crs, radius=100.0):
        """matched: pipeline output with x_m / y_m in `crs`; gdf: road segments."""
        self.m = matched
        self.radius = radius
        segs = gdf[["Seg_ID", "geometry"]].to_crs(crs).reset_index(drop=True)
        self.geoms = segs.geometry.to_numpy()
        self.seg_ids = pd.to_numeric(segs["Seg_ID"], errors="coerce").to_numpy()
        self.seg_index = {int(s): i for i, s in enumerate(self.seg_ids) if not np.isnan(s)}
        self.tree = shapely.STRtree(self.geoms)
        self.bt = matched.sort_values("timestamp", kind="stable")
        self.pos = pd.Series(np.arange(len(self.bt)), index=self.bt.index)
        self._px = self._py = None
        self._roles = {}
        self._label_artists = []
        self._relabeling = False

    @staticmethod
    def _xy(part):
        return np.asarray(part.coords)[:, :2]

    def _lines(self, sid, off):
        i = self.seg_index.get(sid) if sid is not None else None
        if i is None:
            return []
        return [self._xy(p) - off for p in shapely.get_parts(self.geoms[i])]

    def roles(self, row):
        """Segment ids playing each role for this point."""
        return dict(label=to_int(row.get("label")),
                    viterbi=to_int(row.get("Seg_ID")),
                    closest=to_int(row.get("closest_Seg_ID")),
                    emission=to_int(row.get("emission_Seg_ID")))

    def _dist_ft(self, sid, px, py):
        i = self.seg_index.get(sid) if sid is not None else None
        if i is None:
            return None
        return float(shapely.distance(self.geoms[i], shapely.Point(px, py))) / 0.3048

    @staticmethod
    def _visible_piece(geom, box):
        """Longest part of geom inside box (None if it doesn't enter the box)."""
        part = shapely.intersection(geom, box)
        if part.is_empty:
            return None
        pieces = [p for p in shapely.get_parts(part) if p.geom_type == "LineString" and p.length > 0]
        return max(pieces, key=lambda p: p.length) if pieces else None

    def draw(self, ax, sample_type, row_id, sample_id=None):
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle

        row = self.m.loc[int(row_id)]
        px, py = float(row["x_m"]), float(row["y_m"])
        off = np.array([px, py])
        R = self.radius
        roles = self.roles(row)
        self._relabeling = True            # no label refresh while we rebuild the axes
        self._px, self._py, self._roles = px, py, roles
        try:
            ax.clear()
            self._label_artists = []

            # --- surrounding road segments (everything within 3R, so zooming out still shows roads)
            hits = self.tree.query(shapely.box(px - 3 * R, py - 3 * R, px + 3 * R, py + 3 * R))
            lines = [self._xy(p) - off for g in self.geoms[hits] for p in shapely.get_parts(g)]
            ax.add_collection(LineCollection(lines, colors="#8c8c8c", linewidths=1.6, zorder=1))

            for sid, color, lw, alpha in ((roles["label"], "#1f78ff", 10, 0.35),
                                          (roles["closest"], "#2ca02c", 6.5, 0.55),
                                          (roles["viterbi"], "#d62728", 3, 1.0)):
                ls = self._lines(sid, off)
                if ls:
                    ax.add_collection(LineCollection(ls, colors=color, linewidths=lw,
                                                     alpha=alpha, zorder=2))

            # --- neighbouring GPS points
            p = int(self.pos[int(row_id)])
            lo, hi = max(0, p - TRAIL_N), min(len(self.bt), p + TRAIL_N + 1)
            sub = self.bt.iloc[lo:hi].copy()
            sub["k"] = np.arange(lo, hi) - p
            dt = (sub["timestamp"] - row["timestamp"]).dt.total_seconds().abs()
            sub = sub[dt <= TRAIL_SECONDS]
            ax.plot(sub["x_m"] - px, sub["y_m"] - py, "-", color="#b5b5b5", lw=1, zorder=3)
            nb = sub[sub["k"] != 0]
            ax.scatter(nb["x_m"] - px, nb["y_m"] - py, s=22,
                       c=nb["status"].map(STATUS_COLOR).fillna("#999999"),
                       edgecolors="white", linewidths=0.5, zorder=5)
            for r in nb.itertuples():
                ax.text(r.x_m - px, r.y_m - py, f" {r.k:+d}", fontsize=6, color="#555555",
                        zorder=6, clip_on=True)

            # --- the sampled point
            color = TYPE_COLOR.get(sample_type, "k")
            ax.add_patch(Circle((0, 0), MAX_DIST_M, fill=False, ls="--", ec="k", lw=0.9, zorder=6))
            ax.scatter([0], [0], s=170, c=color, edgecolors="black", linewidths=1.6, zorder=8)
            h = row.get("pt_heading")
            if h is not None and not pd.isna(h):
                L = 0.15 * R
                ax.annotate("", xy=(L * np.sin(np.radians(h)), L * np.cos(np.radians(h))), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", lw=1.8, color="black"), zorder=9)

            ax.set_xlim(-R, R, emit=False)
            ax.set_ylim(-R, R, emit=False)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, color="#e6e6e6", lw=0.5, zorder=0)
            ax.set_xlabel("meters east of the point")
            ax.set_ylabel("meters north of the point")
            ax.legend(handles=[
                Line2D([], [], color="#d62728", lw=3, label="Algorithm segment"),
                Line2D([], [], color="#1f78ff", lw=8, alpha=0.4, label="GPS (provided) label segment"),
                Line2D([], [], color="#2ca02c", lw=5, alpha=0.6, label="Closest segment"),
                Line2D([], [], marker="o", ls="", mfc=color, mec="k", ms=10, label="This point (arrow = heading)"),
                Line2D([], [], marker="o", ls="", mfc=STATUS_COLOR["match"], mec="w", ms=6, label="Neighbour: algorithm = label"),
                Line2D([], [], marker="o", ls="", mfc=STATUS_COLOR["mismatch"], mec="w", ms=6, label="Neighbour: algorithm != label"),
                Line2D([], [], marker="o", ls="", mfc=STATUS_COLOR["unlabeled"], mec="w", ms=6, label="Neighbour: no segment"),
                Line2D([], [], color="k", ls="--", lw=1, label=f"{MAX_DIST_FT} ft radius"),
            ], loc="upper left", fontsize=7, framealpha=0.9)

            # --- title: GPS label vs algorithm vs closest, so every screenshot carries the comparison
            def describe(key, name, colour):
                sid = roles[key]
                if sid is None:
                    return f"{name}: none"
                d = self._dist_ft(sid, px, py)
                if d is None:
                    return f"{name}: {sid} ({colour}, not in shapefile)"
                far = ", OFF-SCREEN - zoom out" if d * 0.3048 > R else ""
                return f"{name}: {sid} ({colour}, {d:.0f} ft from point{far})"
            tag = f"[{sample_id}]   " if sample_id else ""
            ax.set_title(f"{tag}{describe('label', 'GPS label', 'blue')}\n"
                         f"{describe('viterbi', 'Algorithm', 'red')}    {describe('closest', 'Closest', 'green')}",
                         fontsize=9.5, loc="left")
        finally:
            self._relabeling = False
        self.relabel(ax)

    def relabel(self, ax):
        """(Re)place the Seg_ID labels for whatever part of the map the axes currently show.

        Every segment crossing the view gets a label at the middle of its VISIBLE part, so long
        roads are labeled even when their true midpoint is off-screen. Called after each draw and
        again whenever the view is zoomed or panned."""
        if self._relabeling or self._px is None:
            return
        self._relabeling = True
        try:
            for t in self._label_artists:
                try:
                    t.remove()
                except Exception:
                    pass
            self._label_artists = []
            px, py = self._px, self._py
            x0, x1 = sorted(ax.get_xlim())
            y0, y1 = sorted(ax.get_ylim())
            view_box = shapely.box(px + x0, py + y0, px + x1, py + y1)

            role_names, role_color = {}, {}
            for key, name, colour in ROLES:
                sid = self._roles.get(key)
                if sid is not None:
                    role_names.setdefault(sid, []).append(name)
                    role_color.setdefault(sid, colour)

            shown = {}
            for i in self.tree.query(view_box):
                if np.isnan(self.seg_ids[i]):
                    continue
                piece = self._visible_piece(self.geoms[i], view_box)
                if piece is None:
                    continue
                sid = int(self.seg_ids[i])
                names = role_names.get(sid)
                shown[sid] = names
                mid = shapely.line_interpolate_point(piece, 0.5, normalized=True)
                col = role_color.get(sid)
                txt = f"{sid}\n{' + '.join(names)}" if names else str(sid)
                self._label_artists.append(ax.text(
                    mid.x - px, mid.y - py, txt, fontsize=8.5 if col else 7.5,
                    fontweight="bold" if col else "normal", color=col or "#222222",
                    ha="center", va="center", zorder=7, clip_on=True,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col or "#bbbbbb",
                              alpha=0.88, lw=1.0 if col else 0.5)))

            # a plain list as well, so no segment in view can be missed
            tags = {"algorithm": "alg", "closest": "closest", "GPS label": "label"}
            ids = []
            for sid in sorted(shown):
                n = shown[sid]
                ids.append(f"{sid}[{'+'.join(tags[x] for x in n)}]" if n else str(sid))
            shown_ids = ids[:90] + (["..."] if len(ids) > 90 else [])
            box = textwrap.fill(f"Segments in view ({len(ids)}): " + ", ".join(shown_ids), width=78)
            self._label_artists.append(ax.text(
                0.01, 0.01, box, transform=ax.transAxes, fontsize=7, va="bottom", ha="left",
                zorder=10, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.9)))
        finally:
            self._relabeling = False

    def info_text(self, sample_row, index, total, verdict):
        row = self.m.loc[int(sample_row["row_id"])]
        r = self.roles(row)
        dist = row.get("distance_ft")
        dist = "n/a" if dist is None or pd.isna(dist) else f"{dist:.1f} ft"
        head = row.get("pt_heading")
        head = "n/a" if head is None or pd.isna(head) else f"{head:.0f} deg"
        question = ("Is the RED segment the correct road for this GPS point?"
                    if r["viterbi"] is not None else
                    "The algorithm left this point UNLABELED. Is that correct (no road really matches it)?")
        return (f"Sample {index + 1} / {total}   [{sample_row['sample_id']}]   "
                f"sampled as {TYPE_TEXT.get(sample_row['sample_type'], sample_row['sample_type'])}\n"
                f"Time {row['timestamp']}   heading {head}   distance to algorithm segment {dist}\n"
                f"Provided label {fmt_id(r['label'])} (blue)  |  Algorithm {fmt_id(r['viterbi'])} (red)  |  "
                f"Closest {fmt_id(r['closest'])} (green)  |  Emission-only {fmt_id(r['emission'])}\n"
                f"Your verdict: {verdict or '-'}\n\n{question}")


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------
class ReviewApp:
    def __init__(self, sset, view, path, run):
        import tkinter as tk
        from tkinter import ttk, messagebox
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.tk, self.messagebox = tk, messagebox
        self.sset = sset.reset_index(drop=True)
        self.view, self.path, self.run = view, path, run
        self.records = {}
        if path.exists():
            self.records = {r["sample_id"]: r for r in pd.read_csv(path).to_dict("records")}
        done = self.sset["sample_id"].isin(self.records)
        self.i = int(np.argmax(~done.to_numpy())) if (~done).any() else 0

        self.root = tk.Tk()
        self.root.title(f"GPS snapping audit - run '{run}'")
        self.root.geometry("1150x900")

        self.info = tk.StringVar()
        self.stats = tk.StringVar()
        tk.Label(self.root, textvariable=self.info, justify="left", anchor="w",
                 font=("Helvetica", 11), padx=8, pady=4).pack(side="top", fill="x")
        tk.Label(self.root, textvariable=self.stats, justify="left", anchor="w",
                 font=("Helvetica", 10), fg="#333333", padx=8, pady=2).pack(side="bottom", fill="x")

        bar = ttk.Frame(self.root)
        bar.pack(side="bottom", fill="x", pady=4)
        for text, cmd in (("<- Back", lambda: self.go(self.i - 1)),
                          ("Correct (C)", lambda: self.mark("correct")),
                          ("Incorrect (I)", lambda: self.mark("incorrect")),
                          ("Unsure (U)", lambda: self.mark("unsure")),
                          ("Next ->", lambda: self.go(self.i + 1)),
                          ("Reset view", lambda: self.draw()),
                          ("Save image (S)", lambda: self.save_image()),
                          ("Show %", lambda: self.show_stats())):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", expand=True, fill="x", padx=3)

        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.root, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event", self.on_scroll)
        self._cids = []
        self.root.bind("<Key>", self.on_key)

        self.draw()
        self.refresh_stats()
        self.root.after(200, self._front)

    def _front(self):
        """Windows launched from a terminal/IDE often open behind other apps."""
        try:
            self.root.deiconify()
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(600, lambda: self.root.attributes("-topmost", False))
            self.root.focus_force()
        except Exception:
            pass

    # -- drawing / navigation -------------------------------------------------
    def current(self):
        return self.sset.iloc[self.i]

    def draw(self):
        s = self.current()
        self.view.draw(self.ax, s["sample_type"], int(s["row_id"]), sample_id=s["sample_id"])
        # ax.clear() (inside view.draw) drops callbacks, so hook up zoom/pan labelling after EVERY draw
        for cid, name in self._cids:
            try:
                self.ax.callbacks.disconnect(cid)
            except Exception:
                pass
        self._cids = [(self.ax.callbacks.connect(n, self.on_view_change), n)
                      for n in ("xlim_changed", "ylim_changed")]
        verdict = self.records.get(s["sample_id"], {}).get("verdict")
        self.info.set(self.view.info_text(s, self.i, len(self.sset), verdict))
        self.canvas.draw_idle()
        self.toolbar.update()

    def go(self, j):
        if 0 <= j < len(self.sset):
            self.i = j
            self.draw()

    def on_view_change(self, ax):
        self.view.relabel(ax)
        self.canvas.draw_idle()

    def save_image(self):
        s = self.current()
        folder = self.path.with_name(f"{self.path.stem}_screenshots")
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{s['sample_id']}.png"
        self.fig.savefig(out, dpi=130)
        self.stats.set(f"Saved image: {out}")
        self.root.after(3000, self.refresh_stats)
        print(f"Saved {out}")

    def on_scroll(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        f = 0.8 if ev.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(ev.xdata - (ev.xdata - x0) * f, ev.xdata + (x1 - ev.xdata) * f)
        self.ax.set_ylim(ev.ydata - (ev.ydata - y0) * f, ev.ydata + (y1 - ev.ydata) * f)
        self.canvas.draw_idle()

    def on_key(self, ev):
        k = ev.keysym.lower()
        if k == "c":
            self.mark("correct")
        elif k == "i":
            self.mark("incorrect")
        elif k == "u":
            self.mark("unsure")
        elif k == "s":
            self.save_image()
        elif k == "left":
            self.go(self.i - 1)
        elif k == "right":
            self.go(self.i + 1)

    # -- verdicts ---------------------------------------------------------------
    def mark(self, verdict):
        s = self.current()
        row = self.view.m.loc[int(s["row_id"])]
        sid = to_int(row.get("Seg_ID"))
        self.records[s["sample_id"]] = dict(
            sample_id=s["sample_id"], sample_type=s["sample_type"], verdict=verdict, run=self.run,
            shown_Seg_ID="" if sid is None else sid, shown_status=row.get("status", ""),
            reviewed_at=datetime.now().isoformat(timespec="seconds"))
        self.save()
        self.refresh_stats()
        if self.i < len(self.sset) - 1:
            self.go(self.i + 1)
        else:
            self.draw()
            self.show_stats(final=True)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS).to_csv(self.path, index=False)

    def table(self):
        rv = pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS)
        return summarize(self.sset, rv)

    def refresh_stats(self):
        t = self.table().set_index("group")
        def one(g):
            r = t.loc[g]
            pct = "n/a" if np.isnan(r.pct_correct) else f"{r.pct_correct:.1f}%"
            return f"{g.capitalize()}: {int(r.correct)}/{int(r.correct + r.incorrect)} correct ({pct})"
        self.stats.set(f"{one('purple')}   |   {one('gray')}   |   "
                       f"Reviewed {int(t.loc['overall', 'reviewed'])}/{int(t.loc['overall', 'total'])}"
                       f"   (saved to {self.path.name})")

    def show_stats(self, final=False):
        title = "Finished - results" if final else "Results so far"
        self.messagebox.showinfo(title, f"Run '{self.run}'\n\n{summary_text(self.table())}")

    def run_loop(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Browser review (looks like the test1.py map: street basemap, hover tooltips)
# ---------------------------------------------------------------------------
WEB_FETCH_M = 350.0     # segments within this many metres of the point are sent to the browser

WEB_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>GPS snapping audit</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{height:100%;margin:0;font-family:Helvetica,Arial,sans-serif}
 #wrap{display:flex;flex-direction:column;height:100%}
 #top{padding:6px 10px;background:#fff;border-bottom:1px solid #bbb;font-size:13px;line-height:1.45}
 #top b.q{display:block;margin-top:3px;font-size:14px}
 #mapwrap{flex:1;position:relative;min-height:200px}
 #map{position:absolute;top:0;bottom:0;left:0;right:0}
 #bar{padding:4px 10px;background:#f4f4f4;border-top:1px solid #bbb}
 .row{display:flex;gap:6px;align-items:stretch;margin:3px 0;padding:3px 4px;border:2px solid transparent;border-radius:6px}
 .row.active{border-color:#333;background:#fff}
 .row.off{opacity:.55}
 .row .lab{flex:0 0 36%;font-size:13px;display:flex;align-items:center;line-height:1.3}
 .row button,.nav button{flex:1;padding:7px 4px;font-size:14px;cursor:pointer;border:1px solid #888;border-radius:4px;background:#fff}
 .row button:disabled{cursor:default}
 button.c{background:#d9f2d9}button.i{background:#f8d9d9}button.u{background:#fff3cc}
 button.sel{outline:3px solid #333}
 .nav{display:flex;gap:6px;margin-top:3px}
 #stats{padding:4px 10px;font-size:12px;background:#fafafa;color:#333;line-height:1.5}
 .segl{background:#fff;border:1px solid #bbb;border-radius:3px;padding:0 3px;font-size:11px;white-space:nowrap;
       transform:translate(-50%,-50%);position:absolute;box-shadow:0 0 2px rgba(0,0,0,.25);pointer-events:none}
 .segl.role{font-weight:bold;font-size:12px;border-width:2px}
 #legend{position:absolute;bottom:22px;right:10px;z-index:1000;background:#fff;padding:8px 12px;border:1px solid #999;
         border-radius:4px;font-size:12px;line-height:1.6}
</style></head><body><div id="wrap">
<div id="top"><span id="hdr"></span><br><span id="ids"></span><b class="q" id="q"></b></div>
<div id="mapwrap"><div id="map"></div>
<div id="legend">
 <span style="color:#d62728">&#9473;&#9473;</span> Algorithm (Viterbi) segment<br>
 <span style="color:#1f78ff">&#9473;&#9473;</span> Provided GPS label segment<br>
 <span style="color:#2ca02c">&#9473;&#9473;</span> Closest segment<br>
 <span style="color:#555">&#9473;</span> Other segments (number = Seg_ID)<br>
 <span style="color:#2b8cbe">&#9679;</span> Viterbi = label &nbsp;
 <span style="color:purple">&#9679;</span> Viterbi &ne; label &nbsp;
 <span style="color:#999999">&#9679;</span> no Viterbi label<br>
 Big black-ringed dot = this sample; dashed circle = __MAXFT__ ft
</div></div>
<div id="bar">
 <div class="row" id="rowA"><div class="lab" id="la"></div>
  <button class="c" id="ba_c" onclick="mark(0,'correct')">Correct (C)</button>
  <button class="i" id="ba_i" onclick="mark(0,'incorrect')">Incorrect (I)</button>
  <button class="u" id="ba_u" onclick="mark(0,'unsure')">Unsure (U)</button></div>
 <div class="row" id="rowC"><div class="lab" id="lc"></div>
  <button class="c" id="bc_c" onclick="mark(1,'correct')">Correct (C)</button>
  <button class="i" id="bc_i" onclick="mark(1,'incorrect')">Incorrect (I)</button>
  <button class="u" id="bc_u" onclick="mark(1,'unsure')">Unsure (U)</button></div>
 <div class="row" id="rowL"><div class="lab" id="ll"></div>
  <button class="c" id="bl_c" onclick="mark(2,'correct')">Correct (C)</button>
  <button class="i" id="bl_i" onclick="mark(2,'incorrect')">Incorrect (I)</button>
  <button class="u" id="bl_u" onclick="mark(2,'unsure')">Unsure (U)</button></div>
 <div class="nav"><button onclick="go(cur-1)">&larr; Back</button>
  <button onclick="go(cur+1)">Next &rarr;</button>
  <button onclick="resetView()">Reset view</button></div>
</div>
<div id="stats"></div></div>
<script>
const KEY="__KEY__", MAXM=__MAXM__, R0=__R0__, ROLEC={algorithm:"#d62728",closest:"#2ca02c","GPS label":"#1f78ff"};
const STAT={match:"#2b8cbe",mismatch:"purple",unlabeled:"#999999"}, TYPEC={purple_mismatch:"purple",gray_unlabeled:"#777777"};
const map=L.map("map",{preferCanvas:true,zoomControl:true,zoomSnap:0.25});
L.tileLayer("https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png"+(KEY?("?key="+KEY):""),
  {attribution:"&copy; OpenStreetMap contributors &copy; CARTO",maxZoom:20}).addTo(map);
map.createPane("labels").style.zIndex=640; map.createPane("pts").style.zIndex=650;
const layer=L.layerGroup().addTo(map), labelLayer=L.layerGroup().addTo(map);
let cur=0,total=0,data=null,segs=[],stage=0;
const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;");
const nz=v=>(v===null||v===undefined)?"None":v;

function ptTip(p){return `Lat: ${p.lat}<br>Lon: ${p.lon}<br>Viterbi segment: ${nz(p.Seg_ID)}<br>`+
 `Emission-only segment: ${nz(p.emission_Seg_ID)}<br>Closest segment: ${nz(p.closest_Seg_ID)}<br>`+
 `Provided label: ${nz(p.label)}<br>Distance (ft): ${nz(p.distance_ft)}<br>Emission score: ${nz(p.emission)}<br>`+
 `Point heading: ${nz(p.pt_heading)}<br>Timestamp: ${p.timestamp}`+(p.k!==undefined&&p.k!==0?`<br>Neighbour: ${p.k>0?"+":""}${p.k}`:"");}

function styleOf(s){
  if(s.roles.length){ if(s.roles.includes("GPS label")&&!s.roles.includes("algorithm")&&!s.roles.includes("closest"))
      return {color:ROLEC["GPS label"],weight:9,opacity:.55};
    if(s.roles.includes("algorithm")) return {color:ROLEC.algorithm,weight:5,opacity:1};
    return {color:ROLEC.closest,weight:7,opacity:.7};}
  return {color:"#555555",weight:2,opacity:.9};}

function render(d,keepView){
  data=d; layer.clearLayers(); labelLayer.clearLayers();
  segs=d.segments;
  const order=s=>s.roles.length?(s.roles.includes("algorithm")?3:s.roles.includes("closest")?2:1):0;
  [...segs].sort((a,b)=>order(a)-order(b)).forEach(s=>{
    const st=styleOf(s), pl=L.polyline(s.lines,st).addTo(layer);
    pl.bindTooltip(`Segment ID: ${s.id}`+(s.roles.length?`<br><b>${s.roles.join(" + ")}</b>`:"")+`<br>${s.dist_ft.toFixed(0)} ft from point`,{sticky:true});
    pl.on("mouseover",()=>pl.setStyle({weight:7,color:"#1f78ff",opacity:1})); pl.on("mouseout",()=>pl.setStyle(st));
    s.pl=pl;});
  L.polyline(d.trail,{color:"#b5b5b5",weight:1.5,interactive:false}).addTo(layer);
  d.neighbours.forEach(p=>L.circleMarker([p.lat,p.lon],{radius:5,color:STAT[p.status]||"#999",weight:1,fill:true,fillColor:STAT[p.status]||"#999",
     fillOpacity:.9,pane:"pts"}).bindTooltip(ptTip(p)).addTo(layer));
  const P=d.point;
  L.circle([P.lat,P.lon],{radius:MAXM,color:"#000",weight:1,dashArray:"4",fill:false,interactive:false}).addTo(layer);
  if(P.pt_heading!==null){const r=P.pt_heading*Math.PI/180,L_=14,dl=Math.cos(r)*L_/111320,dn=Math.sin(r)*L_/(111320*Math.cos(P.lat*Math.PI/180));
     L.polyline([[P.lat,P.lon],[P.lat+dl,P.lon+dn]],{color:"#000",weight:3,interactive:false}).addTo(layer);}
  L.circleMarker([P.lat,P.lon],{radius:10,color:"#000",weight:3,fill:true,fillColor:TYPEC[d.sample_type]||"#777",fillOpacity:1,pane:"pts"})
    .bindTooltip("<b>THIS SAMPLE "+d.sample_id+"</b><br>"+ptTip(P),{}).addTo(layer);
  if(!keepView)resetView();
  updateLabels();
  const r=d.roles, chip=(n,c,v)=>`<span style="color:${c};font-weight:bold">${n}: ${nz(v)}</span>`;
  document.getElementById("hdr").innerHTML=`Sample ${cur+1} / ${total} &nbsp; [${d.sample_id}] &nbsp; sampled as <b>${d.sample_type=="purple_mismatch"?"PURPLE (algorithm segment differs from provided label)":"GRAY (algorithm gave no segment)"}</b> &nbsp; ${P.timestamp}`;
  document.getElementById("ids").innerHTML=`${chip("GPS label","#1f78ff",r.label)} &nbsp;|&nbsp; ${chip("Algorithm","#d62728",r.viterbi)} &nbsp;|&nbsp; ${chip("Closest","#2ca02c",r.closest)} &nbsp;|&nbsp; Emission-only: ${nz(r.emission)}`;
  renderControls();
}
function resetView(){ if(!data)return; map.fitBounds(L.latLng(data.point.lat,data.point.lon).toBounds(2*R0),{animate:false}); }

// label every segment that crosses the current view, at the middle of its VISIBLE part
function updateLabels(){
  labelLayer.clearLayers(); if(!segs.length)return; const b=map.getBounds().pad(-0.02);
  segs.forEach(s=>{
    const vis=[];
    s.lines.forEach(line=>{for(let i=0;i<line.length-1;i++){
      const a=line[i],c=line[i+1],n=Math.max(1,Math.ceil(Math.hypot(c[0]-a[0],c[1]-a[1])/0.00003));
      for(let k=0;k<=n;k++){const p=[a[0]+(c[0]-a[0])*k/n,a[1]+(c[1]-a[1])*k/n]; if(b.contains(p))vis.push(p);}}});
    if(!vis.length)return;
    const m=vis[Math.floor(vis.length/2)], role=s.roles.length>0, col=role?(s.roles.includes("algorithm")?ROLEC.algorithm:s.roles.includes("closest")?ROLEC.closest:ROLEC["GPS label"]):"#222";
    const txt=role?`${s.id}<br><span style="font-size:10px">${s.roles.join(" + ")}</span>`:s.id;
    L.marker(m,{interactive:false,pane:"labels",icon:L.divIcon({className:"",html:`<div class="segl${role?" role":""}" style="color:${col};border-color:${role?col:"#bbb"}">${txt}</div>`,iconSize:[0,0]})}).addTo(labelLayer);
  });
}
map.on("moveend",updateLabels);

const ROWS=[
 {role:"viterbi",field:"algo_verdict",pre:"ba_",row:"rowA",lab:"la",name:"ALGORITHM (red)",col:"#d62728",body:"algorithm"},
 {role:"closest",field:"closest_verdict",pre:"bc_",row:"rowC",lab:"lc",name:"CLOSEST (green)",col:"#2ca02c",body:"closest",dist:"closest_dist_ft"},
 {role:"label",field:"label_verdict",pre:"bl_",row:"rowL",lab:"ll",name:"PROVIDED LABEL (blue)",col:"#1f78ff",body:"label",dist:"label_dist_ft"}];
// null = this row needs its own verdict; {none:true} = nothing to judge; {same:j} = same segment as row j
function cover(d,i){ if(i===0||i===2&&d.roles.label===null)return null; const id=d.roles[ROWS[i].role]; if(id===null)return {none:true};
  for(let j=0;j<i;j++){ if(d.roles[ROWS[j].role]===id)return {same:j}; } return null; }
function nextStage(d){ for(let i=0;i<3;i++){ if(cover(d,i)===null&&!d[ROWS[i].field])return i; } return -1; }
function setSel(prefix,v){["c","i","u"].forEach(k=>document.getElementById(prefix+k).classList.remove("sel"));
  const k={correct:"c",incorrect:"i",unsure:"u"}[v]; if(k)document.getElementById(prefix+k).classList.add("sel");}
function renderControls(){
  const d=data,r=d.roles;
  ROWS.forEach((R,i)=>{
    const id=r[R.role], cv=cover(d,i), need=cv===null, dist=R.dist?d[R.dist]:null; let txt;
    if(need) txt=`<span><b style="color:${R.col}">${R.name} &nbsp;${nz(id)}</b>${dist!=null?` &nbsp;(${dist.toFixed(0)} ft away)`:""}<br>`+
        (i===0&&id===null?"Left unlabeled - is that right?":i===2&&id===null?"NO provided label - is that right?":"Is this the right road?")+`</span>`;
    else if(cv.none) txt=`<span><b style="color:${R.col}">${R.name}</b>: no segment within the search radius - not counted</span>`;
    else txt=`<span><b style="color:${R.col}">${R.name} ${id}</b> is the SAME segment as the ${ROWS[cv.same].name.split(" ")[0].toLowerCase()} - that verdict counts for both</span>`;
    document.getElementById(R.lab).innerHTML=txt;
    const v=d[R.field]; setSel(R.pre,v==="na"?null:v);
    ["c","i","u"].forEach(k=>document.getElementById(R.pre+k).disabled=!need);
    const el=document.getElementById(R.row); el.classList.toggle("active",stage===i&&need); el.classList.toggle("off",!need);
  });
  const R=ROWS[stage], id=r[R.role];
  document.getElementById("q").textContent=stage===0?
    (r.viterbi!==null?"Is the RED (algorithm) segment the correct road for this GPS point? Check it against the segment numbers around it."
                     :"The algorithm left this point UNLABELED. Is that correct (no road really matches it)?"):
    (id===null?"This point has NO provided label. Mark INCORRECT if a road should have been labeled, CORRECT if no road really matches it."
               :`Now the ${R.name} segment ${id}: is it the correct road for this GPS point?`);
}
async function load(i,keepView){ const r=await fetch("/api/sample/"+i); const d=await r.json();
  const nx=nextStage(d); stage=(d.algo_verdict&&nx>0)?nx:0; render(d,keepView); }
async function refreshStats(){ const r=await (await fetch("/api/state")).json(); total=r.total;
  document.getElementById("stats").innerHTML=r.lines.map(esc).join("<br>")+"<br>(saved to "+esc(r.file)+")"; }
async function go(i){ if(i<0||i>=total)return; cur=i; await load(i); history.replaceState(null,"","#"+i); }
async function mark(i,v){
  const body={sample_id:data.sample_id}; body[ROWS[i].body]=v;
  await fetch("/api/verdict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  await refreshStats();
  const d=await (await fetch("/api/sample/"+cur)).json(), nx=nextStage(d);
  if(nx===-1){                                                 // everything judged -> next sample
    if(cur<total-1) go(cur+1); else { stage=0; render(d,true); alert("Last sample done.\n\n"+document.getElementById("stats").innerText); }
  } else { stage=nx; render(d,true); }
}
document.addEventListener("keydown",e=>{const k=e.key.toLowerCase(), v={c:"correct",i:"incorrect",u:"unsure"}[k];
  if(v) mark(stage,v);
  else if(e.key==="ArrowLeft")go(cur-1); else if(e.key==="ArrowRight")go(cur+1);});
(async()=>{ await refreshStats(); const st=await (await fetch("/api/state")).json(); const h=parseInt(location.hash.slice(1)); go(Number.isInteger(h)&&h>=0&&h<total?h:st.start); })();
</script></body></html>"""


class WebReview:
    """Serves the review page and stores verdicts (same files as the Tk window)."""

    def __init__(self, sset, view, gdf, path, run, api_key, radius):
        import threading
        self.sset = sset.reset_index(drop=True)
        self.view, self.path, self.run = view, path, run
        self.lock = threading.Lock()
        self.records = {}
        if path.exists():
            self.records = {r["sample_id"]: r for r in pd.read_csv(path).to_dict("records")}
            for r in self.records.values():
                if r.get("label_verdict") == "na":
                    r["label_verdict"] = ""
        # segment geometries in lon/lat, same row order as view.geoms
        self.ll = gdf[["Seg_ID", "geometry"]].to_crs("EPSG:4326").reset_index(drop=True).geometry.to_numpy()
        self.html = (WEB_HTML.replace("__KEY__", api_key or "").replace("__MAXM__", str(MAX_DIST_M))
                     .replace("__R0__", str(radius)).replace("__MAXFT__", str(MAX_DIST_FT)))

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _clean(v):
        if v is None:
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return None if np.isnan(v) else round(float(v), 6)
        if isinstance(v, (pd.Timestamp, datetime)):
            return v.strftime("%Y-%m-%d %H:%M:%S")
        if v is pd.NA or v is pd.NaT:
            return None
        return v

    def _pt(self, r):
        c = self._clean
        sid = lambda k: to_int(r.get(k))
        dist = r.get("distance_ft")
        return dict(lat=c(r["lat"]), lon=c(r["lon"]), label=sid("label"), Seg_ID=sid("Seg_ID"),
                    emission_Seg_ID=sid("emission_Seg_ID"), closest_Seg_ID=sid("closest_Seg_ID"),
                    distance_ft=None if dist is None or pd.isna(dist) else round(float(dist), 1),
                    emission=c(None if r.get("emission") is None else r.get("emission")),
                    pt_heading=None if pd.isna(r.get("pt_heading", np.nan)) else round(float(r["pt_heading"]), 1),
                    status=str(r.get("status", "")), timestamp=c(pd.Timestamp(r["timestamp"])))

    @staticmethod
    def _v(rec, key):
        v = rec.get(key) if rec else None
        return v if isinstance(v, str) and v else ""

    def state(self):
        rv = pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS)
        cols = ("verdict", "closest_verdict", "label_verdict")
        done = np.array([all(self._v(self.records.get(s), c) for c in cols)
                         for s in self.sset["sample_id"]], dtype=bool)
        start = int(np.argmax(~done)) if (~done).any() else 0
        return dict(total=len(self.sset), start=start, file=self.path.name,
                    lines=["ALGORITHM (red):  " + short_summary(summarize(self.sset, rv, "verdict")),
                           "CLOSEST (green):  " + short_summary(summarize(self.sset, rv, "closest_verdict")),
                           "PROVIDED LABEL (blue):  " + short_summary(summarize(self.sset, rv, "label_verdict"))])

    def sample(self, i):
        v, s = self.view, self.sset.iloc[i]
        rid = int(s["row_id"])
        row = v.m.loc[rid]
        px, py = float(row["x_m"]), float(row["y_m"])
        pt = shapely.Point(px, py)
        roles = v.roles(row)
        hits = set(int(h) for h in v.tree.query(shapely.box(px - WEB_FETCH_M, py - WEB_FETCH_M,
                                                          px + WEB_FETCH_M, py + WEB_FETCH_M)))
        for sid in roles.values():                      # role segments even if far away
            j = v.seg_index.get(sid) if sid is not None else None
            if j is not None:
                hits.add(j)
        role_of = {}
        for key, name, _ in ROLES:
            if roles[key] is not None:
                role_of.setdefault(roles[key], []).append(name)
        segs = []
        for h in sorted(hits):
            if np.isnan(v.seg_ids[h]):
                continue
            sid = int(v.seg_ids[h])
            lines = [[[y, x] for x, y in np.asarray(p.coords)[:, :2]] for p in shapely.get_parts(self.ll[h])]
            segs.append(dict(id=sid, roles=role_of.get(sid, []), lines=lines,
                             dist_ft=float(shapely.distance(v.geoms[h], pt)) / 0.3048))
        p = int(v.pos[rid])
        lo, hi = max(0, p - TRAIL_N), min(len(v.bt), p + TRAIL_N + 1)
        sub = v.bt.iloc[lo:hi].copy()
        sub["k"] = np.arange(lo, hi) - p
        dt = (sub["timestamp"] - row["timestamp"]).dt.total_seconds().abs()
        sub = sub[dt <= TRAIL_SECONDS]
        nb = []
        for ridx, r in sub.iterrows():
            if r["k"] != 0:
                d = self._pt(r)
                d["k"] = int(r["k"])
                nb.append(d)
        trail = [[float(r["lat"]), float(r["lon"])] for _, r in sub.iterrows()]
        rec = self.records.get(s["sample_id"])
        cd = v._dist_ft(roles["closest"], px, py)
        ld = v._dist_ft(roles["label"], px, py)
        return dict(sample_id=s["sample_id"], sample_type=s["sample_type"], roles=roles,
                    point=self._pt(row), segments=segs, neighbours=nb, trail=trail,
                    closest_dist_ft=cd, algo_verdict=self._v(rec, "verdict") or None,
                    closest_verdict=self._v(rec, "closest_verdict") or None,
                    label_dist_ft=ld, label_verdict=self._v(rec, "label_verdict") or None)

    def mark(self, sample_id, algorithm=None, closest=None, label=None):
        ok = ("correct", "incorrect", "unsure")
        given = {"verdict": algorithm, "closest_verdict": closest, "label_verdict": label}
        for v in given.values():
            if v is not None and v not in ok:
                raise ValueError(v)
        s = self.sset[self.sset["sample_id"] == sample_id].iloc[0]
        row = self.view.m.loc[int(s["row_id"])]
        roles = self.view.roles(row)
        px, py = float(row["x_m"]), float(row["y_m"])
        dist = lambda sid: self.view._dist_ft(sid, px, py)
        blank = lambda x: "" if x is None else x
        rnd = lambda x: "" if x is None else round(x, 1)
        with self.lock:
            rec = dict(self.records.get(sample_id) or {})
            rec.update(sample_id=sample_id, sample_type=s["sample_type"], run=self.run,
                       shown_Seg_ID=blank(roles["viterbi"]),
                       shown_closest_Seg_ID=blank(roles["closest"]),
                       shown_label_Seg_ID=blank(roles["label"]),
                       closest_distance_ft=rnd(dist(roles["closest"])),
                       label_distance_ft=rnd(dist(roles["label"])),
                       shown_status=row.get("status", ""),
                       reviewed_at=datetime.now().isoformat(timespec="seconds"))
            for col, v in given.items():
                rec[col] = v or self._v(rec, col)
            # no closest segment -> nothing to judge, "na" (not counted).
            # A missing provided label is NOT auto-filled: the reviewer judges it.
            if roles["closest"] is None:
                rec["closest_verdict"] = "na"
            # two roles on the SAME segment share one verdict
            groups = {}
            for col, key in (("verdict", "viterbi"), ("closest_verdict", "closest"), ("label_verdict", "label")):
                if roles[key] is not None:
                    groups.setdefault(roles[key], []).append(col)
            for cols in groups.values():
                if len(cols) > 1:
                    just_set = [c for c in cols if given[c]]
                    val = given[just_set[0]] if just_set else next((self._v(rec, c) for c in cols if self._v(rec, c)), "")
                    for c in cols:
                        rec[c] = val
            self.records[sample_id] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS).to_csv(self.path, index=False)

    def table(self):
        return summarize(self.sset, pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS))

    def col_table(self, col):
        return summarize(self.sset, pd.DataFrame(list(self.records.values()), columns=REVIEW_COLS), col)

    # ---- server --------------------------------------------------------
    def serve(self, port, open_browser=True):
        import json
        import webbrowser
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        app = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body, ctype):
                b = body if isinstance(body, bytes) else body.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)

            def _json(self, obj, code=200):
                self._send(code, json.dumps(obj, allow_nan=False), "application/json")

            def do_GET(self):
                try:
                    if self.path.split("?")[0] == "/":
                        self._send(200, app.html, "text/html; charset=utf-8")
                    elif self.path == "/api/state":
                        self._json(app.state())
                    elif self.path.startswith("/api/sample/"):
                        i = int(self.path.rsplit("/", 1)[1])
                        if not 0 <= i < len(app.sset):
                            return self._json({"error": "no such sample"}, 404)
                        self._json(app.sample(i))
                    else:
                        self._send(404, "not found", "text/plain")
                except Exception as e:           # show the cause in the terminal AND the browser
                    import traceback
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)

            def do_POST(self):
                try:
                    if self.path != "/api/verdict":
                        return self._send(404, "not found", "text/plain")
                    n = int(self.headers.get("Content-Length", 0))
                    d = json.loads(self.rfile.read(n))
                    app.mark(d["sample_id"], d.get("algorithm"), d.get("closest"), d.get("label"))
                    self._json({"ok": True})
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)

        srv = None
        for p in range(port, port + 20):
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", p), H)
                break
            except OSError:
                continue
        if srv is None:
            raise SystemExit(f"Could not open a local port ({port}-{port + 19}). Use --port.")
        url = f"http://127.0.0.1:{srv.server_address[1]}/"
        print(f"\nReview page running at {url}")
        print("It opens in your browser. Verdicts are saved after every click; press Ctrl+C here when done.")
        if open_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_create(a):
    if a.set.exists():
        if not a.force:
            raise SystemExit(
                f"{a.set} already exists. It is a frozen sample, so it is not replaced by accident.\n"
                f"  * To judge the existing sample:  python {Path(__file__).name} review --run <name>\n"
                f"  * To draw a NEW sample:          add --force (the old sample, its verdicts and caches are archived first)\n"
                f"  * To keep both:                  add --set <other_file.csv>")
        # Old verdicts refer to the old sample's IDs (P041, G007, ...), which a new sample reuses
        # for different points -- so archive them together with the old set and cached results.
        backup = a.set.parent / f"backup_{datetime.now():%Y%m%d_%H%M%S}"
        backup.mkdir(parents=True)
        s = a.set.stem
        old_files = [a.set, *a.set.parent.glob(f"{s}_matched_*.csv"),
                     *a.set.parent.glob(f"{s}_reviews_*.csv"), *a.set.parent.glob(f"{s}_summary.csv")]
        for f in old_files:
            if f.exists():
                shutil.move(str(f), backup / f.name)
        print(f"Archived the previous sample set, its verdicts and caches to {backup}\n")
    matched = get_matched(a.csv, a.zip, cache_path(a.set, a.run), a.rerun)
    matched = add_metric_xy(matched, metric_crs_for(matched))
    matched["had_provided_label"] = matched["label"].notna()
    print(matched["status"].value_counts().to_string(), "\n")

    purple_pop = matched[matched["status"] == "mismatch"]
    gray_pop = matched[matched["status"] == "unlabeled"]
    purple = spread_sample(purple_pop, a.n, a.seed)
    gray = spread_sample(gray_pop, a.n, a.seed)
    spread_report("Purple (mismatch)", purple_pop, purple)
    spread_report("Gray (unlabeled)", gray_pop, gray)
    for name, pop in (("purple", purple_pop), ("gray", gray_pop)):
        if len(pop) < a.n:
            print(f"WARNING: only {len(pop)} {name} points available (< {a.n}); took all of them.")

    def tidy(frame, prefix, kind):
        s = frame.copy()
        s["row_id"] = s.index
        s["sample_type"] = kind
        s["sample_id"] = [f"{prefix}{i:03d}" for i in range(1, len(s) + 1)]
        return s

    s = pd.concat([tidy(purple, "P", PURPLE), tidy(gray, "G", GRAY)])
    s = s.sample(frac=1, random_state=a.seed).reset_index(drop=True)   # review in mixed order
    out = pd.DataFrame({
        "order": np.arange(1, len(s) + 1),
        "sample_id": s["sample_id"],
        "sample_type": s["sample_type"],
        "row_id": s["row_id"],
        "lat": s["lat"],
        "lon": s["lon"],
        "timestamp": pd.to_datetime(s["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "label": s["label"].astype("Int64"),
        "had_provided_label": s["had_provided_label"],
        "sampled_Seg_ID": s["Seg_ID"].astype("Int64"),
        "sampled_distance_ft": s["distance_ft"].round(1),
        "source_csv": str(Path(a.csv).resolve()),
        "seed": a.seed,
    })
    a.set.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.set, index=False)
    print(f"\nSaved frozen sample set ({len(out)} points): {a.set.resolve()}")
    print(f"Next: python {Path(__file__).name} review --run {a.run}")


def cmd_review(a):
    sset = pd.read_csv(a.set).sort_values("order").reset_index(drop=True)
    csv = a.csv or sset["source_csv"].iloc[0]
    def check_same_points(m):
        """The sample set must refer to exactly the same GPS rows."""
        if sset["row_id"].max() >= len(m):
            raise SystemExit(f"{csv} has {len(m)} rows but the sample set needs row {sset['row_id'].max()}. "
                             f"Wrong CSV? Pass the original with --csv.")
        got = m.loc[sset["row_id"], ["lat", "lon"]].to_numpy(dtype=float)
        if not np.allclose(got, sset[["lat", "lon"]].to_numpy(dtype=float), atol=1e-7):
            raise SystemExit("Sample set coordinates do not match this CSV (different file or row order). "
                             "Pass the original with --csv.")

    matched = get_matched(csv, a.zip, cache_path(a.set, a.run), a.rerun, validate=check_same_points)

    crs = metric_crs_for(matched)
    matched = add_metric_xy(matched, crs)
    gdf = load_segments(a.zip)
    view = SampleView(matched, gdf, crs, radius=a.radius)

    if a.ui == "web":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        web = WebReview(sset, view, gdf, reviews_path(a.set, a.run), a.run,
                        os.getenv("CARTO_API_KEY"), a.radius)
        web.serve(a.port, open_browser=not a.no_browser)
        print("ALGORITHM (red)\n" + summary_text(web.table()))
        print("\nCLOSEST segment (green)\n" + summary_text(web.col_table("closest_verdict")))
        print("\nPROVIDED LABEL (blue)\n" + summary_text(web.col_table("label_verdict")))
        return

    print("Opening the review window - it may start behind other windows. "
          "Close it when done; verdicts are saved after every click.")
    try:
        app = ReviewApp(sset, view, reviews_path(a.set, a.run), a.run)
    except ImportError as e:
        raise SystemExit(
            f"Cannot open the review window: {e}\n"
            "tkinter is missing from this Python. Install it, then run again:\n"
            "  macOS (Homebrew): brew install python-tk@3.12   (match your Python version)\n"
            "  Ubuntu/Debian:    sudo apt install python3-tk\n"
            "  conda:            conda install tk\n"
            "  Windows:          re-run the python.org installer and tick 'tcl/tk and IDLE'")
    except Exception as e:
        if type(e).__name__ == "TclError":
            raise SystemExit(
                f"Cannot open the review window: {e}\n"
                "Python has tkinter but no display to draw on. This happens over SSH without "
                "X forwarding, in some Docker/remote shells, or in WSL without WSLg. "
                "Run the script in a desktop session on your own machine.")
        raise
    app.run_loop()
    print(summary_text(app.table()))


def cmd_report(a):
    sset = pd.read_csv(a.set)
    pattern = f"{a.set.stem}_reviews_{a.run or '*'}.csv"
    files = sorted(a.set.parent.glob(pattern))
    if not files:
        raise SystemExit(f"No review files matching {a.set.parent / pattern}")
    methods = (("algorithm", "verdict", "ALGORITHM (red)"),
               ("closest", "closest_verdict", "CLOSEST segment (green)"),
               ("provided_label", "label_verdict", "PROVIDED LABEL (blue)"))
    pairs = (("algorithm", "verdict", "closest", "closest_verdict"),
             ("algorithm", "verdict", "provided_label", "label_verdict"))
    tables, h2h = [], []
    for f in files:
        run = f.stem.split("_reviews_", 1)[1]
        rv = pd.read_csv(f)
        print(f"=== run '{run}' ===")
        have = {}
        for name, col, title in methods:
            t = summarize(sset, rv, col)
            have[name] = (t["reviewed"] > 0).any()
            if have[name] or name == "algorithm":
                print(title + "\n" + summary_text(t) + "\n")
            else:
                print(title + "\n(no verdicts in this run)\n")
            t = t.copy()
            t.insert(0, "method", name)
            t.insert(0, "run", run)
            tables.append(t)
        for an, ac, bn, bc in pairs:
            h = head_to_head(sset, rv, ac, bc)
            if h is None or not have.get(bn):
                continue
            print(f"Head to head, {an} vs {bn} (points where both were judged correct/incorrect):")
            for r in h.itertuples():
                print(f"  {r.group.capitalize():8s} compared {r.compared:3d} | both correct {r.both_correct:3d} | "
                      f"{an} only {r.first_only:3d} | {bn} only {r.second_only:3d} | neither {r.neither:3d}")
            print()
            h.insert(0, "comparison", f"{an} vs {bn}")
            h.insert(0, "run", run)
            h2h.append(h)
    out = a.set.with_name(f"{a.set.stem}_summary.csv")
    pd.concat(tables, ignore_index=True).round(1).to_csv(out, index=False)
    print(f"Saved {out}")
    if h2h:
        out2 = a.set.with_name(f"{a.set.stem}_head_to_head.csv")
        pd.concat(h2h, ignore_index=True).to_csv(out2, index=False)
        print(f"Saved {out2}   (first_only = only the first method in 'comparison' was right)")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--set", type=Path, default=DEFAULT_SET, help=f"sample-set CSV (default {DEFAULT_SET})")
    common.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="road-segment shapefile zip")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", parents=[common], help="draw and freeze a sample set")
    c.add_argument("csv", help="GPS CSV (raw, or already matched with a `status` column)")
    c.add_argument("--n", type=int, default=100, help="points per group (default 100)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--run", default="baseline", help="name of the algorithm run (default baseline)")
    c.add_argument("--rerun", action="store_true", help="ignore cached pipeline output")
    c.add_argument("--force", action="store_true", help="overwrite an existing sample set")
    c.set_defaults(fn=cmd_create)

    r = sub.add_parser("review", parents=[common], help="open the review window")
    r.add_argument("--run", default="baseline", help="algorithm run name; verdicts are stored per run")
    r.add_argument("--csv", help="source GPS CSV (default: the one recorded in the sample set)")
    r.add_argument("--radius", type=float, default=100.0, help="initial view radius in metres (default 100)")
    r.add_argument("--rerun", action="store_true", help="re-run the pipeline instead of using the cache")
    r.add_argument("--ui", choices=["web", "tk"], default="web",
                   help="web: map in your browser like test1.py (default); tk: plain desktop window")
    r.add_argument("--port", type=int, default=8765, help="local port for --ui web (default 8765)")
    r.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    r.set_defaults(fn=cmd_review)

    p = sub.add_parser("report", parents=[common], help="print % correct")
    p.add_argument("--run", help="only this run (default: all runs)")
    p.set_defaults(fn=cmd_report)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()