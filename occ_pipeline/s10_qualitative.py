#!/usr/bin/env python3
"""STAGE 10 - qualitative examples as SVG (one file per sample and layout), for choosing paper figures.

Selection (default): boxes where ShiftFit beats PointNet by at least --min-gain F1 points (within 1 voxel), plus the
--n-bad worst cases where ShiftFit falls short of PointNet or of the top-slice fit by at least --min-gain. Boxes where the
two are close are skipped. --all draws every box, --samples draws the given ones.

Two layouts per box:
  <out>/views/<sample>.svg    top view + side view (shared horizontal axis = LiDAR -> box direction, LiDAR on the left),
                              placed side by side or stacked, whichever is larger for that scene. LiDAR pictogram with arrows
                              over its forward hemisphere. Empty stretches along the LiDAR -> box axis are cut out and marked
                              with a dotted break line.
  <out>/corner/<sample>.svg   oblique overview (scan, camera points, hidden GT, all boxes) and one panel per method with its
                              box and its regenerated voxels (filled = exact, light = within 1 voxel, x = > 1 voxel off,
                              hollow = hidden GT voxel missed). Panel sizes adapt to the shape of each scene.
Both end with a one-row method legend; the metrics (F1 ≤1 voxel / exact, precision / recall within 1 voxel, Hausdorff and chamfer distance, IoU with the label) go to LaTeX: tables/<sample>.tex and metrics_tables.tex. F1 within 1 voxel / exact, precision / recall within 1 voxel, Hausdorff and chamfer distance of
the voxel sets (cm), IoU of the box with the hand label (%). Scores are recomputed exactly like s9_compare_methods.py.
Plus <out>/index.html (contact sheet: good cases, then bad cases) and <out>/ranking.csv (all boxes).

    python s10_qualitative.py --work work_v3 --pred work_v3/stage6/pred_cv_graded.npz
    python s10_qualitative.py ... --samples occluded_boxes_17_u0_orig000 --az 55 --el 35
    python s10_qualitative.py ... --all --with-ceiling
Pure Python + NumPy; the SVGs are plain, editable files (Inkscape / Illustrator).
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np

from common import Gates, banner, progress, read_csv, region_mask, step, write_csv
from occupancy_tolerance_eval import cell_classes, prf_level
from s8_tolerance_breakdown import cells, choices_for
from s9_compare_methods import dist_stats, obb_iou
from shiftgrid import ShiftGrid, envelope_half
from visualize_scene import regen_points

# ---- palette (shared with the paper figures) -----------------------------------------------------------------------------
INK, MUTED, RULE, PAPER = "#23262B", "#6B665E", "#D8D0C2", "#FFFFFF"
C_SCAN, C_CAM, C_HID = "#A9A298", "#E2A77F", "#3E4A57"
METH = {  # key -> (label, short label, colour, dash)
    "ours": ("ShiftFit (ours)", "ShiftFit", "#0F7266", None),
    "pointnet": ("PointNet OBB", "PointNet OBB", "#D29A35", "6 3"),
    "cv": ("Top-slice fit", "Top-slice fit", "#A34230", "2.2 2.2"),
    "manual": ("Hand label", "Hand label", "#8A6CA6", "8 2.5 2 2.5"),
    "ceiling": ("Oracle shift (GT)", "Oracle shift", "#6B665E", "1 2"),
}
S9NAMES = {"ours": ("ShiftFit (ours)", "CV + learned face shifts (ours)"), "pointnet": ("PointNet OBB",),
           "cv": ("Top-slice fit", "Traditional CV"), "manual": ("Hand label", "Manual label")}
FONT = "Helvetica, Arial, sans-serif"
EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
W_MAX = 720


def corners(box):
    c, d, R = box
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return c + (s * d / 2) @ R.T


class Squeeze:
    """Piecewise-linear map of the LiDAR->box coordinate that shrinks empty stretches longer than gap_min to `keep`."""

    def __init__(self, values, intervals=(), gap_min=0.25, keep=0.05, bin_=0.02):
        v = np.asarray(values, float)
        ends = np.r_[v, [x for iv in intervals for x in iv]]
        lo, hi = ends.min() - bin_, ends.max() + bin_
        nb = int(np.ceil((hi - lo) / bin_)) + 1
        occ = np.bincount(np.clip(((v - lo) / bin_).astype(int), 0, nb - 1), minlength=nb) >= 2
        for a, b in intervals:
            occ[int((a - lo) / bin_):int((b - lo) / bin_) + 1] = True
        self.gaps, run = [], None
        for b in range(nb):
            if not occ[b]:
                run = b if run is None else run
            else:
                if run is not None and (b - run) * bin_ >= gap_min:
                    self.gaps.append((lo + (run + 1) * bin_, lo + (b - 1) * bin_))
                run = None
        self.keep = keep

    def __call__(self, x):
        x = np.asarray(x, float)
        shift = np.zeros_like(x)
        for a, b in self.gaps:
            shift[x >= b] += (b - a) - self.keep
            m = (x > a) & (x < b)
            shift[m] += (x[m] - a) * (1 - self.keep / (b - a))
        return x - shift

    def breaks(self):
        out, cut = [], 0.0
        for a, b in self.gaps:
            out.append(a - cut + self.keep / 2)
            cut += (b - a) - self.keep
        return out


class View:
    """Orthographic projection in the frame (u = LiDAR->box, v = z x u, z). Screen x right, y up; depth larger = nearer."""

    def __init__(self, kind, B, az=40.0, el=28.0):
        u, v, z = B[:, 0], B[:, 1], B[:, 2]
        if kind == "top":
            self.r, self.up, self.d = u, v, z
        elif kind == "side":
            self.r, self.up, self.d = u, z, -v
        else:
            a, e = np.radians(az), np.radians(el)
            d = np.cos(e) * (np.cos(a) * -u + np.sin(a) * v) + np.sin(e) * z
            r = np.cross(z, d)
            r /= np.linalg.norm(r)
            self.r, self.up, self.d = r, np.cross(d, r), d

    def __call__(self, Q):                              # Q: points already relative to the box centre
        Q = np.atleast_2d(Q)
        return np.c_[Q @ self.r, Q @ self.up], Q @ self.d

    def dir2(self, vec):
        return np.array([vec @ self.r, vec @ self.up])


class Canvas:
    def __init__(self, w=W_MAX, h=0):
        self.w, self.h, self.out = w, h, []

    def add(self, s):
        self.out.append(s)

    def text(self, x, y, s, size=10, fill=INK, anchor="start", weight="normal", raw=False):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s if raw else html.escape(s)}</text>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:.0f}" height="{self.h:.0f}" viewBox="0 0 {self.w:.0f} {self.h:.0f}" font-family="{FONT}">\n'
                f'<rect width="{self.w:.0f}" height="{self.h:.0f}" fill="{PAPER}"/>\n' + "\n".join(self.out) + "\n</svg>\n")


def extent(view, Q_pts, Q_fixed):
    S2, _ = view(Q_pts) if len(Q_pts) else (np.zeros((0, 2)), None)
    Sf, _ = view(Q_fixed)
    lo, hi = Sf.min(0), Sf.max(0)
    if len(S2):
        lo, hi = np.minimum(lo, np.percentile(S2, 0.5, axis=0)), np.maximum(hi, np.percentile(S2, 99.5, axis=0))
    return lo, hi


class Panel:
    def __init__(self, cv, x0, y0, w, h, view, lo, hi, scale):
        self.cv, self.x0, self.y0, self.w, self.h, self.view, self.s = cv, x0, y0, w, h, view, scale
        self.mid = (lo + hi) / 2
        self.occ, self.title_w = [], 0.0                                      # screen positions already drawn (for the scale-bar placement)

    def xy(self, Q):
        S, dep = self.view(Q)
        return self.x0 + self.w / 2 + (S[:, 0] - self.mid[0]) * self.s, self.y0 + self.h / 2 - (S[:, 1] - self.mid[1]) * self.s, dep

    def clip(self, cid, open_=True):
        if open_:
            self.cv.add(f'<clipPath id="{cid}"><rect x="{self.x0:.1f}" y="{self.y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}"/></clipPath><g clip-path="url(#{cid})">')
        else:
            self.cv.add("</g>")

    def points(self, Q, colour, r=1.0, opacity=1.0):
        if len(Q) == 0:
            return
        X, Y, dep = self.xy(Q)
        self.occ.append(np.c_[X, Y])
        self.cv.add(f'<g fill="{colour}" fill-opacity="{opacity}">' + "".join(f'<circle cx="{X[i]:.1f}" cy="{Y[i]:.1f}" r="{r}"/>' for i in np.argsort(dep)) + "</g>")

    def box(self, Qc, colour, dash=None, width=1.6, opacity=1.0):
        X, Y, _ = self.xy(Qc)
        for a_, b_ in EDGES:
            self.occ.append(np.c_[np.linspace(X[a_], X[b_], 6), np.linspace(Y[a_], Y[b_], 6)])
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.cv.add(f'<g stroke="{colour}" stroke-width="{width}" stroke-opacity="{opacity}" fill="none" stroke-linecap="round"{da}>'
                    + "".join(f'<line x1="{X[a]:.1f}" y1="{Y[a]:.1f}" x2="{X[b]:.1f}" y2="{Y[b]:.1f}"/>' for a, b in EDGES) + "</g>")

    def cells(self, Qp, classes, colour, Qm, vs):
        q = max(2.2, vs * self.s * 0.78)
        items = []
        if len(Qp):
            X, Y, dep = self.xy(Qp)
            self.occ.append(np.c_[X, Y])
            items += [(dep[i], "p", X[i], Y[i], int(classes[i])) for i in range(len(X))]
        if len(Qm):
            X, Y, dep = self.xy(Qm)
            self.occ.append(np.c_[X, Y])
            items += [(dep[i], "m", X[i], Y[i], 0) for i in range(len(X))]
        items.sort(key=lambda t: t[0])
        out = []
        for _, kind, x, y, k in items:
            if kind == "m":
                out.append(f'<rect x="{x - q / 2:.1f}" y="{y - q / 2:.1f}" width="{q:.1f}" height="{q:.1f}" fill="#FFFFFF" fill-opacity="0.6" stroke="{C_HID}" stroke-width="0.7"/>')
            elif k == 4:
                h = q * 0.45
                out.append(f'<path d="M{x - h:.1f},{y - h:.1f}L{x + h:.1f},{y + h:.1f}M{x - h:.1f},{y + h:.1f}L{x + h:.1f},{y - h:.1f}" stroke="{INK}" stroke-width="1.1"/>')
            else:
                out.append(f'<rect x="{x - q / 2:.1f}" y="{y - q / 2:.1f}" width="{q:.1f}" height="{q:.1f}" fill="{colour}" fill-opacity="{1.0 if k == 0 else 0.42}" stroke="#FFFFFF" stroke-width="0.5"/>')
        self.cv.add("<g>" + "".join(out) + "</g>")

    def frame(self, title=None):
        self.cv.add(f'<rect x="{self.x0:.1f}" y="{self.y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
        if title:
            self.title_w = 8 + 5.9 * len(title)
            self.cv.add(f'<rect x="{self.x0 + 1:.1f}" y="{self.y0 + 1:.1f}" width="{8 + 5.9 * len(title):.1f}" height="15" fill="#FFFFFF" fill-opacity="0.85"/>')
            self.cv.text(self.x0 + 5, self.y0 + 12, title, size=10, weight="bold")

    def scalebar(self, metres=0.1, label="10 cm"):
        """10 cm bar in the corner of the panel that is emptiest (top right preferred; the title owns the top left)."""
        L = metres * self.s
        bw, bh, m = max(L, 30) + 8, 20, 5
        occ = np.vstack(self.occ) if self.occ else np.zeros((0, 2))
        corners = {"tr": (self.x0 + self.w - m - bw, self.y0 + m), "br": (self.x0 + self.w - m - bw, self.y0 + self.h - m - bh),
                   "bl": (self.x0 + m, self.y0 + self.h - m - bh), "tl": (self.x0 + m, self.y0 + m + (16 if self.title_w else 0))}
        best, bx, by = None, 0, 0
        for key, (x, y) in corners.items():
            n = int(np.sum((occ[:, 0] > x - 2) & (occ[:, 0] < x + bw + 2) & (occ[:, 1] > y - 2) & (occ[:, 1] < y + bh + 2))) if len(occ) else 0
            if best is None or n < best:                                                # strictly fewer points wins; ties keep the earlier (preferred) corner
                best, bx, by = n, x, y
        x, y = bx + (bw - L) / 2, by + bh - 3
        self.cv.add(f'<path d="M{x:.1f},{y - 3:.1f}V{y:.1f}H{x + L:.1f}V{y - 3:.1f}" stroke="{INK}" stroke-width="1" fill="none"/>')
        self.cv.text(x + L / 2, y - 6, label, size=8.5, fill=MUTED, anchor="middle")

    def vbreak(self, u_screen_val):
        """dotted vertical line + '//' marks where an empty stretch along the horizontal axis was cut out."""
        X = self.x0 + self.w / 2 + (u_screen_val - self.mid[0]) * self.s
        self.cv.add(f'<line x1="{X:.1f}" y1="{self.y0 + 3:.1f}" x2="{X:.1f}" y2="{self.y0 + self.h - 3:.1f}" stroke="{MUTED}" stroke-width="0.8" stroke-dasharray="1.5 2.5"/>')
        for yy in (self.y0, self.y0 + self.h):
            self.cv.add(f'<path d="M{X - 5:.1f},{yy + 3:.1f}l4,-6M{X + 1:.1f},{yy + 3:.1f}l4,-6" stroke="{MUTED}" stroke-width="1"/>'
                        f'<rect x="{X - 2.5:.1f}" y="{yy - 3.5:.1f}" width="2" height="7" fill="#FFFFFF"/>')

    def lidar(self, Q_origin, fwd2, n_arrows=7):
        """LiDAR pictogram with arrows spread over its forward hemisphere (projected forward direction fwd2, screen y up)."""
        X, Y, _ = self.xy(np.atleast_2d(Q_origin))
        X, Y = float(X[0]), float(Y[0])
        f = fwd2 / (np.linalg.norm(fwd2) + 1e-12)
        base = np.arctan2(-f[1], f[0])                                       # screen angle (y down)
        parts = []
        for t in np.linspace(-np.pi / 2, np.pi / 2, n_arrows):
            a = base + t
            ca, sa = np.cos(a), np.sin(a)
            x1, y1, x2, y2 = X + 7 * ca, Y + 7 * sa, X + 17 * ca, Y + 17 * sa
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{MUTED}" stroke-width="0.9" marker-end="url(#ah)"/>')
        parts.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="5" fill="{INK}"/><circle cx="{X + 1.8 * np.cos(base):.1f}" cy="{Y + 1.8 * np.sin(base):.1f}" r="1.6" fill="#FFFFFF"/>')
        self.cv.add("".join(parts))


DEFS = f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0L10,5L0,10z" fill="{MUTED}"/></marker></defs>'


def legend_width(items):
    return sum((18 if k == "line" else 11) + 5.1 * len(l) + 9 for k, _, l in items)


def top_legend(cv, y, items, x_right=None):
    """compact legend items (kind, colour, label) right-aligned on one row."""
    widths = [(18 if k == "line" else 11) + 5.1 * len(l) + 9 for k, _, l in items]
    x = (x_right or cv.w - 8) - sum(widths)
    for (kind, col, lab), w in zip(items, widths):
        if kind == "dot":
            cv.add(f'<circle cx="{x + 3:.1f}" cy="{y - 3.5:.1f}" r="2.6" fill="{col}"/>')
        elif kind == "sq":
            cv.add(f'<rect x="{x:.1f}" y="{y - 7.5:.1f}" width="7" height="7" fill="{col}"/>')
        elif kind == "sql":
            cv.add(f'<rect x="{x:.1f}" y="{y - 7.5:.1f}" width="7" height="7" fill="{col}" fill-opacity="0.42"/>')
        elif kind == "x":
            cv.add(f'<path d="M{x:.1f},{y - 7.5:.1f}l7,7m0,-7l-7,7" stroke="{INK}" stroke-width="1.1"/>')
        elif kind == "hollow":
            cv.add(f'<rect x="{x:.1f}" y="{y - 7.5:.1f}" width="7" height="7" fill="none" stroke="{C_HID}" stroke-width="0.8"/>')
        cv.text(x + (11 if kind != "line" else 18), y, lab, size=9.5)
        x += w


def method_legend(cv, x, y, order):
    """one row: line style / colour of every box source (the numbers go to the LaTeX tables)."""
    for k in order:
        lab, _, col, dash = METH[k]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(f'<line x1="{x}" y1="{y - 3.5}" x2="{x + 18}" y2="{y - 3.5}" stroke="{col}" stroke-width="2.2"{da}/>')
        cv.text(x + 23, y, lab, size=9.5, weight="bold" if k == "ours" else "normal")
        x += 23 + 5.3 * len(lab) + 16
    return x


def tex_metrics(title, order, res, label):
    """metrics of one box as a LaTeX table (booktabs)."""
    cols = [("F1 $\\leq$ 1 vox (\\%)", "f1"), ("F1 exact (\\%)", "f1e"), ("P $\\leq$ 1 vox (\\%)", "p1"), ("R $\\leq$ 1 vox (\\%)", "r1"),
            ("Hausdorff (cm)", "haus"), ("Chamfer (cm)", "cham"), ("IoU with label (\\%)", "iou")]
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", "Method & " + " & ".join(c for c, _ in cols) + " \\\\", "\\midrule"]
    for k in order:
        vals = []
        for _, key in cols:
            v = res[k][key]
            t = "--" if (key == "iou" and k == "manual") or v is None else f"{v:.1f}"
            vals.append(f"\\textbf{{{t}}}" if k == "ours" else t)
        L.append((f"\\textbf{{{METH[k][1]}}}" if k == "ours" else METH[k][1]) + " & " + " & ".join(vals) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--pred", required=True, help="stage-6 cross-validation file of our model (e.g. work/stage6/pred_cv_graded.npz)")
    ap.add_argument("--pointnet", default=None, help="default <work>/stage9/pointnet_boxes.npz")
    ap.add_argument("--manual", default=None, help="default <work>/stage9/manual_boxes.npz")
    ap.add_argument("--out", default=None, help="default <work>/stage10")
    ap.add_argument("--samples", nargs="*", default=None, help="draw exactly these sample ids")
    ap.add_argument("--all", action="store_true", help="draw every box (no selection)")
    ap.add_argument("--min-gain", type=float, default=3.0, help="F1 points (within 1 voxel): keep boxes where ShiftFit beats PointNet by at least this much")
    ap.add_argument("--n-bad", type=int, default=4, help="... plus this many failure cases (ShiftFit below PointNet or top-slice fit by >= --min-gain)")
    ap.add_argument("--with-ceiling", action="store_true", help="also the oracle-shift box / panel")
    ap.add_argument("--az", type=float, default=40.0, help="corner view: azimuth from the LiDAR direction [deg]")
    ap.add_argument("--el", type=float, default=28.0, help="corner view: elevation [deg]")
    ap.add_argument("--crop", type=float, default=0.30, help="points within this margin around the box [m] (sides / back / top)")
    ap.add_argument("--crop-front", type=float, default=0.9, help="corner overview: this far towards the LiDAR [m] (views always reach the LiDAR)")
    ap.add_argument("--gap", type=float, default=0.25, help="empty stretches along the LiDAR->box axis longer than this [m] are cut out")
    ap.add_argument("--lidar-forward", default="1,0,0", help="forward axis of the (hemispherical) LiDAR in its own frame")
    ap.add_argument("--max-points", type=int, default=2500, help="random subset of points per type (keeps the SVG small)")
    ap.add_argument("--keep-floor", action="store_true", help="also draw floor returns")
    ap.add_argument("--max-height", type=float, default=300, help="max height of the panel area [px]")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    banner(10, "qualitative examples (SVG)")
    gates = Gates(10)
    work = Path(a.work)
    out = Path(a.out) if a.out else work / "stage10"
    for sub in ("views", "corner"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cfg = json.loads((work / "stage4" / "config.json").read_text())
    grid = ShiftGrid(cfg["n_steps"], cfg["n_steps_z"], cfg["step"], cfg["min_dim"])
    vs, margin, frame = cfg["voxel_size"], cfg["block_margin"], cfg["voxel_frame"]
    meta, tabs, ch, fold = choices_for(a.work, "cv", a.pred, grid)
    boxes = np.load(work / "stage1" / "boxes.npz")
    bid = {s: i for i, s in enumerate(boxes["ids"])}
    s0 = {r["sample_id"]: r for r in read_csv(work / "stage0" / "index.csv")}
    fwd = np.array([float(x) for x in a.lidar_forward.split(",")])

    step("1/4 collecting boxes")
    ext = {}
    for key, path, default in (("pointnet", a.pointnet, "pointnet_boxes.npz"), ("manual", a.manual, "manual_boxes.npz")):
        p = Path(path) if path else work / "stage9" / default
        if p.exists():
            z = np.load(p)
            ext[key] = {s: (z["center"][i], z["dims"][i], z["R"][i]) for i, s in enumerate(z["ids"])}
        else:
            print(f"     [warn] {p} not found -> '{METH[key][0]}' left out")
    shift_methods = {"ours": "model", "cv": "CV box (shift 0)"}
    if a.with_ceiling:
        shift_methods["ceiling"] = "oracle (graded score)" if "oracle (graded score)" in ch else "oracle (tol score)"
    order = [k for k in ("ours", "pointnet", "cv", "manual", "ceiling") if k in shift_methods or k in ext]
    sel = [i for i, m in enumerate(meta) if fold[i] >= 0 and m["kind"] == "orig" and m["sample_id"] in bid and all(m["sample_id"] in ext[k] for k in ext)]
    if a.samples:
        want = set(a.samples)
        sel = [i for i in sel if meta[i]["sample_id"] in want]
        missing = want - {meta[i]["sample_id"] for i in sel}
        if missing:
            print(f"     [warn] not available for all methods / unknown: {sorted(missing)}")
    gates.check("samples available", len(sel) > 0, f"{len(sel)} samples x methods {order}")

    ref = {}
    rp = work / "stage9" / "comparison_per_box.csv"
    if rp.exists():
        inv = {nm: k for k, names in S9NAMES.items() for nm in names}
        for r in read_csv(rp):
            if r["method"] in inv and "F1_+face+edge+vertex" in r:
                ref[(r["sample_id"], inv[r["method"]])] = float(r["F1_+face+edge+vertex"])

    # ================================ 2/4 scores of every box (exactly as stage 9) ============================================
    step("2/4 scoring")
    data, diffs = {}, []
    for i in progress(sel, total=len(sel), desc="scores"):
        sid = meta[i]["sample_id"]
        cvb = (boxes["center"][bid[sid]], boxes["dims"][bid[sid]], boxes["R"][bid[sid]])
        c0, d0, R0 = cvb
        z = np.load(s0[sid]["path"])
        origin, scan = np.asarray(z["origin"], float), z["scan"].astype(np.float64)
        gt, shadow, cluster = z["gt"].astype(np.float64), z["gt_shadow"].astype(bool), z["cluster"].astype(np.float64)
        floor_z = float(z["floor_z"]) if "floor_z" in z.files else -0.40
        bx = {k: (grid.box_from(cvb, int(ch[shift_methods[k]][i])) if k in shift_methods else ext[k][sid]) for k in order}
        man = bx.get("manual")
        H = envelope_half(d0, grid, vs)
        to_frame = (lambda p: (p - c0) @ R0) if frame == "box" else (lambda p: p)
        from_cells = (lambda q: c0 + ((q + 0.5) * vs) @ R0.T) if frame == "box" else (lambda q: (q + 0.5) * vs)
        G = cells(gt[region_mask(gt, cvb, H)], to_frame, vs)
        S = cells(gt[shadow & region_mask(gt, cvb, H)], to_frame, vs)
        gmin, gmax = np.floor(-H / vs).astype(np.int64) - 1, np.floor(H / vs).astype(np.int64) + 1
        res = {}
        for k in order:
            P = cells(regen_points(origin, scan, bx[k], margin), to_frame, vs)
            if frame == "box" and len(P):
                P = P[np.all((P >= gmin) & (P <= gmax), axis=1)]
            cls_pg, d_pg = cell_classes(P, G, vs * 100)
            cls_sp, d_sp = cell_classes(S, P, vs * 100)
            st = {"cls_pg": cls_pg, "cls_gp": cls_sp}
            p1, r1, f1 = prf_level(st, 3)
            mp, _, mxp = dist_stats(d_pg)
            mg, _, mxg = dist_stats(d_sp)
            res[k] = dict(P=from_cells(P) if len(P) else np.zeros((0, 3)), cls=cls_pg, missed=from_cells(S[cls_sp == 4]) if len(S) else np.zeros((0, 3)),
                          f1=f1 * 100, f1e=prf_level(st, 0)[2] * 100, p1=p1 * 100, r1=r1 * 100, haus=max(mxp, mxg), cham=(mp + mg) / 2,
                          iou=None if man is None else (100.0 if k == "manual" else obb_iou(bx[k], man) * 100))
            if (sid, k) in ref:
                diffs.append(abs(ref[(sid, k)] * 100 - res[k]["f1"]))
        data[sid] = dict(i=i, cvb=cvb, bx=bx, res=res, origin=origin, scan=scan, gt=gt, shadow=shadow, cluster=cluster, floor_z=floor_z, nS=len(S))
    if diffs:
        gates.check("per-box F1 equals stage 9", max(diffs) < 0.1, f"max |diff| {max(diffs):.2e} F1 points over {len(diffs)} box-method pairs", hard=False)

    # ================================ 3/4 selection ============================================================================
    rows = []
    for sid, d in data.items():
        r = {"sample_id": sid, "category": meta[d["i"]]["category"], "n_hidden_cells": d["nS"]}
        for k in order:
            r[f"F1_{k}"], r[f"F1exact_{k}"], r[f"hausdorff_{k}"] = round(d["res"][k]["f1"], 1), round(d["res"][k]["f1e"], 1), round(d["res"][k]["haus"], 1)
        r["ours_minus_pointnet"] = round(r["F1_ours"] - r.get("F1_pointnet", np.nan), 1) if "pointnet" in order else np.nan
        r["ours_minus_cv"] = round(r["F1_ours"] - r["F1_cv"], 1)
        rows.append(r)
    if a.samples or a.all or "pointnet" not in order:
        good, bad = sorted(rows, key=lambda r: -r["ours_minus_cv"]), []
    else:
        good = sorted([r for r in rows if r["ours_minus_pointnet"] >= a.min_gain], key=lambda r: -r["ours_minus_pointnet"])
        worst = lambda r: min(r["ours_minus_pointnet"], r["ours_minus_cv"])
        bad = sorted([r for r in rows if worst(r) <= -a.min_gain], key=worst)[:a.n_bad]
    for r in rows:
        r["selected"] = "good" if r in good else ("bad" if r in bad else "")
    write_csv(out / "ranking.csv", sorted(rows, key=lambda r: -r["ours_minus_cv"]))
    print(f"     drawing {len(good)} good + {len(bad)} failure cases (of {len(rows)}); skipped {len(rows) - len(good) - len(bad)} close to PointNet")

    # ================================ 4/4 drawing =============================================================================
    step("4/4 drawing")
    rng = np.random.default_rng(a.seed)
    tables = {}
    sub_ = lambda P: P if len(P) <= a.max_points else P[rng.choice(len(P), a.max_points, replace=False)]
    for r in progress(good + bad, total=len(good) + len(bad), desc="svg"):
        sid = r["sample_id"]
        d = data[sid]
        c0 = d["cvb"][0]
        origin, floor_z, bx, res = d["origin"], d["floor_z"], d["bx"], d["res"]
        u = c0[:2] - origin[:2]
        u = np.r_[u / max(np.linalg.norm(u), 1e-9), 0.0]
        v = np.cross([0, 0, 1.0], u)
        B = np.c_[u, v, [0, 0, 1.0]]
        loc = lambda P: (np.atleast_2d(P) - c0) @ B                           # (along, lateral, z) relative to the CV box centre
        allc = {k: loc(corners(bx[k])) for k in order}
        allq = np.vstack(list(allc.values()))
        half = np.abs(allq).max(0)
        q_or = loc(origin)[0]

        def corridor(Q, front):
            m = (Q[:, 0] > -half[0] - front) & (Q[:, 0] < half[0] + a.crop) & (np.abs(Q[:, 1]) < half[1] + a.crop) & (Q[:, 2] < half[2] + a.crop)
            if not a.keep_floor:
                m &= Q[:, 2] + c0[2] > floor_z + 0.025
            return Q[m]

        title = sid.replace("_u0_orig000", "")
        tag = "" if r["selected"] != "bad" else "  ·  failure case"
        qcam, qhid = loc(sub_(d["cluster"])), loc(sub_(d["gt"][d["shadow"]]))

        # ---------------- layout A: top + side (shared horizontal axis), cut gaps, LiDAR pictogram ----------------------------
        qscan = sub_(corridor(loc(d["scan"]), -q_or[0] - half[0] + 0.05))
        sq = Squeeze(np.r_[qscan[:, 0], qcam[:, 0], qhid[:, 0]], intervals=[(allq[:, 0].min(), allq[:, 0].max()), (q_or[0] - 0.08, q_or[0] + 0.08)], gap_min=a.gap)
        S_ = lambda Q: np.c_[sq(Q[:, 0]), Q[:, 1:]] if len(Q) else Q
        ex = {kind: extent(View(kind, np.eye(3)), np.vstack([S_(qscan), S_(qcam)]), np.vstack([S_(allq), S_(q_or[None])])) for kind in ("top", "side")}
        ex["side"][0][1] = min(ex["side"][0][1], floor_z - c0[2])
        pad, gapp, head = 12, 8, 22
        wu = ex["top"][1][0] - ex["top"][0][0] + 0.12                          # room for the LiDAR arrows
        hv, hz = ex["top"][1][1] - ex["top"][0][1] + 0.08, ex["side"][1][1] - ex["side"][0][1] + 0.08
        avail = W_MAX - 16
        s_side = min((avail - gapp) / 2 / wu, a.max_height / max(hv, hz))
        s_stack = min(avail / wu, (a.max_height - gapp) / (hv + hz))
        stacked = s_stack > s_side * 1.05
        sc = s_stack if stacked else s_side
        cvs = Canvas()
        cvs.add(DEFS)
        cvs.text(8, 15, title + tag, size=11, weight="bold")
        items = [("dot", C_SCAN, "Occluder LiDAR pointcloud"), ("dot", C_CAM, "Camera pointcloud"), ("dot", C_HID, "hidden GT")]
        head = 22
        if 8 + 6.8 * len(title + tag) + legend_width(items) + 16 > W_MAX:                    # legend would run into the title: second row
            top_legend(cvs, 30, items, x_right=8 + legend_width(items)); head = 38
        else:
            top_legend(cvs, 15, items)
        y0 = head
        geo = []
        if stacked:
            pw = wu * sc + 2 * pad
            geo = [("top", 8, y0, pw, hv * sc + 2 * pad), ("side", 8, y0 + hv * sc + 2 * pad + gapp, pw, hz * sc + 2 * pad)]
        else:
            pw = wu * sc + 2 * pad
            ph = max(hv, hz) * sc + 2 * pad
            geo = [("top", 8, y0, pw, ph), ("side", 8 + pw + gapp, y0, pw, ph)]
        for j, (kind, x0, yy0, w, h) in enumerate(geo):
            view = View(kind, np.eye(3))
            lo, hi = ex[kind]
            lo = lo - np.array([0.10, 0.0])                                      # LiDAR arrows on the left
            pn = Panel(cvs, x0, yy0, w, h, view, lo, hi, sc)
            pn.clip(f"v{j}")
            if kind == "side":
                X, Y, _ = pn.xy(np.array([[0, 0, floor_z - c0[2]]]))
                cvs.add(f'<line x1="{x0:.1f}" y1="{Y[0]:.1f}" x2="{x0 + w:.1f}" y2="{Y[0]:.1f}" stroke="{RULE}" stroke-width="1"/>')
            pn.points(S_(qscan), C_SCAN, r=0.9)
            if kind == "top":
                pn.points(S_(qcam), C_CAM, r=0.9, opacity=0.8)
            pn.points(S_(qhid), C_HID, r=1.0)
            for k in order[::-1]:
                pn.box(S_(allc[k]), METH[k][2], METH[k][3], width=1.7)
            for b in sq.breaks():
                pn.vbreak(b)
            pn.lidar(S_(q_or[None])[0], view.dir2(B.T @ fwd))
            pn.clip(None, open_=False)
            pn.frame("Top view" if kind == "top" else "Side view")
            pn.scalebar()
        right = max(x0 + w for _, x0, _, w, _ in geo)
        bottom = max(yy0 + h for _, _, yy0, _, h in geo)
        cvs.w = max(right + 8, 600)
        method_legend(cvs, 8, bottom + 16, order)
        cvs.h = bottom + 24
        tables[sid] = tex_metrics(sid, order, res, sid)
        (out / "views" / f"{sid}.svg").write_text(cvs.svg(), encoding="utf-8")

        # ---------------- layout B: oblique overview + adaptive method panels -----------------------------------------------
        view = View("corner", np.eye(3), a.az, a.el)
        qscan_o = sub_(corridor(loc(d["scan"]), a.crop_front))
        sq2 = Squeeze(np.r_[qscan_o[:, 0], qhid[:, 0]], intervals=[(allq[:, 0].min(), allq[:, 0].max())], gap_min=a.gap)
        S2_ = lambda Q: np.c_[sq2(Q[:, 0]), Q[:, 1:]] if len(Q) else Q
        lo_o, hi_o = extent(view, np.vstack([S2_(qscan_o), S2_(qcam)]), S2_(allq))
        cell_q = [loc(res[k]["P"]) for k in order if len(res[k]["P"])] + [loc(res[k]["missed"]) for k in order if len(res[k]["missed"])]
        lo_m, hi_m = extent(view, np.vstack(cell_q) if cell_q else np.zeros((0, 3)), allq)
        ao = (hi_o[0] - lo_o[0]) / max(hi_o[1] - lo_o[1], 1e-6)
        am = (hi_m[0] - lo_m[0]) / max(hi_m[1] - lo_m[1], 1e-6)
        n = len(order)
        p2, g2, tt = 6, 6, 15                                                    # panel padding, gap, method title height
        best = None
        for cols in sorted({1, 2, (n + 1) // 2, n}):
            rows_ = int(np.ceil(n / cols))
            # total width as a function of the panel-area height Hc is linear: W(Hc) = A*Hc + C
            A_ = ao + cols * am / rows_
            C_ = 2 * p2 + g2 + cols * (2 * p2 - am * (tt + 2 * p2 + (rows_ - 1) * g2 / rows_)) + (cols - 1) * g2 - ao * 2 * p2
            Hc = min((W_MAX - 16 - C_) / A_, a.max_height)
            inner_h = (Hc - (rows_ - 1) * g2) / rows_ - tt - 2 * p2
            if inner_h <= 20:
                continue
            score = inner_h / max(hi_m[1] - lo_m[1], 1e-6)
            if best is None or score > best[0]:
                best = (score, cols, rows_, Hc, inner_h)
        _, cols, rows_, Hc, inner_h = best
        cvs = Canvas()
        cvs.add(DEFS)
        cvs.text(8, 15, title + tag, size=11, weight="bold")
        items = [("dot", C_SCAN, "Occluder LiDAR pointcloud"), ("dot", C_CAM, "Camera pointcloud"), ("dot", C_HID, "hidden GT"),
                 ("sq", METH["ours"][2], "exact"), ("sql", METH["ours"][2], "≤ 1 vox"), ("x", INK, "> 1 vox"), ("hollow", C_HID, "GT missed")]
        head = 22
        if 8 + 6.8 * len(title + tag) + legend_width(items) + 16 > W_MAX:
            top_legend(cvs, 30, items, x_right=8 + legend_width(items)); head = 38
        else:
            top_legend(cvs, 15, items)
        y0 = head
        so = (Hc - 2 * p2) / max(hi_o[1] - lo_o[1], 1e-6)
        ow = (hi_o[0] - lo_o[0]) * so + 2 * p2
        pn = Panel(cvs, 8, y0, ow, Hc, view, lo_o, hi_o, so)
        pn.clip("ov")
        pn.points(S2_(qscan_o), C_SCAN, r=0.9)
        pn.points(S2_(qcam), C_CAM, r=0.9, opacity=0.8)
        pn.points(S2_(qhid), C_HID, r=1.0)
        for b in sq2.breaks():                                                   # dotted line on the floor where a gap was cut
            ends = np.array([[b, -half[1] - a.crop, floor_z - c0[2]], [b, half[1] + a.crop, floor_z - c0[2]]])
            X, Y, _ = pn.xy(ends)
            cvs.add(f'<line x1="{X[0]:.1f}" y1="{Y[0]:.1f}" x2="{X[1]:.1f}" y2="{Y[1]:.1f}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="1.5 2.5"/>')
        for k in order[::-1]:
            pn.box(S2_(allc[k]), METH[k][2], METH[k][3], width=1.6)
        pn.clip(None, open_=False)
        pn.frame("Overview")
        pn.scalebar()
        sm = inner_h / max(hi_m[1] - lo_m[1], 1e-6)
        pw_m = (hi_m[0] - lo_m[0]) * sm + 2 * p2
        ph_m = inner_h + 2 * p2 + tt
        gx = 8 + ow + g2
        for j, k in enumerate(order):
            r_, c_ = divmod(j, cols)
            x0, yy0 = gx + c_ * (pw_m + g2), y0 + r_ * (ph_m + g2)
            pk = Panel(cvs, x0, yy0 + tt, pw_m, ph_m - tt, view, lo_m, hi_m, sm)
            pk.clip(f"m{j}")
            pk.box(allc[k], METH[k][2], METH[k][3], width=1.4, opacity=0.9)
            pk.cells(loc(res[k]["P"]) if len(res[k]["P"]) else np.zeros((0, 3)), res[k]["cls"], METH[k][2],
                     loc(res[k]["missed"]) if len(res[k]["missed"]) else np.zeros((0, 3)), vs)
            pk.clip(None, open_=False)
            cvs.add(f'<rect x="{x0:.1f}" y="{yy0:.1f}" width="{pw_m:.1f}" height="{ph_m:.1f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
            cvs.add(f'<rect x="{x0 + 5:.1f}" y="{yy0 + 4:.1f}" width="8" height="8" fill="{METH[k][2]}"/>')
            name = METH[k][1]
            f1t = f"  |  F1 {res[k]['f1']:.1f}"
            fits = 17 + 5.6 * len(name + f1t) < pw_m
            cvs.text(x0 + 17, yy0 + 11.5, html.escape(name) + (f'<tspan fill="{MUTED}" font-weight="normal">{html.escape(f1t)}</tspan>' if fits else ""),
                     size=9.5, weight="bold", raw=True)
        right = gx + cols * pw_m + (cols - 1) * g2
        bottom = y0 + max(Hc, rows_ * ph_m + (rows_ - 1) * g2)
        cvs.w = max(right + 8, 600)
        method_legend(cvs, 8, bottom + 16, order)
        cvs.h = bottom + 24
        (out / "corner" / f"{sid}.svg").write_text(cvs.svg(), encoding="utf-8")

    (out / "tables").mkdir(exist_ok=True)                                         # metrics as LaTeX (the SVGs carry no table)
    for sid, tx in tables.items():
        (out / "tables" / f"{sid}.tex").write_text(tx + "\n", encoding="utf-8")
    allt = ["% requires \\usepackage{booktabs}; \\input{...} a single tabular from tables/<sample>.tex or use this file", ""]
    for sid, tx in tables.items():
        allt += [f"% {sid}", "\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{sid.replace('_', ' ')}}}", tx, "\\end{table}", ""]
    (out / "metrics_tables.tex").write_text("\n".join(allt), encoding="utf-8")

    # ================================ contact sheet ===========================================================================
    def card(r):
        s = r["sample_id"]
        nums = " · ".join(f"{METH[k][1]} <b>{r[f'F1_{k}']:.1f}</b>" for k in order)
        return (f'<section><h3>{html.escape(s)} <small>{html.escape(r["category"])} · ShiftFit − PointNet {r["ours_minus_pointnet"]:+.1f} · '
                f'ShiftFit − top-slice {r["ours_minus_cv"]:+.1f} F1</small></h3><p>{nums}</p><div class="row"><img src="views/{s}.svg"><img src="corner/{s}.svg"></div></section>')
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Qualitative examples</title><style>body{font:14px Helvetica,Arial,sans-serif;margin:16px;color:#23262B}'
        'section{border-top:1px solid #D8D0C2;padding:8px 0}h2{margin-top:28px}h3{margin:4px 0;font-size:15px}small{color:#6B665E;font-weight:normal}'
        '.row{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start}img{max-width:min(720px,100%);border:1px solid #eee}</style>'
        f'<h1>Qualitative examples</h1><h2>{"Selected boxes" if (a.samples or a.all) else "ShiftFit better than PointNet"} ({len(good)})</h2>' + "".join(card(r) for r in good)
        + (f'<h2>Failure cases ({len(bad)})</h2>' + "".join(card(r) for r in bad) if bad else ""), encoding="utf-8")
    print("     good cases:   " + ", ".join(f"{r['sample_id'].replace('_u0_orig000', '')} ({r['ours_minus_pointnet']:+.1f})" for r in good[:8]))
    if bad:
        print("     failure cases: " + ", ".join(f"{r['sample_id'].replace('_u0_orig000', '')} ({min(r['ours_minus_pointnet'], r['ours_minus_cv']):+.1f})" for r in bad))
    print(f"\n  files: {out / 'index.html'} (open in a browser), {out / 'views'}, {out / 'corner'}, {out / 'ranking.csv'}")
    gates.finish()


if __name__ == "__main__":
    main()