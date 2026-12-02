#!/usr/bin/env python3
"""STAGE 11 - path-planning figure as SVG: what the occluded box does to the robot's route, with and without completion.

One top-down image per sample (no before / after pair), forward = right, the robot at the left:
    * LiDAR returns of the occluded scan (obstacle heights only, floor dropped), thinned to one dot per --dot-gap pixels   warm grey dots
    * points regenerated for the hidden box by the chosen method (default: ShiftFit)    teal dots (the ShiftFit colour of the other figures)
    * the hidden box (hand label, i.e. what the robot would really hit), dashed outline
    * original plan   A* on the raw LiDAR map. The box is not in that map, so the route runs into it   red, dashed
    * reroute         the robot drives the original plan, notices the box only when it is close (--detect-lead),
                      and plans again from there with the box added                                 yellow
    * plan with completion  A* on the LiDAR map + regenerated points, planned from the start        blue
    * a to-scale top view of the robot (body, wheels, a side-mounted Airy-style dome LiDAR looking forward), the goal, a 0.5 m grid.
The picture is cropped to the robot, box, occluder, completed points, routes and goal (--pad); only scenes where the original plan
hits the box and the plan with completion does not are written / listed (--keep-all for the rest; ranking.csv has every scene).
No title and no numbers inside the SVG; sample names, route lengths and collision flags are in index.html / ranking.csv.

Planner (the same as in the demo script, ported to the stage-6 samples): 4 cm occupancy grid over the obstacle returns, inflated by
robot radius + safety margin, 8-connected A* without corner cutting, then line-of-sight smoothing; the robot may not leave the
forward half plane. Collision = the route comes closer than the robot radius to the hidden box footprint.
The goal is chosen among a small set of points behind the box (--goals): prefer one where the original plan collides and the
plan with completion does not, then a successful reroute, then the shortest completed route. The index tells you whether that
contrast is really there (it is not forced: if no candidate gives it, the best one is drawn and flagged).

    python s11_navigation.py --work work_v3 --pred work_v3/stage6/pred_cv_graded.npz
    python s11_navigation.py ... --samples occluded_boxes_17_u0_orig000 --completion pointnet
Pure Python + NumPy. Needs stage 6 (cross-validation file) and stage 9 (hand-label boxes) like s10_qualitative.py.
"""
import argparse
import heapq
import html
import json
import math
from pathlib import Path

import numpy as np

from common import Gates, banner, progress, ray_box_interval, read_csv, step, write_csv
from s8_tolerance_breakdown import choices_for
from shiftgrid import ShiftGrid
from visualize_scene import regen_points

# ---- palette: shared ink / rules with the other paper figures; a warm, low-saturation set instead of red-green-blue ------------
INK, MUTED, RULE = "#23262B", "#6B665E", "#D8D0C2"
C_PTS, C_COMP = "#6B665E", "#0F7266"                   # observed returns (warm grey) | regenerated points (ShiftFit teal, as in the other figures)
C_ORIG, C_RE, C_OPT = "#BF3A30", "#E0A31A", "#3B5BA9"  # original plan (red) | reroute (yellow) | plan with completion (blue: not the colour of the points)
C_GRID = "#E3DDD0"
C_BOX = INK
FONT = "Helvetica, Arial, sans-serif"
METHOD_NAMES = {"ours": "ShiftFit", "cv": "top-slice fit", "pointnet": "PointNet OBB", "manual": "hand label"}


# ============================================================================== geometry
def hull(P):
    P = sorted(map(tuple, np.asarray(P, float)))
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def box_corners(box):
    c, d, R = box
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return c + (s * d / 2) @ R.T


def inside_poly(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    ins = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        ins ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        j = i
    return ins


def dist_to_poly(pts, poly):
    """Euclidean distance of points to a polygon (0 inside)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros(0)
    d2 = np.full(len(pts), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d2 = np.minimum(d2, np.sum((pts - (a + t[:, None] * ab)) ** 2, axis=1))
    d = np.sqrt(d2)
    d[inside_poly(pts, poly)] = 0.0
    return d


# ============================================================================== occupancy grid + planner
class Grid:
    def __init__(self, x0, x1, y0, y1, res):
        self.x0, self.y0, self.res = x0, y0, res
        self.nx, self.ny = int(math.ceil((x1 - x0) / res)) + 1, int(math.ceil((y1 - y0) / res)) + 1

    def cell(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        c, r = np.rint((xy[:, 0] - self.x0) / self.res).astype(int), np.rint((xy[:, 1] - self.y0) / self.res).astype(int)
        return r, c, (c >= 0) & (c < self.nx) & (r >= 0) & (r < self.ny)

    def mesh(self):
        return np.meshgrid(self.x0 + np.arange(self.nx) * self.res, self.y0 + np.arange(self.ny) * self.res)


def dilate(occ, rc):
    out = occ.copy()
    ny, nx = occ.shape
    for dy in range(-rc, rc + 1):
        for dx in range(-rc, rc + 1):
            if (dy or dx) and dy * dy + dx * dx <= rc * rc:
                out[max(0, dy):ny + min(0, dy), max(0, dx):nx + min(0, dx)] |= occ[max(0, -dy):ny + min(0, -dy), max(0, -dx):nx + min(0, -dx)]
    return out


def build_occ(grid, pts_xy, inflate, start_clear):
    occ = np.zeros((grid.ny, grid.nx), bool)
    if len(pts_xy):
        r, c, ok = grid.cell(pts_xy)
        occ[r[ok], c[ok]] = True
    occ = dilate(occ, int(math.ceil(inflate / grid.res)))
    X, Y = grid.mesh()
    occ[X ** 2 + Y ** 2 <= start_clear ** 2] = False
    occ[X < -0.5 * grid.res] = True                       # forward half plane only (the sensor looks forward)
    return occ


def free_line(a, b, occ, grid):
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / (grid.res * 0.35))) + 1)
    r, c, ok = grid.cell(a[None, :] + np.linspace(0, 1, n)[:, None] * (b - a)[None, :])
    return bool(ok.all() and not occ[r, c].any())


def smooth(path, occ, grid):
    if len(path) <= 2:
        return path
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not free_line(path[i], path[j], occ, grid):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


# 16 neighbours (king + knight moves): the grid path is within ~2 % of the Euclidean length (8 neighbours: up to 8 %), so the search
# does not pick the longer side of an obstacle because of the metric
MOVES = ([(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)] + [(a_, b_, 2 ** .5) for a_ in (-1, 1) for b_ in (-1, 1)]
         + [(a_, b_, 5 ** .5) for a_, b_ in ((-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2))])


def cut_cells(dr, dc):
    """cells a knight move passes through besides its two ends (relative to the start cell)."""
    sr, sc = (1 if dr > 0 else -1), (1 if dc > 0 else -1)
    return [(0, sc), (sr, sc)] if abs(dc) == 2 else [(sr, 0), (sr, sc)]


def astar(occ, grid, start, goal):
    sr, sc, sv = grid.cell(np.asarray(start)[None])
    gr, gc, gv = grid.cell(np.asarray(goal)[None])
    if not (sv[0] and gv[0]):
        return None
    sr, sc, gr, gc = int(sr[0]), int(sc[0]), int(gr[0]), int(gc[0])
    if occ[sr, sc] or occ[gr, gc]:
        return None
    best = np.full(occ.shape, np.inf)
    parent = {}
    best[sr, sc] = 0.0
    heap = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
    moves = MOVES
    found = False
    while heap:
        _, g, r, c = heapq.heappop(heap)
        if g > best[r, c] + 1e-10:
            continue
        if r == gr and c == gc:
            found = True
            break
        for dr, dc, w in moves:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= grid.ny or nc < 0 or nc >= grid.nx or occ[nr, nc]:
                continue
            if abs(dr) == 1 and abs(dc) == 1 and (occ[r, nc] or occ[nr, c]):
                continue
            if abs(dr) * abs(dc) == 2 and any(occ[r + a_, c + b_] for a_, b_ in cut_cells(dr, dc)):
                continue
            if g + w + 1e-10 < best[nr, nc]:
                best[nr, nc] = g + w
                parent[(nr, nc)] = (r, c)
                heapq.heappush(heap, (g + w + math.hypot(gr - nr, gc - nc), g + w, nr, nc))
    if not found:
        return None
    cells, cur = [(gr, gc)], (gr, gc)
    while cur != (sr, sc):
        cur = parent[cur]
        cells.append(cur)
    cells = np.array(cells[::-1], float)
    path = np.column_stack((cells[:, 1] * grid.res + grid.x0, cells[:, 0] * grid.res + grid.y0))
    path[0], path[-1] = start, goal
    return smooth(path, occ, grid)


def sample_path(path, step_):
    if path is None or len(path) == 0:
        return np.zeros((0, 2))
    out = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / max(step_, 1e-4))))
        out.extend(a[None, :] + (np.arange(n) / n)[:, None] * (b - a)[None, :])
    out.append(path[-1])
    return np.array(out)


def length(path):
    return float("nan") if path is None else (0.0 if len(path) < 2 else float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()))


def hits_box(path, poly, radius, res):
    """True if the route comes closer than `radius` to the box footprint (None: no route)."""
    if path is None:
        return None
    return bool(np.any(dist_to_poly(sample_path(path, res * 0.3), poly) <= radius))


def prefix_length(path, point):
    """arc length along `path` up to the point of the path closest to `point`."""
    if path is None or len(path) < 2 or point is None:
        return float("nan")
    p, cum, bd, bl = np.asarray(point, float), 0.0, np.inf, float("nan")
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        t = float(np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1))
        d = float(np.linalg.norm(p - (a + t * ab)))
        if d < bd:
            bd, bl = d, cum + t * float(np.linalg.norm(ab))
        cum += float(np.linalg.norm(ab))
    return bl


def with_box(occ, grid, poly, clearance):
    X, Y = grid.mesh()
    out = occ.copy()
    out[(dist_to_poly(np.column_stack((X.ravel(), Y.ravel())), poly) <= clearance).reshape(occ.shape)] = True
    out[X < -0.5 * grid.res] = True
    return out


def replan(path, occ, grid, poly, goal, clearance, lead):
    """The robot drives `path` and notices the box when it gets within clearance + lead of it; plan again from there with the box added."""
    if path is None:
        return None, None
    smp = sample_path(path, max(grid.res * 0.45, 0.01))
    d = dist_to_poly(smp, poly)
    col = np.flatnonzero(d <= clearance)
    if len(col) == 0:
        return None, None
    near = np.flatnonzero(d <= clearance + lead)
    k0 = max(0, min(int(near[0]) if len(near) else int(col[0]) - 1, int(col[0]) - 1))
    occ2 = with_box(occ, grid, poly, clearance)
    for i in range(k0, -1, -1):
        r, c, ok = grid.cell(smp[i][None])
        if not ok[0] or occ[r[0], c[0]] or occ2[r[0], c[0]]:
            continue
        route = astar(occ2, grid, smp[i], goal)
        if route is not None and hits_box(route, poly, clearance, grid.res) is False:
            return smp[i].copy(), route
    return None, None


def plan_scene(P_raw, P_comp, poly, a):
    """Raw map, completed map, goal choice, the three routes. All in the robot frame (x forward, y left, robot at the origin)."""
    res, R = a.resolution, a.robot_radius
    inflate, start_clear = R + a.safety_margin, R + a.safety_margin + 0.06
    c = poly.mean(0)
    reach = float(np.max(np.linalg.norm(poly - c, axis=1)))
    x1 = max(poly[:, 0].max() + a.window_ahead, c[0] + reach + a.window_ahead)
    yh = max(np.abs(poly[:, 1]).max() + a.window_side, a.window_side + 0.5)
    grid = Grid(-0.4, x1, -yh, yh, res)
    raw = build_occ(grid, P_raw[:, :2], inflate, start_clear)
    comp = build_occ(grid, P_comp[:, :2], inflate, start_clear)
    dirn = np.array([1.0, 0.0])
    perp = np.array([0.0, 1.0])
    front = float(np.max((poly - c) @ dirn))
    cands = []
    for extra in a.goal_extra:
        for lat in a.goal_lateral:
            g = c + dirn * (front + R + extra) + perp * lat
            if dist_to_poly(g[None], poly)[0] <= R + 0.08:
                continue
            r_, c_, ok = grid.cell(g[None])
            if not ok[0] or raw[r_[0], c_[0]] or comp[r_[0], c_[0]]:
                continue
            before = astar(raw, grid, (0.0, 0.0), g)
            if before is None:
                continue
            after = astar(comp, grid, (0.0, 0.0), g)
            bh, ah = hits_box(before, poly, R, res), hits_box(after, poly, R, res)
            rp, rr = (replan(before, raw, grid, poly, g, inflate, a.detect_lead) if bh else (None, None))
            contrast = bool(bh) and ah is False
            smp = sample_path(before, 0.01)
            through = float(np.count_nonzero(inside_poly(smp, poly))) * 0.01                 # metres of the original plan that run through the box
            sc = (0 if contrast else 1, 0 if rr is not None else 1, -round(min(through, 0.4), 1), length(after) if after is not None else 1e6, length(before))
            cands.append((sc, g, before, after, bh, ah, rp, rr))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    _, g, before, after, bh, ah, rp, rr = cands[0]
    return dict(goal=g, before=before, after=after, before_hit=bh, after_hit=ah, replan_pt=rp, reroute=rr, grid=grid, n_goals=len(cands))


def blocked_returns(origin, scan, box, margin):
    """endpoints of the rays that the occluder stops in front of `box` (= the occluder surface that shadows it)."""
    c, d, R = box
    vec = scan - origin
    r = np.linalg.norm(vec, axis=1)
    ok = r > 1e-6
    vec, r = vec[ok], r[ok]
    dw = vec / r[:, None]
    tin, tout = ray_box_interval((origin - c) @ R, dw @ R, -d / 2, d / 2)
    return scan[ok][(tout >= tin) & (tin > 0) & (tin > r + margin)]


# ============================================================================== SVG
class Canvas:
    def __init__(self, w, h):
        self.w, self.h, self.o = w, h, []

    def add(self, s):
        self.o.append(s)

    def text(self, x, y, s, size=9.5, fill=INK, anchor="start", weight="normal"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:.0f}" height="{self.h:.0f}" viewBox="0 0 {self.w:.0f} {self.h:.0f}" font-family="{FONT}">\n'
                f'<rect width="{self.w:.0f}" height="{self.h:.0f}" fill="#FFFFFF"/>\n' + "\n".join(self.o) + "\n</svg>\n")


def dedupe(X, Y, q=2.4, cap=8000, rng=None):
    """one dot per q-pixel cell: a top view piles whole walls onto each other, this thins them to a readable dotted line."""
    if len(X) == 0:
        return X, Y
    _, idx = np.unique(np.c_[np.rint(X / q), np.rint(Y / q)].astype(np.int64), axis=0, return_index=True)
    if len(idx) > cap:
        idx = rng.choice(idx, cap, replace=False)
    return X[idx], Y[idx]


def draw_robot(cv, X0, Y0, s, R):
    """top view of the robot, to scale (body 0.30 x 0.22 m for R = 0.18 m), LiDAR on top at the origin, arrows over its forward hemisphere."""
    k = R / 0.18
    L, Wd = 0.30 * k * s, 0.22 * k * s
    cv.add(f'<g stroke="{INK}" stroke-linejoin="round">'
           + "".join(f'<rect x="{X0 - 0.05 * k * s - 0.04 * k * s:.1f}" y="{Y0 + sg * Wd / 2 - 0.0225 * k * s:.1f}" width="{0.10 * k * s:.1f}" height="{0.045 * k * s:.1f}" rx="1" fill="{INK}" stroke="none"/>' for sg in (-1, 1))
           + f'<rect x="{X0 - L / 2:.1f}" y="{Y0 - Wd / 2:.1f}" width="{L:.1f}" height="{Wd:.1f}" rx="{0.03 * k * s:.1f}" fill="#E8E3D8" stroke-width="1"/>'
           f'<rect x="{X0 - L / 2 + 0.035 * k * s:.1f}" y="{Y0 - Wd / 2 + 0.03 * k * s:.1f}" width="{L - 0.08 * k * s:.1f}" height="{Wd - 0.06 * k * s:.1f}" rx="{0.02 * k * s:.1f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>'
           f'<path d="M{X0 + L / 2:.1f},{Y0 - Wd * 0.34:.1f}V{Y0 + Wd * 0.34:.1f}" stroke-width="2.2" stroke-linecap="round" fill="none"/></g>')
    parts = []
    for t in np.linspace(-np.pi / 2, np.pi / 2, 7):
        ca, sa = math.cos(t), math.sin(t)
        edge = min((L / 2) / max(abs(ca), 1e-6), (Wd / 2) / max(abs(sa), 1e-6))
        r0, r1 = edge + 3, edge + 12
        parts.append(f'<line x1="{X0 + r0 * ca:.1f}" y1="{Y0 + r0 * sa:.1f}" x2="{X0 + r1 * ca:.1f}" y2="{Y0 + r1 * sa:.1f}" stroke="{MUTED}" stroke-width="0.9" marker-end="url(#ah)"/>')
    cv.add("".join(parts))
    # RoboSense Airy mounted sideways, seen from above: short cylindrical housing behind, the hemispherical dome pointing forward (origin = dome centre)
    rr_, hb = 0.05 * k * s, 0.055 * k * s
    cv.add(f'<rect x="{X0 - hb:.1f}" y="{Y0 - rr_:.1f}" width="{hb:.1f}" height="{2 * rr_:.1f}" fill="#3A4450" stroke="{INK}" stroke-width="1" stroke-linejoin="round"/>'
           f'<path d="M{X0:.1f},{Y0 - rr_:.1f}A{rr_:.1f},{rr_:.1f} 0 0 1 {X0:.1f},{Y0 + rr_:.1f}Z" fill="#C9D2DA" stroke="{INK}" stroke-width="1" stroke-linejoin="round"/>')


def legend(cv, x, y, items, x_max):
    """items: (kind, colour, label); wraps rows. Returns the y below the last row."""
    def w(k, l):
        return (24 if k in ("line", "dash") else 12) + 4.9 * len(l) + 12
    xx = x
    for kind, col, lab in items:
        if xx + w(kind, lab) > x_max and xx > x:
            xx, y = x, y + 15
        if kind == "dot":
            cv.add(f'<circle cx="{xx + 4:.1f}" cy="{y - 3.5:.1f}" r="2.6" fill="{col}"/>')
        elif kind == "line":
            cv.add(f'<line x1="{xx:.1f}" y1="{y - 3.5:.1f}" x2="{xx + 19:.1f}" y2="{y - 3.5:.1f}" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>')
        elif kind == "dash":
            cv.add(f'<line x1="{xx:.1f}" y1="{y - 3.5:.1f}" x2="{xx + 19:.1f}" y2="{y - 3.5:.1f}" stroke="{col}" stroke-width="2" stroke-dasharray="5 3.5" stroke-linecap="round"/>')
        elif kind == "box":
            cv.add(f'<rect x="{xx:.1f}" y="{y - 8.5:.1f}" width="9" height="9" fill="{INK}" fill-opacity="0.07" stroke="{INK}" stroke-width="1.2" stroke-dasharray="3 2"/>')
        elif kind == "ring":
            cv.add(f'<circle cx="{xx + 4.5:.1f}" cy="{y - 3.5:.1f}" r="3.6" fill="#FFFFFF" stroke="{col}" stroke-width="1.8"/>')
        elif kind == "grid":
            cv.add(f'<path d="M{xx + 4.5:.1f},{y - 8.5:.1f}v9M{xx:.1f},{y - 4:.1f}h9" stroke="#CFC8B8" stroke-width="1"/>')
        elif kind == "goal":
            cv.add(f'<circle cx="{xx + 4.5:.1f}" cy="{y - 3.5:.1f}" r="4.2" fill="#FFFFFF" stroke="{INK}" stroke-width="1.4"/><circle cx="{xx + 4.5:.1f}" cy="{y - 3.5:.1f}" r="1.6" fill="{INK}"/>')
        cv.text(xx + (24 if kind in ("line", "dash") else 12), y, lab)
        xx += w(kind, lab)
    return y


def draw_scene(sc, a, rng):
    """returns (svg text, info) for one planned scene. sc: dict with robot-frame arrays."""
    poly, goal, before, after = sc["poly"], sc["goal"], sc["before"], sc["after"]
    rr, rp = sc["reroute"], sc["replan_pt"]
    paths = [p for p in (before, after, rr) if p is not None]
    keep_in = [poly, goal[None]] + [p[:, :2] for p in paths]
    if len(sc["P_new"]):
        keep_in.append(sc["P_new"][:, :2])
    if len(sc["P_blk"]):
        keep_in.append(sc["P_blk"][:, :2])                                  # the occluder surface that shadows the box
    pts_all = np.vstack(keep_in)
    xmin = min(-0.27, float(pts_all[:, 0].min()) - a.pad)                      # robot (body + arrows) is the left edge
    xmax = float(pts_all[:, 0].max()) + a.pad
    ymin = min(-0.19, float(pts_all[:, 1].min()) - a.pad)
    ymax = max(0.19, float(pts_all[:, 1].max()) + a.pad)
    m_ = 8
    W = a.width
    s = min((W - 2 * m_) / (xmax - xmin), a.max_height / (ymax - ymin))
    pw, ph = (xmax - xmin) * s, (ymax - ymin) * s
    cv = Canvas(pw + 2 * m_, ph + 2 * m_)
    cv.add(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0L10,5L0,10z" fill="{MUTED}"/></marker>'
           f'<clipPath id="v"><rect x="{m_}" y="{m_}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>')
    sx = lambda x: m_ + (np.asarray(x, float) - xmin) * s
    sy = lambda y: m_ + (ymax - np.asarray(y, float)) * s
    cv.add('<g clip-path="url(#v)">')
    for gx_ in np.arange(math.ceil(xmin / 0.5) * 0.5, xmax + 1e-9, 0.5):         # 0.5 m grid, anchored at the robot
        cv.add(f'<line x1="{float(sx(gx_)):.1f}" y1="{m_}" x2="{float(sx(gx_)):.1f}" y2="{m_ + ph:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
    for gy_ in np.arange(math.ceil(ymin / 0.5) * 0.5, ymax + 1e-9, 0.5):
        cv.add(f'<line x1="{m_}" y1="{float(sy(gy_)):.1f}" x2="{m_ + pw:.1f}" y2="{float(sy(gy_)):.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')

    def dots(P, col, r, op):
        P = P[(P[:, 0] > xmin - 0.2) & (P[:, 0] < xmax + 0.2) & (P[:, 1] > ymin - 0.2) & (P[:, 1] < ymax + 0.2)]
        X, Y = dedupe(sx(P[:, 0]), sy(P[:, 1]), q=a.dot_gap, cap=a.max_points, rng=rng)
        cv.add(f'<g fill="{col}" fill-opacity="{op}">' + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>' for x, y in zip(X, Y)) + "</g>")

    pp = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx(poly[:, 0]), sy(poly[:, 1])))
    cv.add(f'<polygon points="{pp}" fill="{C_BOX}" fill-opacity="0.07"/>')
    dots(sc["P_raw"], C_PTS, 1.0, 0.85)
    if len(sc["P_new"]):
        dots(sc["P_new"], C_COMP, 1.45, 1.0)
    cv.add(f'<polygon points="{pp}" fill="none" stroke="{C_BOX}" stroke-width="1.5" stroke-dasharray="5 3" stroke-linejoin="round"/>')

    def route(P, col, w, dash=None, casing=True):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx(P[:, 0]), sy(P[:, 1])))
        if casing:
            cv.add(f'<polyline points="{d}" fill="none" stroke="#FFFFFF" stroke-opacity="0.9" stroke-width="{w + 2.2}" stroke-linecap="round" stroke-linejoin="round"/>')
        da = f' stroke-dasharray="{dash}"' if dash else ""
        cv.add(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"{da}/>')

    if after is not None:                                    # dashed original plan on top: where it shares a stretch with another route, both stay visible
        route(after, C_OPT, 2.9)
    if rr is not None:
        route(np.vstack([rp[None], rr[1:]]), C_RE, 2.5)
    if before is not None:
        route(before, C_ORIG, 2.0, "6 4", casing=False)
    cv.add("</g>")
    if rp is not None:
        cv.add(f'<circle cx="{float(sx(rp[0])):.1f}" cy="{float(sy(rp[1])):.1f}" r="4.2" fill="#FFFFFF" stroke="{C_RE}" stroke-width="2"/>')
    gx, gy = float(sx(goal[0])), float(sy(goal[1]))
    cv.add(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="5.6" fill="#FFFFFF" stroke="{INK}" stroke-width="1.6"/><circle cx="{gx:.1f}" cy="{gy:.1f}" r="2" fill="{INK}"/>')
    draw_robot(cv, float(sx(0)), float(sy(0)), s, a.robot_radius)
    cv.add(f'<rect x="{m_}" y="{m_}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')

    items = [("dot", C_PTS, "LiDAR scan")]
    if len(sc["P_new"]):
        items.append(("dot", C_COMP, f"points completed by {sc['method_name']}"))
    items += [("box", INK, "hidden box"), ("dash", C_ORIG, "original plan")]
    if rr is not None:
        items += [("line", C_RE, "reroute"), ("ring", C_RE, "box noticed")]
    items += [("line", C_OPT, "plan with completion"), ("goal", INK, "goal"), ("grid", C_GRID, "grid 0.5 m")]
    y_leg = legend(cv, m_, ph + 2 * m_ + 8, items, cv.w - m_)
    cv.h = y_leg + 8
    return cv.svg()


# ============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--pred", required=True, help="stage-6 cross-validation file of our model (e.g. work/stage6/pred_cv_graded.npz)")
    ap.add_argument("--pointnet", default=None, help="default <work>/stage9/pointnet_boxes.npz")
    ap.add_argument("--manual", default=None, help="default <work>/stage9/manual_boxes.npz (the hidden box the robot would really hit)")
    ap.add_argument("--out", default=None, help="default <work>/stage11")
    ap.add_argument("--samples", nargs="*", default=None, help="draw exactly these sample ids (default: every box)")
    ap.add_argument("--completion", choices=["ours", "cv", "pointnet", "manual"], default="ours", help="whose box extends the blocked rays (the teal points and the teal plan)")
    ap.add_argument("--truth", choices=["manual", "cv"], default="manual", help="footprint used for the dashed box and the collision test")
    ap.add_argument("--resolution", type=float, default=0.04, help="occupancy cell [m]")
    ap.add_argument("--robot-radius", type=float, default=0.18, help="collision radius [m]; the drawn robot scales with it")
    ap.add_argument("--safety-margin", type=float, default=0.04, help="extra obstacle inflation of the planner [m]")
    ap.add_argument("--z-floor", type=float, default=0.06, help="returns lower than this above the floor are floor [m]")
    ap.add_argument("--z-max", type=float, default=0.8, help="returns higher than this above the LiDAR are ignored [m]")
    ap.add_argument("--detect-lead", type=float, default=0.20, help="the robot notices the box when its clearance to it is this much larger than the safety clearance [m]")
    ap.add_argument("--goals", default="0.35,0.7,1.1:0,0.25,-0.25,0.5,-0.5,0.8,-0.8", help="goal candidates behind the box: 'extra distances:lateral offsets' [m]")
    ap.add_argument("--window-ahead", type=float, default=1.6, help="planning window beyond the box [m]")
    ap.add_argument("--window-side", type=float, default=1.6, help="planning window to each side of the box [m]")
    ap.add_argument("--pad", type=float, default=0.12, help="margin around routes / box / goal in the picture [m]")
    ap.add_argument("--dot-gap", type=float, default=2.4, help="LiDAR dots closer than this [px] are merged (thinning)")
    ap.add_argument("--keep-all", action="store_true", help="also write / list scenes without contrast (default: only scenes where the original plan hits the box and the completed plan does not)")
    ap.add_argument("--width", type=float, default=720, help="figure width [px]")
    ap.add_argument("--max-height", type=float, default=300, help="max height of the plot [px]")
    ap.add_argument("--max-points", type=int, default=8000, help="max dots per layer (after thinning)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ex, lat = a.goals.split(":")
    a.goal_extra, a.goal_lateral = [float(x) for x in ex.split(",")], [float(x) for x in lat.split(",")]

    banner(11, "path planning figure (SVG)")
    gates = Gates(11)
    work = Path(a.work)
    out = Path(a.out) if a.out else work / "stage11"
    (out / "svg").mkdir(parents=True, exist_ok=True)
    cfg = json.loads((work / "stage4" / "config.json").read_text())
    grid = ShiftGrid(cfg["n_steps"], cfg["n_steps_z"], cfg["step"], cfg["min_dim"])
    margin = cfg["block_margin"]
    meta, tabs, ch, fold = choices_for(a.work, "cv", a.pred, grid)
    boxes = np.load(work / "stage1" / "boxes.npz")
    bid = {s: i for i, s in enumerate(boxes["ids"])}
    s0 = {r["sample_id"]: r for r in read_csv(work / "stage0" / "index.csv")}

    step("1/2 collecting boxes")
    ext = {}
    for key, path, default in (("pointnet", a.pointnet, "pointnet_boxes.npz"), ("manual", a.manual, "manual_boxes.npz")):
        p = Path(path) if path else work / "stage9" / default
        if p.exists():
            z = np.load(p)
            ext[key] = {s: (z["center"][i], z["dims"][i], z["R"][i]) for i, s in enumerate(z["ids"])}
        else:
            print(f"     [warn] {p} not found")
    need = {k for k in (a.completion, a.truth) if k in ("pointnet", "manual")}
    miss = [k for k in need if k not in ext]
    if miss:
        raise SystemExit(f"needed box files missing: {miss} (run stage 9 first, or choose --truth cv / --completion ours)")
    sel = [i for i, m in enumerate(meta) if fold[i] >= 0 and m["kind"] == "orig" and m["sample_id"] in bid and all(m["sample_id"] in ext[k] for k in need)]
    if a.completion == "ours" and "model" not in ch:
        raise SystemExit(f"{a.pred} has no model choices")
    if a.samples:
        want = set(a.samples)
        sel = [i for i in sel if meta[i]["sample_id"] in want]
        if want - {meta[i]["sample_id"] for i in sel}:
            print(f"     [warn] not available / unknown: {sorted(want - {meta[i]['sample_id'] for i in sel})}")
    gates.check("samples available", len(sel) > 0, f"{len(sel)} samples")

    step("2/2 planning and drawing")
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in progress(sel, total=len(sel), desc="scenes"):
        sid = meta[i]["sample_id"]
        cvb = (boxes["center"][bid[sid]], boxes["dims"][bid[sid]], boxes["R"][bid[sid]])
        z = np.load(s0[sid]["path"])
        origin, scan = np.asarray(z["origin"], float), z["scan"].astype(np.float64)
        floor_z = float(z["floor_z"]) if "floor_z" in z.files else -0.40
        truth = cvb if a.truth == "cv" else ext["manual"][sid]
        comp = {"ours": lambda: grid.box_from(cvb, int(ch["model"][i])), "cv": lambda: cvb, "pointnet": lambda: ext["pointnet"][sid], "manual": lambda: ext["manual"][sid]}[a.completion]()

        # robot frame: x towards the hidden box (horizontal), y to the left, z up; the LiDAR is the origin
        u = truth[0][:2] - origin[:2]
        u = np.r_[u / max(np.linalg.norm(u), 1e-9), 0.0]
        B = np.c_[u, np.cross([0, 0, 1.0], u), [0, 0, 1.0]]
        loc = lambda P: (np.atleast_2d(P) - origin) @ B
        keep = lambda Q: Q[(Q[:, 2] > floor_z - origin[2] + a.z_floor) & (Q[:, 2] < a.z_max)]
        P_raw = keep(loc(scan))
        gen = regen_points(origin, scan, comp, margin)
        P_new = keep(loc(gen)) if len(gen) else np.zeros((0, 3))
        poly = hull(loc(box_corners(truth))[:, :2])
        plan = plan_scene(P_raw, np.vstack([P_raw, P_new]), poly, a)
        if plan is None:
            print(f"     [warn] {sid}: no reachable goal behind the box - skipped")
            continue
        blk = blocked_returns(origin, scan, truth, margin)
        plan.update(poly=poly, P_raw=P_raw, P_new=P_new, P_blk=keep(loc(blk)) if len(blk) else np.zeros((0, 3)), method_name=METHOD_NAMES[a.completion])
        if (bool(plan["before_hit"]) and plan["after_hit"] is False) or a.keep_all:
            (out / "svg" / f"{sid}.svg").write_text(draw_scene(plan, a, rng), encoding="utf-8")
        rl = length(plan["reroute"])
        pre = prefix_length(plan["before"], plan["replan_pt"])
        rows.append({"sample_id": sid, "category": meta[i]["category"],
                     "original_hits_box": plan["before_hit"], "completed_hits_box": plan["after_hit"],
                     "contrast": bool(plan["before_hit"]) and plan["after_hit"] is False, "reroute_found": plan["reroute"] is not None,
                     "orig_min_dist_to_box_cm": round(float(dist_to_poly(sample_path(plan["before"], 0.01), poly).min()) * 100, 1),
                     "len_original_m": round(length(plan["before"]), 2), "len_reroute_total_m": round(pre + rl, 2) if np.isfinite(pre + rl) else "",
                     "len_completed_m": round(length(plan["after"]), 2) if plan["after"] is not None else "",
                     "goal_x_m": round(float(plan["goal"][0]), 2), "goal_y_m": round(float(plan["goal"][1]), 2), "generated_points": len(P_new)})
    rows.sort(key=lambda r: (not r["contrast"], not r["reroute_found"], r["sample_id"]))
    write_csv(out / "ranking.csv", rows)
    n, nc = len(rows), sum(r["contrast"] for r in rows)
    gates.check("figures drawn", n > 0, f"{n}; original plan hits the box and the plan with completion avoids it in {nc}", hard=False)

    def card(r):
        flag = "original hits, completion avoids" if r["contrast"] else ("no contrast: " + ("original avoids" if not r["original_hits_box"] else "completed plan also hits"))
        md = r["orig_min_dist_to_box_cm"]
        L = ("original plan runs through the box" if md == 0 else f'original plan passes {md} cm from the box') + f' · original {r["len_original_m"]} m' + (f' · reroute {r["len_reroute_total_m"]} m' if r["len_reroute_total_m"] != "" else "") + (f' · with completion {r["len_completed_m"]} m' if r["len_completed_m"] != "" else "")
        return (f'<section><h3>{html.escape(r["sample_id"])} <small>{html.escape(r["category"])} · {flag}</small></h3><p>{L}</p>'
                f'<img src="svg/{r["sample_id"]}.svg"></section>')
    shown = [r for r in rows if r["contrast"] or a.keep_all]
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Path planning</title><style>body{font:14px Helvetica,Arial,sans-serif;margin:16px;color:#23262B}'
        'section{border-top:1px solid #D8D0C2;padding:8px 0}h3{margin:4px 0;font-size:15px}small{color:#6B665E;font-weight:normal}p{margin:2px 0 6px;color:#6B665E}'
        'img{max-width:min(760px,100%);border:1px solid #eee}</style>'
        f'<h1>Path planning</h1><p>completion by {METHOD_NAMES[a.completion]} · {nc} of {n} scenes show the contrast (the others are only in ranking.csv)</p>' + "".join(card(r) for r in shown), encoding="utf-8")
    print(f"\n  files: {out / 'index.html'} (open in a browser), {out / 'svg'}, {out / 'ranking.csv'}")
    gates.finish()


if __name__ == "__main__":
    main()