"""Draw Fig. 1: a schematic of the two measures (A) and the simulated census tract (B to D).

    python -B draw_fig1.py

Panel A is a schematic: its points and cells are invented and it is not drawn to scale. It shows what each measure
counts or compares. Panels B to D are drawn from ../results/main/fig1_simulated_tract/example_sets.json, the file
written by simulate_tract.py; every point in them is simulated.
Writes output/fig1.pdf (vector) and output/fig1.png (600 dpi), 17.8 cm wide. The two files carry no metadata.
Style: Arial, nothing under 8 pt, panel letters 12 pt bold, a neutral palette without any dataset color.
The maps of B and C have the same gray shading (residents per cell), so one key serves them all.
The dark disc of a record marker has an area proportional to the number of records at the home location.
icons.py in this folder draws the house, the people and the two color scales of panel A.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(HERE))
from measure.spatial_representativeness import representativeness  # noqa: E402
import icons as ic  # noqa: E402

DATA = PACKAGE / "results" / "main" / "fig1_simulated_tract" / "example_sets.json"
OUT = HERE / "output"
CM = 1 / 2.54
W = 17.8                                   # cm
INK = "#2F3437"
REC = "#3C4650"                            # records
ACC = "#A4578F"                            # accent: nearest-neighbor lines, the sets of panel C in panel D
RULE = "#8C9196"
SOFT = "#5F666B"                           # secondary text (dark enough for 8 pt)
DENS = ["#E9ECEE", "#D3D8DC", "#B9C0C6", "#9BA4AC"]      # residents per cell: <10, 10-25, 25-50, >=50
DENS_EDGES = [10, 25, 50]
DENS_LABELS = ["<10", "10–25", "25–50", "≥50"]
S1 = 3.0                                   # scatter size (pt^2) of the dark disc of one record
EDGE = 0.25                                # white outline around a record marker, pt
FS = dict(letter=12, label=8.5, value=9.5, legend=8.0, axis=9.5, tick=8.5, title=9.5, small=8.5, eq=9.5)
# sizes by role: keys 8 pt; labels, ticks and the text of panel A 8.5 pt; titles, values, formulas and axis labels
# 9.5 pt; panel letters 12 pt (PNAS: 6 to 12 pt at final size)

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS["label"], "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.linewidth": 0.8,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})

D = json.loads(DATA.read_text(encoding="utf-8"))
M = D["meta"]
EX = D["examples"]
SIDE = M["side_m"]
CELL = M["cell_m"]
NC = M["cells_per_side"]
pop = np.array(M["cell_residents"]).reshape(NC, NC)          # rows = y, columns = x
resid = np.array(M["cell_residential"]).reshape(NC, NC).astype(bool)
core = np.array(M["cell_densest"]).reshape(NC, NC).astype(bool)    # densest cells with half of the residents

# ------------------------------------------------------------------ layout (cm, from the top-left corner)
TILE = 2.82
GAP = 0.15
X0 = 0.12
HEAD, LAB, BOT = 0.45, 0.40, 0.80
ROW = HEAD + LAB + TILE + BOT
TOP = 0.08
HA = 4.40                                  # schematic row (panel A)
GAPA = 0.26                                # between panel A and the maps of row B
ROWGAP = 0.22
H = TOP + HA + GAPA + ROW + ROWGAP + ROW + 0.16

fig = plt.figure(figsize=(W * CM, H * CM))


def axes(x, y_top, w, h, **kw):
    """Axes from a top-left corner in cm."""
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H], **kw)


def text(x, y_top, s, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("fontsize", FS["label"])
    return fig.text(x / W, 1 - y_top / H, s, **kw)


def hline(x0, x1, y_top, **kw):
    """A horizontal line in cm. Butt caps: the line ends exactly at x0 and x1 (a scale bar has its stated length)."""
    kw.setdefault("color", RULE)
    kw.setdefault("lw", 0.6)
    kw.setdefault("solid_capstyle", "butt")
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y_top / H] * 2, transform=fig.transFigure, **kw))


def land_image():
    """RGBA image of the cells: four gray classes of residents per cell; white where land is not residential."""
    img = np.ones((NC, NC, 4))
    for iy in range(NC):
        for ix in range(NC):
            if resid[iy, ix]:
                img[iy, ix, :3] = matplotlib.colors.to_rgb(DENS[int(np.digitize(pop[iy, ix], DENS_EDGES))])
    return img


def base_map(ax, xlim=(0, SIDE), ylim=(0, SIDE)):
    ax.imshow(land_image(), extent=(0, SIDE, 0, SIDE), origin="lower", interpolation="nearest", zorder=0)
    ax.add_patch(Rectangle((0, 0), SIDE, SIDE, fill=False, ec=RULE, lw=0.7, zorder=5, clip_on=False))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def marker_s(n):
    """Scatter size for n records. Scatter sizes are squared diameters, and the white outline is centered on
    the edge of the marker, so the dark disc has the diameter sqrt(S1 * n) and an area proportional to n."""
    return (np.sqrt(S1 * np.asarray(n, float)) + EDGE) ** 2


def records(ax, xy):
    """One circle per home location; the area of the dark disc is proportional to its number of records."""
    u, n = np.unique(np.round(np.asarray(xy), 2), axis=0, return_counts=True)
    o = np.argsort(-n, kind="stable")
    ax.scatter(u[o, 0], u[o, 1], s=marker_s(n[o]), c=REC, edgecolors="white", linewidths=EDGE, zorder=3, clip_on=False)
    return u, n


def outline(ax, mask, **kw):
    """Outline of a set of cells (the sides between a cell of the set and a cell outside it)."""
    seg = []
    for iy in range(NC):
        for ix in range(NC):
            if not mask[iy, ix]:
                continue
            x0, y0 = ix * CELL, iy * CELL
            if ix == 0 or not mask[iy, ix - 1]:
                seg.append([(x0, y0), (x0, y0 + CELL)])
            if ix == NC - 1 or not mask[iy, ix + 1]:
                seg.append([(x0 + CELL, y0), (x0 + CELL, y0 + CELL)])
            if iy == 0 or not mask[iy - 1, ix]:
                seg.append([(x0, y0), (x0 + CELL, y0)])
            if iy == NC - 1 or not mask[iy + 1, ix]:
                seg.append([(x0, y0 + CELL), (x0 + CELL, y0 + CELL)])
    kw.setdefault("colors", INK)
    kw.setdefault("linewidths", 0.7)
    ax.add_collection(LineCollection(seg, capstyle="projecting", zorder=5.5, clip_on=False, **kw))


def bottom(xc, y_map_bottom, line1=None, ex=None):
    """Two lines under a map. The second line names the ratio that gives spatial representativeness
    (r/h if records are closer together than residents, h/r if they are farther apart) and its value in bold."""
    if line1:
        text(xc, y_map_bottom + 0.24, line1)
    if ex is not None:
        ratio = "r/h" if ex["r"] <= ex["h"] else "h/r"
        assert abs(ex["value"] - representativeness(ex["r"], ex["h"])) < 1e-9
        text(xc, y_map_bottom + 0.60, rf"${ratio}$ = $\mathbf{{{fmt(ex['value'], 2)}}}$", fontsize=FS["value"])


def fmt(v, nd):
    return f"{v:.{nd}f}"


# ================================================================== row A: schematic of the two measures
yA = TOP
axA = axes(0, yA, W, HA)                   # data units are cm, origin at the bottom-left corner of the row
axA.set_xlim(0, W)
axA.set_ylim(0, HA)
axA.axis("off")


def atext(x, y, s, fs=FS["small"], ha="left", va="center", color=INK, weight="normal", **kw):
    return axA.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, weight=weight, zorder=kw.pop("zorder", 6), **kw)


def rbox(x0, y0, x1, y1, r, face, edge="none", lw=0.0, z=0.5):
    p = FancyBboxPatch((x0 + r, y0 + r), (x1 - x0) - 2 * r, (y1 - y0) - 2 * r, boxstyle=f"round,pad={r}",
                       facecolor=face, edgecolor=edge, lw=lw, zorder=z)
    axA.add_patch(p)
    return p


M_STACK, N_STACKS = 4, 2                    # two home locations with four records each in the schematic
BADGE_HALF, BADGE_ROUND = 0.125, 0.05      # count badge: rounded square, half side and corner radius (cm)
BADGE_R = (BADGE_HALF - BADGE_ROUND) * np.sqrt(2) + BADGE_ROUND   # circle that holds the badge, for clearances


def badge(x, y, n):
    """Count badge: the number of records at one home location. A white rounded square with a dark ring and a white
    halo, a shape that neither the records (dark discs; in B and C circle area shows the number of records) nor the
    reference residents (open circles) have."""
    inner = BADGE_HALF - BADGE_ROUND
    axA.add_patch(FancyBboxPatch((x - inner, y - inner), 2 * inner, 2 * inner, boxstyle=f"round,pad={BADGE_ROUND}",
                                 facecolor="white", edgecolor=INK, lw=0.6, zorder=6.5,
                                 path_effects=[pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]))
    axA.text(x, y - 0.004, str(n), fontsize=FS["small"], weight="bold", color=INK, ha="center", va="center",
             zorder=6.6)


XL0 = 0.58                                 # the letter A stands left of the first block
BGAP = 0.26
XR1 = W - 0.12
BW = (XR1 - XL0 - BGAP) / 2
XL1 = XL0 + BW
XR0 = XL1 + BGAP
PAD = 0.26
COL_S, COL_R = "#5C83AF", ACC              # blue of the sampling-rate scale; Fig. 1 purple
rbox(XL0, 0.0, XL1, HA, 0.14, ic.mix(COL_S, 0.07))
rbox(XR0, 0.0, XR1, HA, 0.14, ic.mix(COL_R, 0.06))
TITLE_Y = HA - 0.30
text(X0, yA + (HA - TITLE_Y), "A", ha="left", fontsize=FS["letter"], fontweight="bold")
for x0, title in ((XL0, "Sampling rate"), (XR0, "Spatial representativeness")):
    atext(x0 + PAD, TITLE_Y, title, fs=FS["title"], weight="bold")

# --- the two scales: same length, same height and the same tick positions, so the two bands read as parallel
YS = 0.86                                  # center line of both scales
TK = 0.55                                  # half distance between the two ticks
LS = BW - 2 * PAD
f_lo, f_hi = 0.5 - TK / LS, 0.5 + TK / LS
SCALE_S = ic.SAMPLING_CLASSES
SCALE_R = ic.REPRESENTATIVENESS_CLASSES


def two_sided(x0, x1, stops, above, left, right, tick_labels):
    c = 0.5 * (x0 + x1)
    ic.spectrum_arrow(axA, x0, x1, YS, stops, height=0.17, edge="#B9BEC3", zorder=3)
    hw = 0.95 * 0.17
    for t, lab in zip((c - TK, c + TK), tick_labels):
        axA.plot([t, t], [YS - hw - 0.11, YS + 0.085], color=SOFT, lw=0.7, solid_capstyle="butt", zorder=3.2)
        atext(t, YS - 0.47, lab, ha="center")
    atext(c, YS + 0.31, above, ha="center")
    atext(x0 + 0.05, YS - 0.47, left)
    atext(x1 - 0.05, YS - 0.47, right, ha="right")


two_sided(XL0 + PAD, XL1 - PAD,
          [(0.0, SCALE_S[1]), (0.22, SCALE_S[2]), (f_lo, SCALE_S[3]), (f_hi, SCALE_S[3]), (0.78, SCALE_S[4]), (1.0, SCALE_S[5])],
          "Near-proportional", "Under-sampled", "Over-sampled", ("0.8", "1.25"))
two_sided(XR0 + PAD, XR1 - PAD,
          [(0.0, SCALE_R[3]), (0.17, SCALE_R[2]), (0.33, SCALE_R[1]), (f_lo, SCALE_R[0]), (f_hi, SCALE_R[0]), (0.67, SCALE_R[1]), (0.83, SCALE_R[2]),
           (1.0, SCALE_R[3])],
          "Representative", "Clustered", "Dispersed", ("0.8$h$", "1.25$h$"))

# --- sampling rate: records over residents, then the relative sampling rate
FY = 2.88                                  # fraction bar; the tiles are centered on it
S_IC = 0.76
t_l1, t_l2 = "Records per 100 residents", "Relative sampling rate"
tw_l = max(ic.text_width(t_l1, FS["small"]), ic.text_width(t_l2, FS["small"]))
grp_l = 1.80 + tw_l
gx = XL0 + (BW - grp_l) / 2
fx = gx + 0.36
removed = 0
for art in ic.house_count(axA, fx, FY + 0.52, S_IC, count=M_STACK, lw=0.84, badge_color="white"):
    # the icon's own numeral and its round white badge (the only white patch of the icon); badge() draws the badge
    if isinstance(art, Text) or tuple(art.get_facecolor()) == (1.0, 1.0, 1.0, 1.0):
        art.remove()
        removed += 1
assert removed == 2, removed
badge(fx + 0.30 * S_IC, FY + 0.52 + 0.31 * S_IC, M_STACK)   # badge center of ic.house_count
ic.people(axA, fx, FY - 0.50, S_IC, lw=0.84)
axA.plot([gx, gx + 1.30], [FY, FY], color=INK, lw=0.9, solid_capstyle="round", zorder=3)
atext(fx + 0.50, FY + 0.45, "$n_i$", fs=FS["eq"])
atext(fx + 0.50, FY - 0.50, "$w_i$", fs=FS["eq"])
rc = gx + 1.80
atext(rc, FY + 0.46, t_l1)
atext(rc, FY - 0.10, t_l2)
atext(rc, FY - 0.52, r"$(n_i/N)\,/\,(w_i/W)$", fs=FS["eq"])

# --- spatial representativeness: the same invented area with records and with reference residents
NXS, NYS = 10, 9
CS = 0.190                                 # cell side of the invented area (cm)
PW, PH = NXS * CS, NYS * CS


def land_levels():
    """Invented residential-land pattern (0 = not residential, 1-4 = residents per cell)."""
    lv = np.zeros((NYS, NXS), int)
    yy, xx = np.mgrid[0:NYS, 0:NXS]
    d = np.hypot((xx - 6.6) / 1.15, (yy - 5.0) / 1.0)
    lv[:] = np.clip(4 - (d / 1.35).astype(int), 1, 4)
    lv[:, 3] = 0                                   # a strip that is not residential land
    lv[0:3, 7:] = 0                                # a corner that is not residential land
    lv[NYS - 2:, 0:2] = 0
    return lv


LV = land_levels()
GR = ["#FFFFFF"] + DENS                    # the grays of the maps and of their key


def tile(x0, top):
    y0 = top - PH
    clip = rbox(x0, y0, x0 + PW, top, 0.07, "white", z=2)
    for i in range(NYS):
        for j in range(NXS):
            if LV[i, j] == 0:
                continue
            r = Rectangle((x0 + j * CS, top - (i + 1) * CS), CS, CS, facecolor=GR[LV[i, j]], edgecolor="none",
                          zorder=2.1)
            axA.add_patch(r)
            r.set_clip_path(clip)
    rbox(x0, y0, x0 + PW, top, 0.07, "none", edge="#A9AFB4", lw=0.6, z=2.6)
    return y0


def draw_points(rng, n):
    """Invented positions drawn with probability proportional to the cell levels."""
    w = LV.astype(float).ravel() ** 1.3
    w /= w.sum()
    idx = rng.choice(LV.size, size=n, p=w)
    i, j = np.divmod(idx, NXS)
    px = (j + rng.uniform(0.15, 0.85, n)) * CS
    py = PH - (i + rng.uniform(0.15, 0.85, n)) * CS
    return np.column_stack([px, py])


def spread(pts, rng, dmin=0.11, iters=400, radii=None):
    """Nudge invented points apart so that each one reads as a separate mark."""
    pts = pts.copy()
    rad = np.full(len(pts), 0.04) if radii is None else np.asarray(radii)
    for _ in range(iters):
        moved = False
        for a, b in combinations(range(len(pts)), 2):
            d = pts[a] - pts[b]
            dist = np.hypot(*d)
            need = max(dmin, rad[a] + rad[b] + 0.07)
            if dist < need:
                u = d / (dist + 1e-9) if dist > 1e-9 else rng.normal(size=2)
                u /= np.hypot(*u)
                pts[a] += u * (need - dist) / 2
                pts[b] -= u * (need - dist) / 2
                moved = True
        pts[:, 0] = np.clip(pts[:, 0], 0.08, PW - 0.08)
        pts[:, 1] = np.clip(pts[:, 1], 0.08, PH - 0.08)
        if not moved:
            break
    return pts


def off_land(pts):
    j = np.clip((pts[:, 0] / CS).astype(int), 0, NXS - 1)
    i = np.clip(((PH - pts[:, 1]) / CS).astype(int), 0, NYS - 1)
    return int((LV[i, j] == 0).sum())


REC_R = 0.042                                      # radius of a home location with one record (cm)
STACK_R = REC_R * np.sqrt(M_STACK)                 # circle area proportional to the number of records, as in B and C
BADGE_GAP = 0.015                                  # white gap between a badge and its home location (cm)


def seg_dist(p, a, b):
    """Distance from point p to the segment a-b."""
    ab, ap = b - a, p - a
    t = np.clip(ap @ ab / (ab @ ab), 0.0, 1.0)
    return float(np.hypot(*(ap - t * ab)))


def focal_and_neighbors(pts, max_nn=0.75, max_center=0.45, min_gap_deg=35.0):
    """A point near the tile center whose five nearest points lie within max_nn cm and in directions at least
    min_gap_deg apart, so that the five lines can be told apart."""
    c = np.array([PW / 2, PH / 2])
    for k in np.argsort(np.hypot(*(pts - c).T))[:4]:
        if np.hypot(*(pts[k] - c)) > max_center:
            continue
        d = np.hypot(*(pts - pts[k]).T)
        nb = [j for j in np.argsort(d) if j != k][:5]
        if d[nb].max() > max_nn:
            continue
        v = pts[nb] - pts[k]
        ang = np.sort(np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360)
        if np.diff(np.concatenate([ang, [ang[0] + 360]])).min() >= min_gap_deg:
            return k, nb
    return None


def mean5(p):
    """Mean distance from each point to its five nearest other points (records at one place count separately)."""
    d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return float(np.sort(d, axis=1)[:, :5].mean())


def badge_spot(pts, k, lines, keep):
    """Center of the count badge of home location k: the first diagonal direction in which the badge touches the
    circle of k, stays inside the tile and stays clear of the other points and of the five lines."""
    off = (STACK_R + BADGE_R + BADGE_GAP) / np.sqrt(2)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        b = pts[k] + off * np.array([sx, sy])
        if not (BADGE_R + 0.03 < b[0] < PW - BADGE_R - 0.03 and BADGE_R + 0.03 < b[1] < PH - BADGE_R - 0.03):
            continue
        others = [j for j in keep if j != k]
        if np.hypot(*(pts[others] - b).T).min() < BADGE_R + REC_R + 0.05:
            continue
        if min(seg_dist(b, a, c) for a, c in lines) < BADGE_R + 0.05:
            continue
        return b
    return None


RATIO_MAX = 0.75                                   # records clearly clustered: r below 0.8h in the tiles too


def choose_scene(n):
    """Invented reference residents on residential land, with a central point whose five lines are short and apart,
    and the records drawn from the same places: N_STACKS places hold M_STACK records each, the M_STACK - 1 nearest
    places of each are left out (here 14 + 2 x 4 = 22 records at 16 home locations), and the central point and its
    five nearest points stay single records, so that the same five lines appear in both tiles. The records must come
    out clustered (mean distance to the five nearest other points at most RATIO_MAX times that of the residents)."""
    for seed in range(1, 20000):
        pts = spread(draw_points(np.random.default_rng(seed), n), np.random.default_rng(seed + 1000), dmin=0.15)
        if off_land(pts):
            continue
        fc = focal_and_neighbors(pts)
        if fc is None:
            continue
        f, nb = fc
        fixed = {f, *nb}
        lines = [(pts[f], pts[j]) for j in nb]
        free = [k for k in range(n) if k not in fixed]
        gap = lambda c: min(np.hypot(*(pts[a] - pts[b])) for a, b in combinations(c, 2))
        for sts in sorted(combinations(free, N_STACKS), key=lambda c: -gap(c)):
            if gap(sts) < 0.70:
                break
            drop, ok = set(), True
            for st in sts:
                d = np.hypot(*(pts - pts[st]).T)
                near = [j for j in np.argsort(d) if j != st][:M_STACK - 1]
                ok = ok and not any(j in fixed or j in sts for j in near)
                drop |= set(near)
            if not ok or len(drop) != N_STACKS * (M_STACK - 1):
                continue
            keep = [k for k in range(n) if k not in drop]
            spots = [badge_spot(pts, st, lines, keep) for st in sts]
            if any(sp is None for sp in spots):
                continue
            recs = np.vstack([pts[k] for k in keep for _ in range(M_STACK if k in sts else 1)])
            if mean5(recs) <= RATIO_MAX * mean5(pts):
                return seed, pts, f, nb, keep, sts, spots
    raise SystemExit("no seed meets the rules for the invented points")


N_REC = 22                                         # records = reference residents
seed_s, res, fc, nbs, keep, stacks, spots = choose_scene(N_REC)
mult = {k: (M_STACK if k in stacks else 1) for k in keep}
assert sum(mult.values()) == N_REC and len(keep) == N_REC - N_STACKS * (M_STACK - 1)
rec_xy = np.vstack([res[k] for k in keep for _ in range(mult[k])])

t_r = ["Mean distance to", "the five nearest", "other points"]
tw_r = max(ic.text_width(t, FS["small"]) for t in t_r)
TGAP = 0.30                                        # between the two tiles
grp_r = 2 * PW + TGAP + 0.45 + tw_r
p1x = XR0 + (BW - grp_r) / 2
p2x = p1x + PW + TGAP
TT = FY + PH / 2                                   # top of the two tiles
y_t = tile(p1x, TT)
tile(p2x, TT)
for x0 in (p1x, p2x):                              # the same five lines in both tiles
    for j in nbs:
        axA.plot([x0 + res[fc, 0], x0 + res[j, 0]], [y_t + res[fc, 1], y_t + res[j, 1]], color=ACC, lw=0.9,
                 zorder=3.4, solid_capstyle="round")
for k in keep:                                     # records
    axA.add_patch(Circle((p1x + res[k, 0], y_t + res[k, 1]), STACK_R if mult[k] > 1 else REC_R,
                         facecolor=ACC if k == fc else REC, edgecolor="white", lw=0.5, zorder=3.6))
for (bx, by), st in zip(spots, stacks):            # count badge of each home location with several records
    badge(p1x + bx, y_t + by, mult[st])
for k, (px, py) in enumerate(res):                 # reference residents
    if k == fc:
        axA.add_patch(Circle((p2x + px, y_t + py), 0.045, facecolor=ACC, edgecolor="white", lw=0.5, zorder=3.7))
    else:
        axA.add_patch(Circle((p2x + px, y_t + py), 0.040, facecolor="white", edgecolor=INK, lw=0.55, zorder=3.6))
lab_y = y_t - 0.22
atext(p1x + PW / 2, lab_y, "Records, $r$", ha="center")
atext(p2x + PW / 2, lab_y, "Residents, $h$", ha="center")
qx = p2x + PW + 0.45
for t, dy in zip(t_r, (0.50, 0.165, -0.17)):       # 0.335 cm apart for 8.5-pt type, about level with the left box
    atext(qx, FY + dy, t)
atext(qx, FY - 0.545, r"$\min(r/h,\,h/r)$", fs=FS["eq"])
r_s, h_s = mean5(rec_xy), mean5(res)
print(f"schematic: seed {seed_s}; {N_REC} records at {len(keep)} home locations, {N_REC} reference residents, "
      f"off residential land {off_land(res)}; mean distance to five nearest in the tiles: records {r_s:.3f} cm, "
      f"residents {h_s:.3f} cm")

# ================================================================== row B
y1 = TOP + HA + GAPA
ymap1 = y1 + HEAD + LAB
xb = X0
text(xb, y1 + HEAD / 2, "B", ha="left", fontsize=FS["letter"], fontweight="bold")
span0, span1 = xb, xb + 4 * TILE + 3 * GAP
rate_b = 100 * EX["B1"]["records"] / M["residents"]
h_b = EX["B1"]["h"]
assert all(abs(EX[k]["h"] - h_b) < 1e-9 for k in ("B2", "B3", "B4"))
text((span0 + span1) / 2, y1 + HEAD / 2 - 0.02,
     f"{EX['B1']['records']} records, {rate_b:g} per 100 residents, $h$ = {fmt(h_b, 1)} m")
hline(span0 + 0.45, span1, y1 + HEAD - 0.02)
labels_b = ["Like residents", f"{EX['B2']['home_locations']} home locations", "Densest part only", "Evenly spread"]
for i, name in enumerate(["B1", "B2", "B3", "B4"]):
    x = xb + i * (TILE + GAP)
    ax = axes(x, ymap1, TILE, TILE)
    base_map(ax)
    if name == "B3":
        outline(ax, core)
    records(ax, EX[name]["xy"])
    text(x + TILE / 2, y1 + HEAD + LAB / 2, labels_b[i])
    bottom(x + TILE / 2, ymap1 + TILE, f"$r$ = {fmt(EX[name]['r'], 1)} m", EX[name])

# --- key to the maps of B and C, right of B
LX0 = span1 + 0.62
LX1 = W - 0.12
LW_ = LX1 - LX0
axl = axes(LX0, ymap1, LW_, TILE)
axl.set_xlim(0, LW_)
axl.set_ylim(0, TILE)
axl.axis("off")


def ltext(x, y, s, **kw):
    kw.setdefault("fontsize", FS["legend"])
    return axl.text(x, y, s, va="center", ha="left", **kw)


ky = TILE - 0.12
ltext(0, ky, "Residents per 100 m cell")
ky -= 0.42
x = 0.0
for c, lab in zip(DENS, DENS_LABELS):
    axl.add_patch(Rectangle((x, ky - 0.13), 0.30, 0.26, fc=c, ec=RULE, lw=0.3))
    x += 0.40 + ic.text_width(lab, FS["legend"]) + 0.20
    ltext(x - ic.text_width(lab, FS["legend"]) - 0.20, ky, lab)
ky -= 0.36
axl.add_patch(Rectangle((0, ky - 0.13), 0.30, 0.26, fc="white", ec=RULE, lw=0.3))
ltext(0.40, ky, "Not residential land")
ky -= 0.56
ltext(0, ky, "Records at a home location")
ky -= 0.42
x = 0.0
for n in (1, 2, 5, 10):
    axl.scatter([x + 0.10], [ky], s=marker_s(n), c=REC, edgecolors="white", linewidths=EDGE, clip_on=False)
    ltext(x + 0.26, ky, str(n))
    x += 0.26 + ic.text_width(str(n), FS["legend"]) + 0.28
ky -= 0.56
bar = 500 / SIDE * TILE
axl.add_line(Line2D([0, bar], [ky, ky], color=INK, lw=1.1, solid_capstyle="butt"))
ltext(bar + 0.12, ky, "500 m")

# ================================================================== row C and D
y2 = y1 + ROW + ROWGAP
ymap2 = y2 + HEAD + LAB
text(X0, y2 + HEAD / 2, "C", ha="left", fontsize=FS["letter"], fontweight="bold")
span0, span1 = X0, X0 + 3 * TILE + 2 * GAP
text((span0 + span1) / 2, y2 + HEAD / 2 - 0.02, f"{EX['C1']['home_locations']} home locations")
hline(span0 + 0.45, span1, y2 + HEAD - 0.02)
for i, name in enumerate(["C1", "C2", "C3"]):
    x = X0 + i * (TILE + GAP)
    ax = axes(x, ymap2, TILE, TILE)
    base_map(ax)
    records(ax, EX[name]["xy"])
    n = EX[name]["records"]
    text(x + TILE / 2, y2 + HEAD + LAB / 2, f"{n} records")
    bottom(x + TILE / 2, ymap2 + TILE, f"{100 * n / M['residents']:g} per 100 residents", EX[name])

xd = span1 + 0.55
text(xd, y2 + HEAD / 2, "D", ha="left", fontsize=FS["letter"], fontweight="bold")
axd_left = xd + 1.42
axd = axes(axd_left, y2 + HEAD + 0.05, W - 0.30 - axd_left, LAB + TILE - 0.05)
styles = {0.0: ("-", "None"), 0.5: ((0, (4, 2)), "One half"), 1.0: ((0, (1, 1.6)), "All")}
for share, (ls, lab) in styles.items():
    g = [q for q in D["growth"] if q["share"] == share]
    x = [q["rate"] for q in g]
    axd.fill_between(x, [q["value_lo"] for q in g], [q["value_hi"] for q in g], color=RULE, alpha=0.20, lw=0, zorder=1)
    axd.plot(x, [q["value_mean"] for q in g], color=INK, lw=1.4, ls=ls, zorder=3, label=lab)
pts = [(100 * EX[k]["records"] / M["residents"], EX[k]["value"]) for k in ("C1", "C2", "C3")]     # the three sets of C
axd.scatter([q[0] for q in pts], [q[1] for q in pts], s=22, c=ACC, edgecolors="white", linewidths=0.6, zorder=5)
axd.axhline(0.8, color=RULE, lw=0.8, ls=(0, (5, 3)), zorder=2)
axd.set_xlim(0, 16.6)
axd.set_ylim(0, 1.03)
axd.set_xticks([0, 4, 8, 12, 16])
axd.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axd.tick_params(labelsize=FS["tick"], length=3, width=0.8)
axd.spines["top"].set_visible(False)
axd.spines["right"].set_visible(False)
axd.set_xlabel("Sampling rate (records per 100 residents)", fontsize=FS["axis"], labelpad=2)
axd.set_ylabel("Spatial\nrepresentativeness", fontsize=FS["axis"], labelpad=3)
leg = axd.legend(title="Added records at home\nlocations already sampled", loc="lower left", bbox_to_anchor=(0.0, -0.01),
                 fontsize=FS["legend"], title_fontsize=FS["legend"], frameon=False, handlelength=2.3, labelspacing=0.2,
                 borderpad=0.2, borderaxespad=0.3)
leg._legend_box.align = "left"

# ================================================================== checks and output
fig.canvas.draw()
rend = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
small = sorted({(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < 8})
large = sorted({(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() > 12})
boxes = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
outside = [s for s, bb in boxes
           if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y1 > fig.bbox.height + 0.5]
overlap = [(a, b) for (a, ba), (b, bb) in combinations(boxes, 2)
           if ba.x0 < bb.x1 and bb.x0 < ba.x1 and ba.y0 < bb.y1 and bb.y0 < ba.y1]
print(f"figure {W:.1f} cm by {H:.2f} cm")
print(f"text under 8 pt: {small or 'none'}; text over 12 pt: {large or 'none'}")
print(f"text outside the canvas: {outside or 'none'}; overlapping texts: {overlap or 'none'}")
OUT.mkdir(exist_ok=True)
# the files carry no creation date and no software name, so a rerun gives the same files
fig.savefig(OUT / "fig1.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
fig.savefig(OUT / "fig1.png", dpi=600, metadata={"Software": None})
print("labels:", {k: (round(v["value"], 3), round(v["r"], 1)) for k, v in EX.items()})
