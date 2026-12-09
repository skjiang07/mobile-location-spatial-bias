"""Shapes of the schematic in Fig. 1A, drawn with matplotlib only: a house with a badge, a group of people, and
a color scale drawn as a bar with arrow heads. draw_fig1.py in this folder imports this module.

Conventions
-----------
* The figure is drawn on one axes with equal aspect whose data units are centimeters.
* house_count and people are designed in a unit box [-0.5, 0.5] x [-0.5, 0.5] and drawn centered at (x, y);
  ``size`` is the side of that box in data units. By default their stroke width scales with ``size``:
  ``LW_PER_CM * size`` points (0.9 pt at size 0.8).
* ``style="flat"``: light tint fill (or ``fill``) with an outline in ``color``; small accents solid.
  ``style="line"``: outline only (``fill`` is used if given).
* spectrum_arrow draws a bar with arrow heads from x0 to x1 at height y, filled with a gradient of the given colors.
* house_count, people and spectrum_arrow return the list of matplotlib artists they added; stroke_width,
  pt_to_units, mix and text_width return a number or a color.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.textpath import TextPath

# --------------------------------------------------------------------------- palette
INK = "#2F3437"
RULE = "#8C9196"
WHITE = "#FFFFFF"
SAMPLING_CLASSES = ["#31486D", "#5C83AF", "#9FBBD6", "#F3F0E7", "#D7B584", "#B27744"]
REPRESENTATIVENESS_CLASSES = ["#F3F0E7", "#D2B4CA", "#A47599", "#74456B"]

FONT = "Arial"
MIN_FONT_PT = 8.0

# --------------------------------------------------------------------------- scale
UNIT_CM = 1.0                 # centimeters per data unit
LW_PER_CM = 0.9 / 0.8         # stroke points per cm of icon size
FLAT_TINT = 0.20              # share of the icon color in the flat fill
HALO = WHITE                  # color used to separate overlapping parts
_PT_CM = 2.54 / 72.0


def stroke_width(size: float) -> float:
    """Default stroke width (points) of an icon of the given size (data units)."""
    return LW_PER_CM * size * UNIT_CM


def pt_to_units(pt: float) -> float:
    """Convert points to data units."""
    return pt * _PT_CM / UNIT_CM


def mix(color, share: float, base=WHITE):
    """Blend ``share`` of ``color`` with ``(1 - share)`` of ``base`` (default white)."""
    c = np.array(to_rgb(color))
    b = np.array(to_rgb(base))
    return tuple(np.clip(share * c + (1.0 - share) * b, 0, 1))


def _luminance(color) -> float:
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# --------------------------------------------------------------------------- geometry
def _arc(cx, cy, r, a0, a1, n=None, ry=None):
    """Points on a circular (or elliptical, if ry) arc from a0 to a1 degrees."""
    ry = r if ry is None else ry
    if n is None:
        n = max(6, int(abs(a1 - a0) / 3.0) + 1)
    t = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([cx + r * np.cos(t), cy + ry * np.sin(t)])


def _round_poly(pts, r, n=7):
    """Replace each corner of a closed polygon by a quadratic fillet of size r.

    ``r`` may be a scalar or one value per vertex (0 keeps the corner sharp)."""
    P = np.asarray(pts, float)
    m = len(P)
    rs = np.broadcast_to(np.asarray(r, float), (m,))
    out = []
    for i in range(m):
        p, a, b = P[i], P[i - 1], P[(i + 1) % m]
        if rs[i] <= 0:
            out.append(p)
            continue
        da, db = a - p, b - p
        la, lb = np.hypot(*da), np.hypot(*db)
        if la < 1e-9 or lb < 1e-9:
            out.append(p)
            continue
        t = min(rs[i], 0.5 * la, 0.5 * lb)
        p1, p2 = p + da / la * t, p + db / lb * t
        for u in np.linspace(0, 1, n):
            out.append((1 - u) ** 2 * p1 + 2 * u * (1 - u) * p + u ** 2 * p2)
    return np.array(out)


def _rrect(x0, y0, x1, y1, r, n=7):
    """Rounded rectangle polygon (r may be a scalar or 4 values: ll, lr, ur, ul)."""
    return _round_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], r, n)


def _pill(x0, y0, x1, y1):
    """Stadium shape (fully round ends) between x0..x1, y0..y1."""
    h = (y1 - y0) / 2.0
    cy = (y0 + y1) / 2.0
    right = _arc(x1 - h, cy, h, -90, 90, 24)
    left = _arc(x0 + h, cy, h, 90, 270, 24)
    return np.vstack([right, left])


def _offset_polyline(pts, w):
    """Closed polygon of a polyline thickened to width w (mitred joins, flat ends)."""
    P = np.asarray(pts, float)
    n = len(P)
    normals = []
    for i in range(n):
        if i == 0:
            d = P[1] - P[0]
            nv = np.array([-d[1], d[0]]) / np.hypot(*d)
        elif i == n - 1:
            d = P[-1] - P[-2]
            nv = np.array([-d[1], d[0]]) / np.hypot(*d)
        else:
            d1 = P[i] - P[i - 1]
            d2 = P[i + 1] - P[i]
            n1 = np.array([-d1[1], d1[0]]) / np.hypot(*d1)
            n2 = np.array([-d2[1], d2[0]]) / np.hypot(*d2)
            m = n1 + n2
            m = m / np.hypot(*m)
            nv = m / max(np.dot(m, n1), 0.3)
        normals.append(nv)
    N = np.array(normals) * (w / 2.0)
    return np.vstack([P + N, (P - N)[::-1]])


def _bust_parts(cx=0.0, cy=0.0, s=1.0):
    """Head circle and shoulders polygon of a person bust (unit design ~0.64 x 0.88)."""
    arc = _arc(0.0, -0.20, 0.32, 0, 180, 60, ry=0.25)
    ring = np.vstack([[(-0.32, -0.44), (0.32, -0.44)], arc])
    rs = np.zeros(len(ring))
    rs[:2] = 0.08
    body = _round_poly(ring, rs, 7) * s + [cx, cy]
    head = (cx, cy + 0.28 * s, 0.16 * s)
    return head, body


def _closed_path(rings):
    """Path from one or more closed rings (later rings with opposite winding = holes)."""
    verts, codes = [], []
    for ring in rings:
        ring = np.asarray(ring, float)
        verts.extend(ring.tolist())
        verts.append(ring[0].tolist())
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(ring) - 1) + [Path.CLOSEPOLY])
    return Path(verts, codes)


# --------------------------------------------------------------------------- drawing context
class _Icon:
    """Holds position, scale and style of one icon; draws in unit-box coordinates."""

    def __init__(self, ax, x, y, size, color, fill, lw, style, zorder, alpha):
        if style not in ("flat", "line"):
            raise ValueError("style must be 'flat' or 'line'")
        self.ax, self.x, self.y, self.s = ax, x, y, size
        self.color = color
        self.style = style
        self.flat = style == "flat"
        self.lw = stroke_width(size) if lw is None else lw
        self.fill_arg = fill
        # main body fill
        if fill is not None:
            self.body = fill
        else:
            self.body = mix(color, FLAT_TINT) if self.flat else "none"
        # fill for parts that must hide what is behind them
        self.occlude = fill if fill is not None else (self.body if self.flat else HALO)
        self.z = zorder
        self.alpha = alpha
        self.artists = []

    # coordinates -------------------------------------------------------------
    def T(self, pts):
        return np.asarray(pts, float) * self.s + [self.x, self.y]

    def L(self, k=1.0):
        return self.lw * k

    # primitives ------------------------------------------------------------
    def shape(self, rings, face=None, edge="default", lw=None, dz=0.0, halo=0.0):
        """Closed shape(s) in unit coords. rings: one ring or a list of rings."""
        if isinstance(rings, np.ndarray) and rings.ndim == 2:
            rings = [rings]
        elif not isinstance(rings, (list, tuple)) or np.asarray(rings[0]).ndim == 1:
            rings = [np.asarray(rings, float)]
        rings = [self.T(r) for r in rings]
        edge = self.color if edge == "default" else edge
        face = self.body if face is None else face
        lw = self.lw if lw is None else lw
        path = _closed_path(rings)
        if halo > 0:
            hp = PathPatch(path, facecolor=HALO, edgecolor=HALO, lw=lw + halo,
                           joinstyle="round", capstyle="round", zorder=self.z + dz - 0.001,
                           alpha=self.alpha)
            self.ax.add_patch(hp)
            self.artists.append(hp)
        p = PathPatch(path, facecolor=face, edgecolor="none" if edge is None else edge,
                      lw=lw if edge is not None else 0, joinstyle="round", capstyle="round",
                      zorder=self.z + dz, alpha=self.alpha)
        self.ax.add_patch(p)
        self.artists.append(p)
        return p

    def line(self, pts, color=None, lw=None, dz=0.01, cap="round", halo=0.0, ls="-"):
        P = self.T(pts)
        color = self.color if color is None else color
        lw = self.lw if lw is None else lw
        if halo > 0:
            h = Line2D(P[:, 0], P[:, 1], lw=lw + halo, color=HALO, solid_capstyle="round",
                       solid_joinstyle="round", zorder=self.z + dz - 0.001, alpha=self.alpha)
            self.ax.add_line(h)
            self.artists.append(h)
        ln = Line2D(P[:, 0], P[:, 1], lw=lw, color=color, solid_capstyle=cap,
                    solid_joinstyle="round", dash_capstyle=cap, zorder=self.z + dz,
                    alpha=self.alpha, linestyle=ls)
        self.ax.add_line(ln)
        self.artists.append(ln)
        return ln

    def circle(self, cx, cy, r, face=None, edge="default", lw=None, dz=0.0, halo=0.0):
        X, Y = self.T([cx, cy])
        edge = self.color if edge == "default" else edge
        face = self.body if face is None else face
        lw = self.lw if lw is None else lw
        if halo > 0:
            h = Circle((X, Y), r * self.s, facecolor=HALO, edgecolor=HALO, lw=lw + halo,
                       zorder=self.z + dz - 0.001, alpha=self.alpha)
            self.ax.add_patch(h)
            self.artists.append(h)
        c = Circle((X, Y), r * self.s, facecolor=face, edgecolor="none" if edge is None else edge,
                   lw=lw if edge is not None else 0, zorder=self.z + dz, alpha=self.alpha)
        self.ax.add_patch(c)
        self.artists.append(c)
        return c

    def text(self, cx, cy, s, fontsize, color, weight="bold"):
        """Text whose cap height is centered on (cx, cy) in unit coords."""
        X, Y = self.T([cx, cy])
        t = self.ax.text(X, Y - 0.358 * pt_to_units(fontsize), s, ha="center", va="baseline",
                         fontsize=fontsize, color=color, family=FONT, weight=weight,
                         zorder=self.z + 0.3, alpha=self.alpha)
        self.artists.append(t)
        return t


def _ctx(ax, x, y, size, color, fill, lw, style, zorder, alpha):
    return _Icon(ax, x, y, size, color, fill, lw, style, zorder, alpha)


def _house_into(c: _Icon, cx=0.0, cy=0.0, s=1.0, door=True, occlude=False, dz=0.0):
    """Draw the house glyph into context c (unit design ~0.96 x 0.88)."""
    T = lambda p: np.asarray(p, float) * s + [cx, cy]
    body = _round_poly(T([(-0.34, -0.42), (0.34, -0.42), (0.34, 0.06), (0.0, 0.34),
                          (-0.34, 0.06)]), 0.05 * s)
    face = c.occlude if occlude else None
    c.shape(body, face=face, dz=dz, lw=c.lw)
    roof = T([(-0.47, -0.005), (0.0, 0.385), (0.47, -0.005)])
    if c.flat:
        band = _round_poly(_offset_polyline(roof + [0, 0.045 * s], 0.11 * s), 0.035 * s)
        c.shape(band, face=c.color, edge=c.color, lw=c.L(0.5), dz=dz + 0.02)
    else:
        c.line(roof + [0, 0.03 * s], dz=dz + 0.02)
    if door:
        d = _rrect(*T([-0.085, -0.42]), *T([0.085, -0.15]), [0, 0, 0.04 * s, 0.04 * s])
        c.shape(d, face=c.color if c.flat else "none", dz=dz + 0.02, lw=c.L(0.9))


def _badge(c: _Icon, cx, cy, text, color, fontsize=None, rmin=0.2):
    fs = fontsize if fontsize is not None else max(MIN_FONT_PT, 8.0 * c.s / 0.8)
    tw = TextPath((0, 0), str(text), size=fs,
                  prop=FontProperties(family=FONT, weight="bold")).get_extents().width
    tw_u = pt_to_units(tw) / c.s                     # unit-box width of the text
    cap_u = pt_to_units(0.716 * fs) / c.s
    r = max(rmin, 0.5 * cap_u + 0.075)
    half = max(r, 0.5 * tw_u + 0.08)
    ring = _pill(cx - half, cy - r, cx + half, cy + r) if half > r + 1e-6 else \
        _arc(cx, cy, r, 0, 360, 72)
    c.shape(ring, face=color, edge=HALO, lw=c.L(1.6), dz=0.1)
    c.text(cx, cy, str(text), fs, WHITE if _luminance(color) < 0.6 else INK)


def house_count(ax, x, y, size, count=3, color=INK, fill=None, lw=None, style="flat",
                zorder=3, alpha=1.0, badge_color=None, fontsize=None):
    """House with a round count badge: several records at one home location."""
    c = _ctx(ax, x, y, size, color, fill, lw, style, zorder, alpha)
    _house_into(c, cx=-0.06, cy=-0.03, s=0.92)
    _badge(c, 0.30, 0.31, count, color if badge_color is None else badge_color, fontsize)
    return c.artists


def _three_busts(c: _Icon, fills):
    """Two people behind, one in front (unit design ~1.0 x 0.84)."""
    s_back, s_front = 0.70, 0.86
    for k, sx in ((0, -0.29), (2, 0.29)):
        (hx, hy, hr), body = _bust_parts(sx, 0.07, s_back)
        c.shape(body, face=fills[k])
        c.circle(hx, hy, hr, face=fills[k])
    (hx, hy, hr), body = _bust_parts(0.0, -0.04, s_front)
    c.shape(body, face=fills[1], dz=0.05, halo=c.L(2.6))
    c.circle(hx, hy, hr, face=fills[1], dz=0.05, halo=c.L(2.6))


def people(ax, x, y, size, color=INK, fill=None, lw=None, style="flat", zorder=3, alpha=1.0):
    """A group of three residents."""
    c = _ctx(ax, x, y, size, color, fill, lw, style, zorder, alpha)
    f = c.body if c.flat or fill is not None else HALO
    _three_busts(c, [f, f, f])
    return c.artists


def spectrum_arrow(ax, x0, x1, y, colors, ticks=None, height=0.16, head=None, fontsize=8,
                   text_color=INK, tick_color=RULE, zorder=2, alpha=1.0, edge=None,
                   label_gap=0.10, n=160):
    """Double-headed arrow filled with a left-to-right color gradient.

    ``colors``: two or more colors; ``ticks``: list of (x, label) drawn under the arrow."""
    fontsize = max(MIN_FONT_PT, fontsize)
    h = height
    hl = 1.05 * h if head is None else head
    hw = 0.95 * h
    pts = [(x0, y), (x0 + hl, y + hw), (x0 + hl, y + h / 2), (x1 - hl, y + h / 2),
           (x1 - hl, y + hw), (x1, y), (x1 - hl, y - hw), (x1 - hl, y - h / 2),
           (x0 + hl, y - h / 2), (x0 + hl, y - hw)]
    rr = [0.10 * h, 0.08 * h, 0.04 * h, 0.04 * h, 0.08 * h, 0.10 * h, 0.08 * h, 0.04 * h,
          0.04 * h, 0.08 * h]
    poly = _round_poly(pts, rr, 5)
    path = _closed_path([poly])
    clip = PathPatch(path, transform=ax.transData, facecolor="none", edgecolor="none")
    cmap = LinearSegmentedColormap.from_list("spec", list(colors))
    arts = []
    xs = np.linspace(x0, x1, n + 1)
    dx = xs[1] - xs[0]
    for k in range(n):
        col = cmap((k + 0.5) / n)
        r = Polygon([(xs[k], y - hw), (xs[k] + dx * 1.6, y - hw), (xs[k] + dx * 1.6, y + hw),
                     (xs[k], y + hw)], closed=True, facecolor=col, edgecolor="none",
                    zorder=zorder, alpha=alpha)
        ax.add_patch(r)
        r.set_clip_path(clip)
        arts.append(r)
    if edge is not None:
        e = PathPatch(path, facecolor="none", edgecolor=edge, lw=0.6, joinstyle="round",
                      zorder=zorder + 0.01, alpha=alpha)
        ax.add_patch(e)
        arts.append(e)
    if ticks:
        ty0 = y - hw - 0.04
        for tx, label in ticks:
            ln = Line2D([tx, tx], [ty0, ty0 - 0.08], color=tick_color, lw=0.8,
                        solid_capstyle="round", zorder=zorder, alpha=alpha)
            ax.add_line(ln)
            arts.append(ln)
            if label:
                t = ax.text(tx, ty0 - 0.08 - label_gap - 0.716 * pt_to_units(fontsize), label,
                            ha="center", va="baseline",
                            fontsize=fontsize, family=FONT, color=text_color, zorder=zorder,
                            alpha=alpha)
                arts.append(t)
    return arts


def text_width(text, fontsize=8, weight="normal"):
    """Width of a text string in data units (Arial)."""
    tp = TextPath((0, 0), text, size=fontsize, prop=FontProperties(family=FONT, weight=weight))
    return pt_to_units(tp.get_extents().width)
