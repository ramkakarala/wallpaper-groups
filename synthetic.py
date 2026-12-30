"""Synthetic wallpaper 'photographs' with known symmetry group, for testing.

A random line drawing is made symmetric under the requested group.  The regions
between the lines are then coloured at random *without* respecting the symmetry,
so only a classifier that really ignores colour gets these right.
"""
import cv2
import numpy as np

from wallpaper_groups import GROUPS, LATTICE


def _cell(name, period, rng):
    """Random cell of the shape the group needs; columns are a and b in pixels.

    Shapes stay away from more symmetric special cases, so that the label is right.
    """
    kind = LATTICE[name]
    if kind == "square":
        a, b = (1, 0), (0, 1)
    elif kind == "hex":
        # Two equal sides at 120 degrees.
        a, b = (1, 0), (-.5, np.sqrt(3) / 2)
    elif kind == "rect":
        # Clearly oblong, so it cannot be mistaken for a square.
        a, b = (1, 0), (0, rng.uniform(1.25, 1.7))
    elif kind == "rhombic":
        # Two equal sides, with angles that stay away from 60 (hexagonal) and 90 (square).
        t = np.radians(rng.choice([rng.uniform(35, 50), rng.uniform(69, 80)]))
        a, b = (np.cos(t / 2), np.sin(t / 2)), (np.cos(t / 2), -np.sin(t / 2))
    else:
        # Unequal sides and no right angle.
        t, r = np.radians(rng.uniform(68, 80)), rng.uniform(1.25, 1.5)
        a, b = (1, 0), (r * np.cos(t), r * np.sin(t))
    A = np.array([a, b], float).T
    # Rescale so that every cell has the same area, period**2 pixels.
    return A * period / np.sqrt(abs(np.linalg.det(A)))


def make_pattern(name, size=1400, period=130, seed=0, color="random", n_strokes=3):
    """Return a flat BGR image of the pattern, seen head-on.

    name: wallpaper group. size: side of the image. period: typical cell side in
    pixels. seed: the same seed always gives the same pattern. color: 'random'
    colours each region independently, 'mono' leaves a plain background.
    """
    rng = np.random.default_rng(seed)
    A = _cell(name, period, rng)
    # Random orientation: the classifier must not rely on horizontal or vertical axes.
    rot = rng.uniform(0, 2 * np.pi)
    A = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ A

    # Random curves in cell coordinates. They have no symmetry of their own, so the
    # pattern's symmetry comes only from the group operations applied below.
    strokes = []
    for _ in range(n_strokes):
        start = rng.uniform(0, 1, 2)
        steps = rng.normal(0, .23, (3, 2))
        p = np.vstack([start, start + np.cumsum(steps, 0)])
        t = np.linspace(0, 1, 24)[:, None]          # cubic Bezier
        strokes.append((1-t)**3*p[0] + 3*t*(1-t)**2*p[1] + 3*t*t*(1-t)*p[2] + t**3*p[3])

    # Range of cells (i, j) needed to cover the canvas, with two to spare.
    corners = np.array([[0, 0], [size, 0], [0, size], [size, size]], float).T - size / 2
    uv = np.linalg.solve(A, corners)
    lo, hi = np.floor(uv.min(1)).astype(int) - 2, np.ceil(uv.max(1)).astype(int) + 2
    polys = []
    # Draw every stroke under every operation, in every cell.
    for W, w in GROUPS[name]:
        for s in strokes:
            base = s @ np.array(W).T + np.array(w)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    xy = (base + (i, j)) @ A.T + size / 2
                    if (xy.max(0) > 0).all() and (xy.min(0) < size).all():
                        # cv2 draws with 1/16 pixel precision (shift = 4 in polylines below).
                        polys.append(np.round(xy * 16).astype(np.int32))
    lines = np.zeros((size, size), np.uint8)
    cv2.polylines(lines, polys, False, 255, max(3, round(period / 28)), cv2.LINE_AA, 4)

    fill = np.full((size, size, 3), (205, 225, 235), np.uint8)
    if color == "random":
        # Each region enclosed by lines gets its own random colour, ignoring the symmetry.
        n, lab = cv2.connectedComponents((lines < 128).astype(np.uint8), connectivity=4)
        palette = np.array([[60, 60, 200], [180, 120, 30], [70, 160, 60],
                            [60, 190, 230], [225, 235, 240], [150, 90, 150]], np.uint8)
        fill = palette[rng.integers(0, len(palette), n)][lab]
        # Extends the colours slightly under the anti-aliased line edges.
        fill = cv2.medianBlur(fill, 5)
    # Paint the dark lines over the coloured regions.
    m = lines[..., None] / 255.0
    return (fill * (1 - m) + np.array([35, 35, 40]) * m).astype(np.uint8)


def photograph(flat, tilt_deg=0, seed=0, out=(1200, 900), focal=0.8, noise=6):
    """Pinhole photo of the flat pattern, tilted about a random axis.

    out: (width, height). focal: focal length relative to the long side.
    noise: standard deviation of the sensor noise, in grey levels.
    """
    rng = np.random.default_rng(seed + 9999)
    W, H = out
    f, S = focal * max(W, H), flat.shape[0]
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    # Tilt about a random axis that lies in the image plane.
    ax = rng.uniform(0, 2 * np.pi)
    R, _ = cv2.Rodrigues(np.radians(tilt_deg) * np.array([np.cos(ax), np.sin(ax), 0]))
    # Homography of a plane at distance f: columns are the plane's x and y axes and its
    # position. At zero tilt one pattern pixel becomes one photo pixel.
    # Anything beyond the pattern's edge is filled with grey, so use a large pattern
    # for strong tilts.
    M = K @ np.column_stack([R[:, 0], R[:, 1], [0, 0, f]]) @ np.array(
        [[1, 0, -S / 2], [0, 1, -S / 2], [0, 0, 1.0]])
    img = cv2.warpPerspective(flat, M, (W, H), flags=cv2.INTER_AREA,
                              borderValue=(120, 120, 120)).astype(float)
    yy, xx = np.mgrid[0:H, 0:W]
    # Uneven lighting: a brightness ramp in a random direction.
    g = rng.uniform(-.35, .35, 2)
    img *= (.85 + g[0] * (xx / W - .5) + g[1] * (yy / H - .5))[..., None]
    # Slight defocus, sensor noise and, in the last line, JPEG compression.
    img = cv2.GaussianBlur(img, (0, 0), .8) + rng.normal(0, noise, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
