#!/usr/bin/env python3
"""Identify the wallpaper group (1 of 17) of a photographed pattern, ignoring colour.

Pipeline (see README.md):
  1. structure map   colour image -> strength of boundaries, saturated so that a
                     red/white edge counts the same as a blue/green one
  2. rectification   camera tilt that makes the Fourier spectrum most peaked
  3. lattice         peaks of IFFT(|FFT|^2), refined on the Fourier coefficients
  4. coefficients    F(h,k) at the reciprocal-lattice points only
  5. symmetry        op (W|w) holds  <=>  F(hW) = F(h) exp(2 pi i h.w); each of the
                     17 groups is scored with one common origin for all its ops

Usage:  python wallpaper_classifier.py photo.jpg [--plot out.png]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

from wallpaper_groups import GROUPS, ORDER, SETTINGS

# --- Tunable thresholds -----------------------------------------------------
# Set by hand from synthetic patterns and the images in images/real/tune.
# ACCEPT is the main one. Raising it demands more exact symmetry (risk: a true
# symmetry of a hand-made pattern is missed); lowering it is more forgiving (risk:
# an almost-symmetric pattern is promoted to a larger group).
ACCEPT = 0.70        # every operation of a group must correlate at least this well,
                     # relative to how well the photo's own repeats agree
LATTICE_TOL = 1.10   # how far the measured cell may be from the ideal shape
MAX_TILT = 50.0      # degrees
EDGE_FLOOR = 8.0     # colour steps weaker than this (Lab units) are paper grain
SAME_SHIFT = 0.85    # a shift matching this well, relative to true ones, is a repeat


# ---------------------------------------------------------------- 1. structure
def structure_map(bgr, sigma=1.2, local=40.0):
    """Colour-blind boundary map in [0, 1).

    Keeps where the boundaries are and discards which colours they separate.
    sigma: smoothing in pixels. local: radius over which contrast is evened out.
    Limitation: two touching areas of the same colour have no boundary to find.
    """
    # Lab is used because equal distances in it look roughly equally different, so an
    # edge between two colours of the same brightness is still seen.
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    # Light smoothing: suppresses pixel noise and JPEG artefacts before differentiating.
    lab = cv2.GaussianBlur(lab, (0, 0), sigma)
    # Squared gradient magnitude, summed over L, a and b (x and y derivatives of each).
    e2 = sum(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 +
             cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))
    # Saturate: once an edge is clearly an edge, its colour contrast is irrelevant.
    ref = cv2.GaussianBlur(e2, (0, 0), local) + 1e-9
    # Response of the filters above to a step edge of height EDGE_FLOOR
    # (the 3x3 Sobel filter has gain 8, and a blurred unit step has peak slope
    # 1 / (sqrt(2 pi) sigma)). Without it, flat areas would show amplified grain.
    floor = (8 * EDGE_FLOOR / (np.sqrt(2 * np.pi) * sigma)) ** 2
    # Near 0 where e2 is small and near 1 where it is large, so strong and very strong
    # edges end up almost equal. `ref` adapts this to local lighting and contrast.
    return e2 / (e2 + 0.25 * ref + floor)


# ------------------------------------------------------------ 2. rectification
def _camera(shape, focal):
    h, w = shape[:2]
    # Pinhole intrinsics: square pixels, optical axis through the middle of the photo.
    return np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])


def rectifying_homography(tilt, K, center, scale, N):
    """Undo a camera tilt (rotation vector, radians). `center` of the photo maps to
    the middle of an N x N canvas, where the area magnification is scale**2."""
    # Turning a camera about its own centre changes the picture by the homography
    # K R K^-1, whatever the scene. Only two rotation components are needed: the third
    # (roll) just spins the image, and symmetry does not depend on orientation.
    R, _ = cv2.Rodrigues(np.array([tilt[0], tilt[1], 0.0]))
    H = K @ R @ np.linalg.inv(K)
    # Where the centre of the region lands, in homogeneous coordinates (divide by p[2]).
    p = H @ np.array([*center, 1.0])
    # |det J| of a homography at a point is det(H) / w^3
    s = scale / np.sqrt(abs(np.linalg.det(H) / p[2] ** 3))
    # Scale, then translate so that the centre lands at (N/2, N/2).
    T = np.array([[s, 0, N / 2 - s * p[0] / p[2]], [0, s, N / 2 - s * p[1] / p[2]],
                  [0, 0, 1.0]])
    return T @ H


def _cosine(n):
    return np.sin(np.pi * (np.arange(n) + .5) / n).astype(np.float32)


def _warp(img, H, N):
    return cv2.warpPerspective(img, H, (N, N), flags=cv2.INTER_LINEAR)


def _weighted(g, w):
    """Remove the weighted mean, then window."""
    return (g - (g * w).sum() / (w.sum() + 1e-9)) * w


def _peakedness(g, w):
    """Concentration of the power spectrum, corrected for the window's own shape."""
    n = 2 * g.shape[0]
    # P: power spectrum of the windowed pattern. Q: that of the window alone.
    P = np.abs(np.fft.rfft2(_weighted(g, w), (n, n))) ** 2
    Q = np.abs(np.fft.rfft2(w, (n, n))) ** 2
    # sum(P^2) / sum(P)^2 is large when the energy sits in few frequencies. Each peak is
    # a copy of the window's spectrum, so dividing by the same measure for the window
    # stops tilts that merely shrink or enlarge the visible area from winning.
    return ((P ** 2).sum() / P.sum() ** 2) / ((Q ** 2).sum() / Q.sum() ** 2)


def estimate_tilt(struct, mask, K, center, extent, N=192):
    """Search camera tilts for the most sharply peaked spectrum."""
    # A small canvas is enough here and keeps several hundred evaluations fast.
    scale = N / extent
    win = np.outer(_cosine(N), _cosine(N))
    # Blur to match the reduced resolution, which also avoids aliasing.
    pre = cv2.GaussianBlur(struct, (0, 0), max(.5 / scale, .5))

    def value(t):
        if np.hypot(*t) > np.radians(MAX_TILT):
            return 0.0
        H = rectifying_homography(t, K, center, scale, N)
        # The window is warped along with the image, so pixels outside the photo get weight 0.
        w = _warp(mask, H, N) * win
        return float(_peakedness(_warp(pre, H, N), w))

    # Coarse search on a 5 degree grid. The score has many local maxima, so starting a
    # local optimiser from "no tilt" alone would often fail.
    r = np.radians(np.arange(-MAX_TILT, MAX_TILT + 1, 5))
    cands = [(value((a, b)), a, b) for a in r for b in r
             if np.hypot(a, b) <= np.radians(MAX_TILT)]
    best = (value((0, 0)) * 1.03, np.zeros(2))     # slight preference for "no tilt"
    # Polish the four best grid points and keep the best result.
    for _, a, b in sorted(cands, reverse=True)[:4]:
        s = np.radians(3)
        res = minimize(lambda t: -value(t), (a, b), method="Nelder-Mead",
                       options=dict(initial_simplex=[(a, b), (a + s, b), (a, b + s)],
                                    xatol=1e-3, fatol=1e-5, maxiter=60))
        if -res.fun > best[0]:
            best = (-res.fun, res.x)
    return best[1]


# ------------------------------------------------------------------ 3. lattice
def reduce_basis(A):
    """Gauss reduction: shortest basis of the lattice spanned by the columns."""
    a, b = A[:, 0].copy(), A[:, 1].copy()
    while True:
        if a @ a > b @ b:
            a, b = b, a
        # Subtract from the longer vector the whole multiple of the shorter one that brings
        # it closest to perpendicular. When that multiple is 0 the basis is shortest.
        m = np.round((a @ b) / (a @ a))
        if m == 0:
            return np.column_stack([a, b])
        b = b - m * a


def autocorrelation(g, w):
    """Overlap-normalised autocorrelation, computed from the power spectrum."""
    n = 2 * g.shape[0]
    # Wiener-Khinchin theorem: the inverse FFT of the power spectrum is the
    # autocorrelation. Padding to n = 2N prevents wrap-around at the borders.
    num = np.fft.irfft2(np.abs(np.fft.rfft2(_weighted(g, w), (n, n))) ** 2)
    den = np.fft.irfft2(np.abs(np.fft.rfft2(w, (n, n))) ** 2)
    # den measures how much of the windows overlap at each shift. Dividing by it makes
    # long shifts comparable with short ones. Where overlap is below 25% the estimate is
    # too noisy to use, and it is set to 0.
    ac = np.where(den > .25 * den.max(), num / np.maximum(den, 1e-9), 0)
    # Scale so that zero shift scores 1, and move zero shift to the middle of the array.
    return np.fft.fftshift(ac / ac[0, 0])


def find_lattice(g, w, rel=0.80):
    """Two shortest independent translations; returns (A, translation score).

    The columns of A are the translations in pixels. rel: how good a translation
    must be, relative to the best one, to count.
    """
    ac = autocorrelation(cv2.GaussianBlur(g, (0, 0), 1.5), w)
    c = ac.shape[0] // 2
    # Local maxima: candidate translations that map the pattern onto itself.
    peak = (ac == maximum_filter(ac, 7)) & (ac > .1)
    ys, xs = np.nonzero(peak)
    v = np.column_stack([xs - c, ys - c]).astype(float)
    s, r = ac[ys, xs], np.hypot(*v.T)
    # Ignore the central peak (zero shift).
    keep = r > 5
    v, s, r = v[keep], s[keep], r[keep]
    if len(s) < 4:
        raise ValueError("no repeating lattice found: show more periods of the pattern")
    # Keep translations nearly as good as the best one; weaker peaks are partial matches.
    good = s >= rel * s.max()
    v, s, r = v[good], s[good], r[good]
    # Shortest good translation first, then the shortest one pointing another way. The
    # cross product test (sin of the angle > .25, about 15 degrees) rejects parallel ones.
    order = np.argsort(r)
    a = v[order[0]]
    for i in order[1:]:
        if abs(a[0] * v[i][1] - a[1] * v[i][0]) > .25 * r[order[0]] * r[i]:
            return reduce_basis(np.column_stack([a, v[i]])), float(s.max())
    raise ValueError("pattern repeats in one direction only (a frieze?)")


# ------------------------------------------------------------- 4. coefficients
def _harmonics(A, qmax, H=16):
    """Integer indices (h, k) of lattice frequencies up to qmax cycles per pixel.

    A periodic pattern has energy only at the frequencies h A^-1 with integer h
    (the reciprocal lattice), so these few numbers describe it completely.
    """
    # (0, 0) is the mean brightness and says nothing about symmetry.
    h = np.array([(i, j) for i in range(-H, H + 1) for j in range(-H, H + 1)
                  if (i, j) != (0, 0)])
    q = h @ np.linalg.inv(A)                     # reciprocal vectors, cycles/pixel
    # Keep a round disc in frequency, so that no direction is favoured.
    return h[np.hypot(*q.T) <= qmax]


def fourier_coefficients(g, w, A, h):
    """Exact DFT at the (non-integer) frequencies h of the lattice A."""
    N = g.shape[0]
    # Lattice frequencies fall between FFT bins, so the sum is evaluated directly. The
    # exponential separates into an x part and a y part, which turns the double sum into
    # one matrix product plus one column sum. Coordinates start at the canvas centre.
    x = (np.arange(N) - N / 2).astype(np.float32)
    q = (h @ np.linalg.inv(A)).astype(np.float32)
    ex = np.exp(-2j * np.pi * np.outer(x, q[:, 0])).astype(np.complex64)
    ey = np.exp(-2j * np.pi * np.outer(x, q[:, 1])).astype(np.complex64)
    f = _weighted(g, w).astype(np.float32)
    # Sum over x for every row, then (last line) over y.
    Gx = (f @ ex.real) + 1j * (f @ ex.imag)
    return (ey * Gx).sum(0) / w.sum()


def explained_energy(g, w, A, h):
    """Fraction of the image energy carried by the lattice harmonics."""
    F = fourier_coefficients(g, w, A, h)
    # For a perfectly periodic pattern F is the true coefficient, and the windowed
    # energy is sum|F|^2 * sum(w^2). Hence this ratio is about 1 for a perfect repeat.
    return float((np.abs(F) ** 2).sum() * (w ** 2).sum() / (_weighted(g, w) ** 2).sum())


def refine(warp, A, tilt, use_tilt):
    """Polish cell and tilt so the lattice harmonics carry the most energy.
    Coarse to fine: high harmonics are precise but have a narrow basin."""
    # Cell side length in pixels (square root of the area). Below, `order` counts
    # harmonics per cell side, and `step` is the initial step of the optimiser.
    size = np.sqrt(abs(np.linalg.det(A)))
    # Without tilt correction the warped image never changes, so compute it only once.
    fixed = None if use_tilt else warp(tilt)
    for order, step in ((2.5, .02), (5, .008), (8, .003)):
        qmax = min(order / size, .3)
        A0, t0 = A, np.asarray(tilt, float)

        # Parameters: p[:4] is a small relative change of the cell matrix, p[4:] a change of
        # tilt. Starting from zero keeps all of them on a similar scale.
        def unpack(p):
            return A0 @ (np.eye(2) + p[:4].reshape(2, 2)), t0 + p[4:] * 2 if use_tilt else t0
        h = _harmonics(A0, qmax)
        h = h[(h[:, 0] > 0) | ((h[:, 0] == 0) & (h[:, 1] > 0))]   # F(-h) = conj F(h)

        def cost(p):
            Ap, tp = unpack(p)
            if np.hypot(*tp) > np.radians(MAX_TILT + 5):
                return 0.0
            g, w = warp(tp) if use_tilt else fixed
            return -explained_energy(g, w, Ap, h)
        # Nelder-Mead needs no derivatives, which suits a cost that involves warping.
        n = 6 if use_tilt else 4
        simplex = np.vstack([np.zeros(n), np.eye(n) * step])
        res = minimize(cost, np.zeros(n), method="Nelder-Mead",
                       options=dict(initial_simplex=simplex, maxiter=220,
                                    xatol=step / 60, fatol=1e-5))
        A, tilt = unpack(res.x)
    return reduce_basis(A), tilt


def split_halves(w):
    """Two non-overlapping windows (opposite quadrant pairs) for repeatability."""
    N = w.shape[0]
    # t is positive in one half and negative in the other, so t*t' marks quadrant pairs.
    t = np.sin(2 * np.pi * (np.arange(N) + .5) / N)
    s = np.outer(t, t)
    return w * np.maximum(s, 0), w * np.maximum(-s, 0)


def repeatability(g, w, A, h):
    """Agreement of the unit cell between separate parts of the photo, as the
    reliability of the whole-photo average (Spearman-Brown). Limits how well any
    symmetry can possibly score."""
    # Correlate the coefficients measured in the two halves.
    F1, F2 = (fourier_coefficients(g, v, A, h) for v in split_halves(w))
    c = (F1 * F2.conj()).sum().real / np.sqrt((abs(F1)**2).sum() * (abs(F2)**2).sum())
    return float(np.clip(2 * c / (1 + c), 0, 1)) if c > 0 else 0.0


def enlarge_cell(g, w, A):
    """Undo a cell that is too small because some shift *almost* repeats the pattern.
    For each 2- or 3-fold larger cell B, compare the autocorrelation at shifts that
    belong to B with the shifts of A that do not. A true cell shows no difference."""
    blur = max(1.0, .03 * np.sqrt(abs(np.linalg.det(A))))
    ac = autocorrelation(cv2.GaussianBlur(g, (0, 0), blur), w)
    c = ac.shape[0] // 2
    # All lattice shifts in reach, except zero. Their autocorrelation values say how well
    # each one maps the pattern onto itself.
    k = np.array([(i, j) for i in range(-12, 13) for j in range(-12, 13) if (i, j) != (0, 0)])
    # Each pass enlarges the cell by at most 3 times; repeat for combined factors.
    for _ in range(4):
        v = k @ A.T
        near = np.abs(v).max(1) < c * .98
        n, v = k[near], v[near]
        # Shifts are not whole pixels, so interpolate the autocorrelation there.
        a = cv2.remap(ac.astype(np.float32), (v[:, 0] + c).astype(np.float32),
                      (v[:, 1] + c).astype(np.float32), cv2.INTER_CUBIC).ravel()
        ok = a != 0                              # zero where too little overlaps
        n, a, r = n[ok], a[ok], np.hypot(*v[ok].T)
        weight = np.exp(-(r / (.35 * c)) ** 2)   # short shifts are the reliable ones
        worst = (SAME_SHIFT, None)
        # The three 2-fold and four 3-fold larger cells. Repeated passes also reach 4, 6, 8,
        # 9...; factors such as 5 or 7 are not tested.
        for m in ([2, 0, 0, 1], [1, 0, 0, 2], [1, 1, 0, 2],
                  [3, 0, 0, 1], [1, 0, 0, 3], [1, 1, 0, 3], [1, 2, 0, 3]):
            P = np.array(m).reshape(2, 2).T
            u = n @ np.linalg.inv(P).T           # coordinates in the larger cell
            inside = np.all(np.abs(u - np.round(u)) < 1e-6, axis=1)
            if inside.sum() < 2 or inside.all():   # too few repeats in view to judge
                continue
            # Shifts that are lost in the larger cell, relative to those that are kept. About 1:
            # all are equally good, so the small cell is right. Clearly lower: they were not
            # true repeats, and the larger cell is the real one.
            ratio = (np.average(a[~inside], weights=weight[~inside]) /
                     max(np.average(a[inside], weights=weight[inside]), 1e-6))
            if ratio < worst[0]:
                worst = (ratio, A @ P)
        if worst[1] is None:
            break
        A = reduce_basis(worst[1])
    return A


# ----------------------------------------------------------------- 5. symmetry
class SymmetryScorer:
    """Correlation of the pattern with its image under any operation (W|w).

    1 means the operation maps the pattern exactly onto itself, 0 means no relation.
    h: harmonic indices, F: their coefficients, A: cell (columns, in pixels).
    Results are cached per matrix W, since the groups share most of them.
    """

    M = 48            # origin grid; divisible by 2, 3, 4, 6

    def __init__(self, h, F, A):
        self.h, self.A = h, A
        # Store the coefficients in a square array indexed by (h + H, k + H), so that the
        # coefficient at any other index can be looked up directly.
        H = self.H = int(np.abs(h).max())
        self.box = np.zeros((2 * H + 1, 2 * H + 1), complex)
        self.box[h[:, 0] + H, h[:, 1] + H] = F
        self.F = F
        self._terms, self._maps = {}, {}

    def distortion(self, W):
        """1 if W is an isometry of the measured cell; for a rotation by 90 deg this
        is the cell's side ratio."""
        # W in pixel coordinates is A W A^-1. For a rotation or mirror both singular values
        # are 1; otherwise their ratio tells how much W stretches the plane.
        s = np.linalg.svd(self.A @ np.array(W) @ np.linalg.inv(self.A), compute_uv=False)
        return float(np.sqrt(s[0] / s[1]))

    def terms(self, W):
        if W not in self._terms:
            # Symmetry relation: if f(Wx + w) = f(x), then F(hW) = F(h) exp(2 pi i h.w), with h
            # a row vector. So pair every F(h) with F(hW); the phase of the product carries w.
            h2 = self.h @ np.array(W)
            ok = (np.abs(h2) <= self.H).all(1)
            F2 = np.zeros(len(h2), complex)
            F2[ok] = self.box[h2[ok, 0] + self.H, h2[ok, 1] + self.H]
            # Zero entries mean hW was not measured; they are left out of the normalisation.
            G = self.F * F2.conj()
            ok = F2 != 0
            norm = np.sqrt((np.abs(self.F[ok]) ** 2).sum() * (np.abs(F2[ok]) ** 2).sum())
            self._terms[W] = G / (norm + 1e-12)
        return self._terms[W]

    def corr(self, W, w):
        return float((self.terms(W) * np.exp(2j * np.pi * (self.h @ w))).sum().real)

    def corr_map(self, W):
        """corr(W, w) for all w on an M x M grid, by one inverse FFT."""
        if W not in self._maps:
            # corr(W, w) is a Fourier series in w with coefficients terms(W). Placing them on a
            # grid (indices modulo M) and inverting gives every shift at once. ifft2 divides by
            # M^2, which is multiplied back.
            grid = np.zeros((self.M, self.M), complex)
            np.add.at(grid, (self.h[:, 0] % self.M, self.h[:, 1] % self.M), self.terms(W))
            self._maps[W] = np.fft.ifft2(grid).real * self.M ** 2
        return self._maps[W]

    def score(self, name):
        """Best (setting, origin) for a group -> dict, or None if the cell shape
        rules the group out."""
        M, best = self.M, None
        I, J = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
        # Try each version of the group. The cell shape test comes first because it is cheap
        # and rules out, for example, four-fold rotation in a clearly oblong cell.
        for setting in SETTINGS[name]:
            ops = [(W, np.array(w)) for W, w in setting if W != ((1, 0), (0, 1))]
            if any(self.distortion(W) > LATTICE_TOL for W, _ in ops):
                continue
            if not ops:
                return dict(min=1.0, mean=1.0, ops=[], origin=np.zeros(2))
            # total[i, j] is the summed correlation of all operations if the group's origin lies
            # at (i/M, j/M). Sharing one origin is essential: rotations and mirrors that fit only
            # at unrelated positions do not form the group.
            total = np.zeros((M, M))
            for W, w in ops:          # moving the origin to x: w -> w + (I - W) x
                D = np.eye(2, dtype=int) - np.array(W)
                # Shifts of 1/2 fall exactly on the grid because M is even.
                k = np.round(w * M).astype(int)
                total += self.corr_map(W)[(k[0] + D[0, 0] * I + D[0, 1] * J) % M,
                                          (k[1] + D[1, 0] * I + D[1, 1] * J) % M]
            i = np.unravel_index(total.argmax(), total.shape)
            if best is None or total[i] > best[0]:
                best = (total[i], ops, np.array(i) / M)
        if best is None:
            return None
        _, ops, x0 = best

        def each(x):
            return [self.corr(W, w + x - np.array(W) @ x) for W, w in ops]
        # The grid is only 1/48 of a cell fine, so finish with a continuous search.
        res = minimize(lambda x: -np.mean(each(x)), x0, method="Nelder-Mead",
                       options=dict(initial_simplex=x0 + np.array([[0, 0], [.01, 0], [0, .01]]),
                                    xatol=1e-4, fatol=1e-5))
        # The minimum decides: a group is present only if ALL its operations are. The mean
        # only breaks ties between groups of equal size.
        c = each(res.x)
        return dict(min=min(c), mean=float(np.mean(c)), origin=res.x % 1,
                    ops=[(W, tuple(w), v) for (W, w), v in zip(ops, c)])


@dataclass
class Result:
    group: str
    scores: dict            # group -> worst operation correlation (None: impossible cell)
    threshold: float        # correlation that was required in this photo
    margin: float           # distance of the closest accept/reject call from the threshold
    runner_up: str | None   # the group that closest call would have led to
    periodicity: float      # fraction of image energy explained by the lattice
    repeatability: float    # agreement of the unit cell between parts of the photo
    tilt_deg: float
    cell: np.ndarray        # columns = primitive translations in the rectified image
    details: dict = field(repr=False, default_factory=dict)


def choose_group(results, accept):
    """Largest group all of whose operations hold.

    If a pattern has symmetry p4m it also has p4, pmm, p2 and so on, so several
    groups usually pass and the largest is the full answer. Also returns the margin
    and the alternative answer for the least certain decision.
    """
    def pick(t):
        ok = [n for n, r in results.items() if r and r["min"] >= t]
        # p1 always passes (it has no operations to test), so `ok` is never empty.
        return max(ok, key=lambda n: (ORDER[n], results[n]["mean"]))
    group = pick(accept)
    # Move the threshold until the answer changes: that is the least certain decision.
    # It can only change at a group's own score, so test just below and above each one.
    margin, runner = 1.0, None
    for r in results.values():
        if r and r["ops"]:
            for t in (r["min"] - 1e-6, r["min"] + 1e-6):
                alt = pick(t)
                if alt != group and abs(t - accept) < margin:
                    margin, runner = abs(t - accept), alt
    return group, margin, runner


# ---------------------------------------------------------------- entry points
def classify(bgr, focal=None, rectify=True, crop=None, accept=ACCEPT, size=512):
    """bgr: uint8 image. focal: focal length in pixels (default 0.8 x long side, a
    typical phone). crop: (x0, y0, x1, y1) region containing only the pattern.
    rectify: correct camera tilt; switch off for flat scans. accept: see ACCEPT.
    size: side of the square working image in pixels.
    Raises ValueError if the input is unusable or no repeating lattice is found."""
    if bgr is None or bgr.ndim != 3:
        raise ValueError("expected an H x W x 3 colour image")
    # --- Input checks, and reduction of large photos to 1024 pixels
    long0 = max(bgr.shape[:2])
    x0, y0, x1, y1 = crop or (0, 0, bgr.shape[1], bgr.shape[0])
    if not (0 <= x0 < x1 <= bgr.shape[1] and 0 <= y0 < y1 <= bgr.shape[0]):
        raise ValueError("crop lies outside the image")
    s = min(1.0, 1024 / max(x1 - x0, y1 - y0))
    img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    # The optical axis belongs to the full photo, not the crop. That is why the crop is
    # applied as a mask below rather than by cutting the image.
    K = _camera(img.shape, (focal or .8 * long0) * s)
    c0, r0, c1, r1 = (int(round(v * s)) for v in (x0, y0, x1, y1))
    c1, r1 = min(c1, img.shape[1]), min(r1, img.shape[0])
    center, extent = ((c0 + c1) / 2, (r0 + r1) / 2), max(c1 - c0, r1 - r0)

    # --- Step 1. The mask fades out towards its edges to avoid false lines in the spectrum
    struct = structure_map(img)
    mask = np.zeros(img.shape[:2], np.float32)
    mask[r0:r1, c0:c1] = np.sqrt(np.outer(_cosine(r1 - r0), _cosine(c1 - c0)))
    win = np.sqrt(np.outer(_cosine(size), _cosine(size)))

    def H_of(t):
        return rectifying_homography(t, K, center, size / extent, size)

    def warp(t):
        H = H_of(t)
        return _warp(struct, H, size), _warp(mask, H, size) * win

    # --- Steps 2 and 3: tilt, lattice, joint refinement, then the check for a halved cell
    tilt = estimate_tilt(struct, mask, K, center, extent) if rectify else np.zeros(2)
    A, _ = find_lattice(*warp(tilt))
    A, tilt = refine(warp, A, tilt, rectify)

    g, w = warp(tilt)
    A = enlarge_cell(g, w, A)
    # --- Step 4: up to 10 harmonics per cell side, but nothing finer than about 3 pixels
    h = _harmonics(A, min(10 / np.sqrt(abs(np.linalg.det(A))), .3))
    F = fourier_coefficients(g, w, A, h)
    # Square-root amplitudes: otherwise a few strong harmonics hide the asymmetries
    scorer = SymmetryScorer(h, F / np.sqrt(np.abs(F) + 1e-12), A)
    # --- Step 5: score all 17 groups and decide
    results = {n: scorer.score(n) for n in GROUPS}
    rep = repeatability(g, w, A, h)
    # A noisy photo lowers the requirement, but never by more than 10%.
    threshold = accept * max(rep, .9)
    group, margin, runner = choose_group(results, threshold)
    return Result(group, {n: r and r["min"] for n, r in results.items()}, threshold,
                  margin, runner, explained_energy(g, w, A, h), rep, float(np.degrees(np.hypot(*tilt))), A,
                  dict(results=results, structure=g, window=w, h=h, F=F,
                       rectified=_warp(img, H_of(tilt), size)))


def focal_from_exif(path):
    """Focal length in pixels from EXIF, or None."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            # 0x8769 is the EXIF sub-directory, 0xA405 the 35 mm equivalent focal length. A 35 mm
            # frame is 36 mm wide, which converts it to pixels.
            f35 = im.getexif().get_ifd(0x8769).get(0xA405)
            return float(f35) / 36.0 * max(im.size) if f35 else None
    except Exception:
        return None


def save_plot(res, path):
    """Rectified image with cell, structure map, spectrum with reciprocal lattice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g, w, A = res.details["structure"], res.details["window"], res.cell
    N = g.shape[0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    ax[0].imshow(res.details["rectified"][..., ::-1])
    o = A @ res.details["results"][res.group]["origin"]
    o = o + N / 2
    quad = np.array([o, o + A[:, 0], o + A.sum(1), o + A[:, 1], o])
    ax[0].plot(*quad.T, color="white", lw=5)
    ax[0].plot(*quad.T, color="black", lw=2)
    ax[0].set_title(f"Rectified ({res.tilt_deg:.0f}° tilt), primitive cell")
    ax[1].imshow(g * (w > 0), cmap="gray")
    ax[1].set_title("Structure map (colour removed)")
    # Logarithm, because the peaks span several orders of magnitude.
    S = np.log(np.abs(np.fft.fftshift(np.fft.fft2(_weighted(g, w)))) + 1)
    ax[2].imshow(S, cmap="gray", vmin=np.percentile(S, 50), extent=(-.5, .5, .5, -.5))
    qmax = min(5 / np.sqrt(abs(np.linalg.det(A))), .3)
    q = _harmonics(A, qmax) @ np.linalg.inv(A)
    ax[2].plot(*q.T, "o", mfc="none", mec="tab:orange", ms=7)
    ax[2].set(xlim=(-qmax * 1.2, qmax * 1.2), ylim=(qmax * 1.2, -qmax * 1.2),
              title="Fourier spectrum and reciprocal lattice")
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    fig.suptitle(f"Wallpaper group {res.group}", fontsize=16)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Wallpaper group of a photographed pattern.")
    p.add_argument("image")
    p.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="region that contains only the pattern")
    p.add_argument("--focal", type=float, help="focal length in pixels (default: EXIF)")
    p.add_argument("--no-rectify", action="store_true", help="image is already head-on")
    p.add_argument("--accept", type=float, default=ACCEPT,
                   help="strictness: correlation needed for a symmetry to count, relative to "
                        "the photo's repeatability (default %(default)s)")
    p.add_argument("--plot", help="write a diagnostic figure here")
    a = p.parse_args()
    # Keep raw pixel axes, so EXIF rotation cannot disagree with --crop
    img = cv2.imread(a.image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        p.error(f"cannot read image {a.image}")
    try:
        res = classify(img, a.focal or focal_from_exif(a.image), not a.no_rectify,
                       a.crop, a.accept)
    except ValueError as e:
        p.exit(1, f"error: {e}\n")
    print(f"group:        {res.group}")
    print(f"closest call: {res.runner_up} (margin {res.margin:.2f})")
    print(f"threshold:    {res.threshold:.2f}   repeatability: {res.repeatability:.2f}")
    print(f"periodicity:  {res.periodicity:.2f}   camera tilt: {res.tilt_deg:.1f} deg")
    print("weakest-operation correlation per group (- = cell shape rules it out):")
    for n, v in sorted(res.scores.items(), key=lambda t: -(t[1] if t[1] is not None else -9)):
        print(f"  {n:5s} {'-' if v is None else format(v, '.2f')}")
    if a.plot:
        save_plot(res, a.plot)


if __name__ == "__main__":
    main()
