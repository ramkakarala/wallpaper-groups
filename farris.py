"""Wallpaper patterns from symmetrised Fourier series, after Frank Farris.

    python farris.py p4g -o p4g.png
    python farris.py p31m --style tiles --seed 3
    python farris.py p6 --photo flower.jpg
    python farris.py p3 --terms "1,0:1  2,-1:0.6j  3,1:0.3"
    python farris.py all -o sheet.png              # contact sheet of all 17 groups

Method (F. A. Farris, "Creating Symmetry", Princeton University Press, 2015):

1. In cell coordinates u, the waves e(k.u) = exp(2 pi i k.u) with integer k are
   exactly those with the periods of the lattice.
2. Averaging a wave over the operations u -> W u + w of a group G makes it invariant:
       (1/|G|) sum e(k.(W u + w)) = (1/|G|) sum e(k.w) e((W^T k).u)
   so symmetry becomes a "recipe" linking the coefficients at the frequencies W^T k.
3. Any combination f = sum a_k (averaged wave k) is a complex-valued function with the
   symmetry of G.
4. Colour the point u with the colour found at f(u) in a picture of the complex plane:
   a colour wheel, or any photograph.
"""
import argparse

import cv2
import numpy as np

from synthetic import _cell
from wallpaper_groups import _UNIMODULAR, GROUPS

TOO_SYMMETRIC = 0.8   # random series closer than this to an extra symmetry are redrawn


# --- Fourier series: a dict {(k1, k2): complex coefficient} -------------------

def symmetrize(terms, name):
    """Average the series over the group. Waves the group forbids cancel to nothing."""
    out = {}
    for k, a in terms.items():
        for W, w in GROUPS[name]:
            h = tuple(int(v) for v in np.array(W).T @ k)
            out[h] = out.get(h, 0) + a * np.exp(2j * np.pi * np.dot(k, w)) / len(GROUPS[name])
    return {h: c for h, c in out.items() if abs(c) > 1e-9}


def evaluate(series, u, v):
    """Value of the series at cell coordinates u, v (arrays of equal shape)."""
    return sum(c * np.exp(2j * np.pi * (h[0] * u + h[1] * v)) for h, c in series.items())


def extra_symmetry(series, name, A, up_to_colour=False, n=96):
    """How close the series comes to a symmetry outside the group; 1 means it has one.

    An invariant function can have more symmetry than was asked for: too few waves, or
    unlucky ones, may give p4m instead of p4. For each rotation or mirror W that the
    cell A allows, this correlates f(W u + w) with f(u) over a grid of shifts w.
    up_to_colour: also count f(W u + w) = c f(u) with |c| = 1, a colour symmetry.
    """
    point_group = {W for W, _ in GROUPS[name]}
    total = sum(abs(c) ** 2 for c in series.values())
    worst = 0.0
    for W in _UNIMODULAR:
        M = A @ W @ np.linalg.inv(A)
        identity = np.array_equal(W, np.eye(2))
        # Skip W that distort the cell. For W in the group, an extra shift would imply
        # an extra translation, which the identity already tests for.
        if not np.allclose(M @ M.T, np.eye(2), atol=1e-6) or (
                not identity and tuple(map(tuple, W.tolist())) in point_group):
            continue
        spectrum = np.zeros((n, n), complex)
        for h, c in series.items():
            image = tuple(int(v) for v in W.T @ h)
            spectrum[h[0] % n, h[1] % n] += c * np.conj(series.get(image, 0))
        corr = np.fft.ifft2(spectrum) * n * n / total
        corr = np.abs(corr) if up_to_colour else corr.real
        if identity:
            # Shifts near zero trivially match.
            d = np.abs(np.fft.fftfreq(n))
            corr[np.hypot(d[:, None], d[None, :]) < .15] = 0
        worst = max(worst, float(corr.max()))
    return worst


def random_series(name, A, rng, n_terms=5, max_freq=3.0):
    """Symmetrised sum of n_terms random waves whose symmetry is the group and no more.

    max_freq: highest frequency in waves per typical cell side; higher is busier.
    It is raised when needed: the larger groups merge many waves into one, which leaves
    too few slow ones to choose from.
    """
    # Frequency of wave k in the plane, scaled so that it equals |k| on a square cell.
    B = np.linalg.inv(A).T * np.sqrt(abs(np.linalg.det(A)))
    waves = {}
    while len(waves) < n_terms + 3:
        r = int(np.ceil(max_freq * 2))             # enough for every cell _cell can make
        for k in np.ndindex(2 * r + 1, 2 * r + 1):
            k = (k[0] - r, k[1] - r)
            size = float(np.linalg.norm(B @ k))
            if 0 < size <= max_freq:
                orbit = symmetrize({k: 1}, name)
                if orbit:
                    # Waves in one orbit average to the same function: keep one of them.
                    waves[frozenset(orbit)] = (k, size)
        max_freq *= 1.15
    waves = list(waves.values())
    for _ in range(500):
        terms = {}
        for i in rng.choice(len(waves), n_terms, replace=False):
            k, size = waves[i]
            # Slower waves are stronger, for large shapes with finer detail on top.
            # Averaging splits a wave over its orbit; the square root restores its strength.
            orbit = len(symmetrize({k: 1}, name))
            terms[k] = (rng.uniform(.5, 1) * np.exp(2j * np.pi * rng.random())
                        * np.sqrt(orbit) / size)
        series = symmetrize(terms, name)
        if extra_symmetry(series, name, A, up_to_colour=True) < TOO_SYMMETRIC:
            return series
    raise ValueError(f"could not find a series with symmetry exactly {name}; "
                     "use more terms or a higher max_freq")


# --- Colouring: complex values z, scaled so that |z| <= 1, to BGR floats 0..255 ---

def _hue(turns):
    """Smooth, evenly bright colour circle."""
    phase = np.asarray(turns)[..., None] + np.array([.62, .33, 0])   # B, G, R
    return 140 + 105 * np.cos(2 * np.pi * phase)


def color_wheel(z):
    """Hue shows the argument. White at 0, full colour half way out, dark at the rim."""
    r = np.abs(z)[..., None]
    c = _hue(np.angle(z) / (2 * np.pi))
    c = c + (250 - c) * np.clip(1 - r / .45, 0, 1) ** 1.3
    return c * (1 - .85 * np.clip((r - .45) / .55, 0, 1))


def color_tiles(z, sectors=6, rings=(.22, .5)):
    """Flat colours with dark outlines: the plane cut into sectors and rings."""
    ring = np.digitize(np.abs(z), rings)
    # The offset keeps sector edges off the real and imaginary axes: with real coefficients
    # f is often exactly real, and rounding errors would then flicker between two sectors.
    sector = np.floor(np.angle(z) / (2 * np.pi) * sectors + .37).astype(int) % sectors
    sector[ring == 0] = 0
    label = ring * sectors + sector
    c = _hue(sector / sectors)
    c[ring == 1] += (250 - c[ring == 1]) * .5
    c[ring == 0] = (225, 240, 248)
    edge = np.zeros(z.shape, np.uint8)
    edge[:, 1:] |= label[:, 1:] != label[:, :-1]
    edge[1:] |= label[1:] != label[:-1]
    width = max(3, z.shape[0] // 400) | 1
    c[cv2.dilate(edge, np.ones((width, width), np.uint8)) > 0] = (45, 38, 35)
    return c


def color_photo(z, photo):
    """Look z up in a photograph whose largest centred disc is |z| <= 1."""
    h, w = photo.shape[:2]
    s = (min(h, w) - 1) / 2
    x, y = (w - 1) / 2 + s * z.real, (h - 1) / 2 - s * z.imag
    return cv2.remap(photo, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)


# --- Rendering ----------------------------------------------------------------

def render(series, A, size=1200, style="wheel", photo=None, oversample=2):
    """BGR image, size x size. The columns of A are the cell vectors in pixels."""
    n = size * oversample
    t = (np.arange(n) + .5) / oversample - size / 2
    H = np.array(list(series))
    c = np.array(list(series.values()))
    F = H @ np.linalg.inv(A)                       # frequencies in cycles per pixel
    # exp(2 pi i (p x + q y)) = exp(2 pi i p x) exp(2 pi i q y), so the whole image is
    # one matrix product. y points up, as in the book.
    X = np.exp(2j * np.pi * np.outer(F[:, 0], t))
    Y = np.exp(2j * np.pi * np.outer(-t, F[:, 1]))
    z = (Y * c) @ X
    # Scale by one full cell, not by the visible part, so that cropping changes nothing.
    g = np.arange(128) / 128
    z /= np.abs(evaluate(series, *np.meshgrid(g, g))).max() * 1.001
    if photo is not None:
        img = color_photo(z, photo)
    else:
        img = {"wheel": color_wheel, "tiles": color_tiles}[style](z)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def make_wallpaper(name, size=1200, period=240, seed=0, style="wheel", photo=None,
                   n_terms=5, max_freq=3.0, terms=None, rotate=0.0):
    """Return (image, series, A) for one group.

    period: typical cell side in pixels. rotate: degrees anticlockwise. terms: your own
    {(k1, k2): coefficient}, in place of random waves; it is symmetrised first.
    The seed also picks the cell shape where the group leaves it free.
    """
    rng = np.random.default_rng(seed)
    a = np.radians(rotate)
    A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ _cell(name, period, rng)
    if terms is None:
        series = random_series(name, A, rng, n_terms, max_freq)
    else:
        series = symmetrize(terms, name)
        if not any(h != (0, 0) for h in series):
            raise ValueError(f"these terms cancel or are constant under {name}")
    return render(series, A, size, style, photo), series, A


def parse_terms(text):
    """'1,0:1  2,-1:0.5+0.3j' -> {(1, 0): 1, (2, -1): 0.5+0.3j}"""
    terms = {}
    for part in text.split():
        try:
            k, a = part.split(":")
            k1, k2 = k.split(",")
            key = int(k1), int(k2)
            terms[key] = terms.get(key, 0) + complex(a)
        except ValueError:
            raise ValueError(f"bad term {part!r}; expected k1,k2:coefficient") from None
    if not terms:
        raise ValueError("no terms given")
    return terms


def contact_sheet(tile=360, columns=6, **options):
    """All 17 groups in one labelled image."""
    pad, text = 12, 34
    rows = -(-len(GROUPS) // columns)
    sheet = np.full((rows * (tile + text + pad) + pad, columns * (tile + pad) + pad, 3),
                    255, np.uint8)
    for i, name in enumerate(GROUPS):
        y = pad + (i // columns) * (tile + text + pad)
        x = pad + (i % columns) * (tile + pad)
        sheet[y:y + tile, x:x + tile] = make_wallpaper(name, size=tile, **options)[0]
        cv2.putText(sheet, name, (x, y + tile + 25), cv2.FONT_HERSHEY_SIMPLEX, .8,
                    (40, 40, 40), 2, cv2.LINE_AA)
    return sheet


def main():
    p = argparse.ArgumentParser(description="Wallpaper patterns from Fourier series.")
    p.add_argument("group", choices=[*GROUPS, "all"], metavar="group",
                   help=", ".join(GROUPS) + ", or all")
    p.add_argument("-o", "--output", help="default: <group>.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--style", choices=["wheel", "tiles"], default="wheel")
    p.add_argument("--photo", help="colour with this photograph instead of a style")
    p.add_argument("--n-terms", type=int, default=5, help="number of random waves")
    p.add_argument("--max-freq", type=float, default=3.0, help="higher is busier")
    p.add_argument("--terms", help='your own waves: "k1,k2:coefficient ..."')
    p.add_argument("--size", type=int, help="pixels (default 1200; 360 per tile for all)")
    p.add_argument("--period", type=float, help="cell side in pixels (default size / 5, "
                   "or size / 3 for all)")
    p.add_argument("--rotate", type=float, default=0.0, help="degrees")
    a = p.parse_args()
    every = a.group == "all"
    size = a.size or (360 if every else 1200)
    period = a.period or size / (3 if every else 5)
    if size < 1 or period <= 0 or a.n_terms < 1 or a.max_freq <= 0:
        p.error("size, period, n-terms and max-freq must be positive")
    photo = None
    if a.photo:
        photo = cv2.imread(a.photo)
        if photo is None:
            p.error(f"cannot read {a.photo}")
    try:
        options = dict(period=period, seed=a.seed, style=a.style, photo=photo,
                       n_terms=a.n_terms, max_freq=a.max_freq, rotate=a.rotate,
                       terms=parse_terms(a.terms) if a.terms else None)
        if every:
            img = contact_sheet(tile=size, **options)
        else:
            img, series, A = make_wallpaper(a.group, size=size, **options)
            if extra_symmetry(series, a.group, A) > .999:
                print(f"warning: these terms have more symmetry than {a.group}; add waves")
    except ValueError as e:
        p.error(str(e))
    out = a.output or f"{a.group}.png"
    try:
        saved = cv2.imwrite(out, img)
    except cv2.error:
        saved = False
    if not saved:
        p.error(f"cannot write {out}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
