"""Checks that farris.py produces the requested symmetry, and no more."""
import numpy as np

from farris import evaluate, extra_symmetry, make_wallpaper, render, symmetrize
from wallpaper_groups import GROUPS


def test_invariant_and_exact():
    u, v = np.random.default_rng(1).uniform(-2, 2, (2, 500))
    for name, ops in GROUPS.items():
        for seed in range(5):
            _, series, A = make_wallpaper(name, size=16, seed=seed)
            f = evaluate(series, u, v)
            for W, w in ops:
                p = np.array(W) @ [u, v] + np.array(w)[:, None]
                assert np.allclose(evaluate(series, *p), f), (name, seed, W, w)
            assert extra_symmetry(series, name, A) < .8, (name, seed)


def test_extra_symmetry_is_detected():
    square = np.eye(2)
    # One orbit of waves on the axes has mirrors, although only p4 was asked for.
    assert extra_symmetry(symmetrize({(1, 0): 1}, "p4"), "p4", square) > .999
    # Only even frequencies: the true cell is smaller than the nominal one.
    assert extra_symmetry(symmetrize({(2, 0): 1, (4, 2): 1j}, "p4"), "p4", square) > .999


def test_forbidden_wave_cancels():
    assert symmetrize({(0, 1): 1}, "pg") == {}


def test_render_matches_series():
    """The pixels, not just the formula, repeat with the lattice and a quarter turn."""
    series = symmetrize({(1, 0): 1, (2, 1): .7j}, "p4")
    for style in ("wheel", "tiles"):
        img = render(series, np.eye(2) * 50, 200, style).astype(int)
        # Leave out the rim: outlines there depend on neighbours outside the image.
        assert np.abs(img[:, 50:-2] - img[:, :-52])[:, 2:].max() <= 1
        if style == "wheel":       # tile outlines are drawn half a pixel off centre
            assert np.abs(np.rot90(img) - img).max() <= 1


if __name__ == "__main__":
    for test in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        test()
    print("farris OK")
