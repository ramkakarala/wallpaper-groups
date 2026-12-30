"""Checks the group tables against textbook facts that are not used to build them."""
import numpy as np

from wallpaper_groups import GROUPS

# rotation order, has mirrors, has glides whose axis is not a mirror axis,
# all centres of highest order lie on mirrors (None: no rotation or no mirror)
FACTS = {
    "p1": (1, 0, 0, None), "p2": (2, 0, 0, None), "pm": (1, 1, 0, None),
    "pg": (1, 0, 1, None), "cm": (1, 1, 1, None), "pmm": (2, 1, 0, True),
    "pmg": (2, 1, 1, False), "pgg": (2, 0, 1, None), "cmm": (2, 1, 1, False),
    "p4": (4, 0, 0, None), "p4m": (4, 1, 1, True), "p4g": (4, 1, 1, False),
    "p3": (3, 0, 0, None), "p3m1": (3, 1, 1, True), "p31m": (3, 1, 1, False),
    "p6": (6, 0, 0, None), "p6m": (6, 1, 1, True),
}
I = np.eye(2)


def facts(ops):
    """Work out the FACTS entry geometrically, adding neighbouring translations."""
    # The tables list operations up to lattice translations. Neighbouring translations
    # are added because they create further axes and centres inside the cell.
    full = [(np.array(W), np.array(w) + (i, j)) for W, w in ops
            for i in range(-2, 3) for j in range(-2, 3)]
    # Rotation order: the smallest k for which W^k is the identity. det > 0: no reflection.
    n = max(next(k for k in (1, 2, 3, 4, 6)
                 if np.allclose(np.linalg.matrix_power(W, k), I))
            for W, _ in full if np.linalg.det(W) > 0)
    refl = [(W, w) for W, w in full if np.linalg.det(W) < 0]
    # A reflection W has translation part along its axis t = (W + I) w / 2
    # For a true mirror t is zero. Otherwise it is a glide by t.
    mirrors = [(W, w) for W, w in refl if np.allclose((W + I) @ w, 0)]
    glide = False
    for W, w in refl:
        t = (W + I) @ w / 2
        if not np.allclose(t, 0):
            # Removing t leaves the reflection in the same axis; is that a mirror of the group?
            on_mirror = any(np.array_equal(W, V) and np.allclose(w - t, v)
                            for V, v in mirrors)
            glide |= not on_mirror
    on = None
    if n > 1 and mirrors:
        # Rotations of exactly the highest order, and their fixed points c = W c + w.
        rot = [(W, w) for W, w in full if np.linalg.det(W) > 0 and not np.allclose(W, I)
               and np.allclose(np.linalg.matrix_power(W, n), I)
               and all(not np.allclose(np.linalg.matrix_power(W, k), I) for k in range(1, n))]
        cs = [np.linalg.solve(I - W, w) for W, w in rot]
        on = all(any(np.allclose(W @ c + w, c) for W, w in mirrors)
                 for c in cs if (np.abs(c) <= .75).all())
    return n, int(bool(mirrors)), int(glide), on


def test_tables():
    assert len(GROUPS) == 17
    for name, ops in GROUPS.items():
        assert facts(ops) == FACTS[name], (name, facts(ops))


if __name__ == "__main__":
    test_tables()
    print("group tables OK")
