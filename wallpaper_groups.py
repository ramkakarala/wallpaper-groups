"""The 17 wallpaper groups as integer matrices plus fractional translations.

Every operation is written in the basis of a *primitive* lattice cell, so
u -> W u + w with W in GL(2, Z).  In this form a group does not depend on the
actual shape of the cell, only on which integer matrices it contains.

Terms used here
  cell        parallelogram that tiles the plane by translation; "primitive"
              means the smallest one possible
  operation   (W, w): apply the matrix W, then shift by w
  group       all operations that map the pattern onto itself
Two operations whose shifts differ by whole periods are the same operation as far
as the pattern is concerned, so every w is kept in the range [0, 1).
"""
from itertools import product

import numpy as np

# --- Point operations -------------------------------------------------------
# Each matrix is given as rows and acts on column vectors of cell coordinates:
# (x, y) means the point x*a + y*b, where a and b are the primitive translations.
# Its COLUMNS are therefore the images of a and b. For example _R4 has columns
# (0, 1) and (-1, 0): a -> b and b -> -a, a quarter turn if the cell is square.
# Whether a matrix really is a rotation or mirror depends on the cell's shape;
# the classifier checks that separately (SymmetryScorer.distortion).
# Tuples, not arrays, so that operations can be hashed and stored in sets.
_I = ((1, 0), (0, 1))
_R2 = ((-1, 0), (0, -1))
_R4 = ((0, -1), (1, 0))
_R3 = ((0, -1), (1, -1))      # hexagonal basis, 120 degrees between a and b
# _R6 applied twice gives _R3; applied three times it gives _R2.
_R6 = ((1, -1), (1, 0))
# Mirror that reverses a and keeps b: needs a perpendicular to b (rectangular cell).
_MX = ((-1, 0), (0, 1))
_SWAP = ((0, 1), (1, 0))      # mirror along a+b (rhombic or hexagonal cell)
_NSWAP = ((0, -1), (-1, 0))   # mirror perpendicular to a+b

# --- Generators -------------------------------------------------------------
# A few operations (W, w) per group, enough to produce all the others by
# composition. w is in fractions of the cell; .5 means a shift by half a period.
#
# How the shift distinguishes mirrors from glides, for W = _MX (axis along b):
#   w = (0, 0)    mirror
#   w = (0, .5)   glide: the shift runs ALONG the axis and cannot be removed
#   w = (.5, 0)   still a mirror, but its axis is moved off the origin
#   w = (.5, .5)  a glide whose axis is also moved off the origin
# In pmg, pgg and p4g the origin sits on a rotation centre, and the mirror or
# glide axes do not pass through it; that is where their .5 entries come from.
#
# For the rhombic groups (cm, cmm) the primitive cell is used, not the usual
# centred rectangle. Mirroring then simply swaps the two equal sides (_SWAP),
# and the glides these groups contain follow from the lattice translations.
#
# p3m1 and p31m differ only in mirror direction. In p31m mirrors run along the
# shortest translations; in p3m1 they are perpendicular to them, and then every
# three-fold centre lies on a mirror.
_GENERATORS = {
    "p1": [],
    "p2": [(_R2, (0, 0))],
    "pm": [(_MX, (0, 0))],
    "pg": [(_MX, (0, .5))],
    "cm": [(_SWAP, (0, 0))],
    "pmm": [(_R2, (0, 0)), (_MX, (0, 0))],
    "pmg": [(_R2, (0, 0)), (_MX, (.5, 0))],
    "pgg": [(_R2, (0, 0)), (_MX, (.5, .5))],
    "cmm": [(_R2, (0, 0)), (_SWAP, (0, 0))],
    "p4": [(_R4, (0, 0))],
    "p4m": [(_R4, (0, 0)), (_MX, (0, 0))],
    "p4g": [(_R4, (0, 0)), (_MX, (.5, .5))],
    "p3": [(_R3, (0, 0))],
    "p3m1": [(_R3, (0, 0)), (_NSWAP, (0, 0))],
    "p31m": [(_R3, (0, 0)), (_SWAP, (0, 0))],
    "p6": [(_R6, (0, 0))],
    "p6m": [(_R6, (0, 0)), (_SWAP, (0, 0))],
}

# Cell shape each group needs. Used only by synthetic.py to draw test patterns;
# the classifier derives the constraint from the matrices themselves.
LATTICE = {
    "p1": "oblique", "p2": "oblique", "pm": "rect", "pg": "rect",
    "pmm": "rect", "pmg": "rect", "pgg": "rect", "cm": "rhombic",
    "cmm": "rhombic", "p4": "square", "p4m": "square", "p4g": "square",
    "p3": "hex", "p3m1": "hex", "p31m": "hex", "p6": "hex", "p6m": "hex",
}


def _key(W, w):
    """Canonical, hashable form of an operation, with w reduced to [0, 1).

    The second "% 1" matters: a value such as 0.9999999 rounds to 1.0, which is
    the same shift as 0.0 and must compare equal to it.
    """
    W = tuple(tuple(int(v) for v in row) for row in W)
    return W, tuple(float(v) for v in np.round(np.asarray(w, float) % 1, 6) % 1)


def _closure(generators):
    """Build the full group: compose operations until nothing new appears.

    Applying (B, b) first and (A, a) second gives
        u -> A (B u + b) + a = (A B) u + (A b + a),
    which is the pair formed below. The loop ends because shifts are taken modulo
    1, leaving a finite number of operations (at most 12).
    """
    ops = {_key(_I, (0, 0))} | {_key(*g) for g in generators}
    while True:
        new = {_key(np.dot(A, B), np.dot(A, b) + a)
               for (A, a), (B, b) in product(ops, ops)}
        if new <= ops:
            return sorted(ops)
        ops |= new


# --- Public tables ----------------------------------------------------------
# GROUPS[name]: every operation (W, w) of the group, up to lattice translations.
# ORDER[name]:  how many there are, from 1 (p1) to 12 (p6m). The classifier
#               prefers the largest group that fits the image.
GROUPS = {name: _closure(gens) for name, gens in _GENERATORS.items()}
ORDER = {name: len(ops) for name, ops in GROUPS.items()}

# --- Choices of basis -------------------------------------------------------
# The same lattice can be described by many pairs (a, b). Integer matrices with
# determinant +1 or -1 convert between them. Entries -1, 0, 1 are enough because
# the classifier always measures a reduced (shortest) basis, which is at most a
# small step away from the basis assumed by the tables above.
_UNIMODULAR = [np.array(m).reshape(2, 2) for m in product((-1, 0, 1), repeat=4)
               if abs(m[0] * m[3] - m[1] * m[2]) == 1]


def _all_settings(ops):
    """The same group expressed in every nearby choice of primitive basis.

    If new coordinates are v = P u, then u -> W u + w becomes
        v -> (P W P^-1) v + P w.
    Many P give an identical set of operations. Using the sorted set as a
    dictionary key removes those duplicates while keeping a stable order.
    """
    out = {}
    for P in _UNIMODULAR:
        Pinv = np.round(np.linalg.inv(P)).astype(int)
        s = tuple(sorted(_key(P @ np.array(W) @ Pinv, P @ np.array(w))
                         for W, w in ops))
        out[s] = None
    return list(out)


# SETTINGS[name]: all distinct versions of a group. For example pm has one version
# with its mirror along a and another along b; the image decides which one fits.
SETTINGS = {name: _all_settings(ops) for name, ops in GROUPS.items()}
