"""Cells and floating-point selection in Section 6.

Q and P store integer hundredths of q and L. DEN, i, j identify a square
of side 1/DEN. Only the selected designs are used to certify feasibility.
"""

from fractions import Fraction as F
from functools import lru_cache
import itertools
import math
import numpy as np
from scipy.special import ndtr, gammaln

N, m, K = 8192, 2048, 2**23
NOISE = [(511436, 25076), (514251, 209030)]  # upper corners, in millionths
CAP = [1210, 810]  # v in thousandths
Q = np.arange(20, 61) / 100
L = np.arange(135, 226, 5) / 100
MSTAR = 0.9
SS = 0.15
DRIFT_ALLOWANCE = 0.01 + 0.0008 + 0.15 * SS + 0.05
SPLITS = [
    {10: {(3, 0), (3, 1), (4, 0)}, 20: {(7, 0), (7, 1), (8, 0)}},
    {
        10: {(2, 1), (2, 2), (3, 0), (3, 1), (4, 0), (4, 1), (5, 0)},
        20: {(6, 0), (6, 1), (7, 0), (7, 1), (8, 0)},
        40: {(13, 0), (13, 1), (14, 0)},
        80: {(26, 0)},
    },
]


def pts(g, i, j, den):
    x0, x1 = F(i, den), F(i + 1, den)
    y0, y1 = F(j, den), F(j + 1, den)
    low, up, coef = F([36, 33][g], 100), F(4, 5), F(3, 5)
    v = set(itertools.product((x0, x1), (y0, y1)))
    for b in (low, up):
        for x in (x0, x1):
            v.add((x, (b - x) / coef))
        for y in (y0, y1):
            v.add((b - coef * y, y))
    return tuple(
        sorted(
            (x, y)
            for x, y in v
            if x0 <= x <= x1 and y0 <= y <= y1 and low <= x + coef * y <= up
        )
    )


def cells(g):
    """Intersect the prescribed dyadic subdivision with the closed strip."""

    def visit(i, j, n):
        vertices = pts(g, i, j, n)
        if len(vertices) < 3:
            return
        if (i, j) in SPLITS[g].get(n, set()):
            for a, b in itertools.product((0, 1), repeat=2):
                yield from visit(2 * i + a, 2 * j + b, 2 * n)
        else:
            yield (n, i, j), vertices

    for i, j in itertools.product(range(8), repeat=2):
        yield from visit(i, j, 10)


def F0(a, t=1):
    return -np.expm1(-a * t) / a


def chord(x, y, s):
    return ndtr(-y / np.sqrt(s)) + np.exp(2 * x * (x - y) / s) * ndtr((y - 2 * x) / np.sqrt(s))


@lru_cache(None)
def vertex(x, y):
    a = float(x)
    b = float(y)

    def h(w):
        return Q * w - a * np.tanh(w) - b * np.tanh(w) ** 3

    cand = [np.zeros(len(Q))]
    if b == 0:
        cand.append(np.arctanh(np.sqrt(np.maximum(0.0, 1 - Q / a))))
    else:
        disc = (3 * b - a) ** 2 + 12 * b * (a - Q)
        for p in (1, -1):
            u = (3 * b - a + p * np.sqrt(np.maximum(0, disc))) / (6 * b)
            cand.append(np.arctanh(np.sqrt(np.where((disc >= 0) & (u > 0) & (u < 1), u, 0))))
    B = h(L[:, None]).T
    C = abs(h(MSTAR))
    for z in cand:
        B = np.maximum(B, -h(z)[:, None])
        B = np.maximum(B, np.where(z[:, None] <= L, h(z)[:, None], 0))
        C = np.maximum(C, np.where(z <= MSTAR, abs(h(z)), 0))
    cur = max(
        [0.0]
        + [
            abs((6 * b - 2 * a) * t + (2 * a - 18 * b) * t**3 + 12 * b * t**5)
            for r in np.roots([60 * b, 6 * a - 54 * b, 6 * b - 2 * a])
            if abs(r.imag) < 1.0e-12 and 0 < r.real < 1
            for t in [np.sqrt(r.real)]
        ]
    )
    return B, C[:, None], cur


def screen_pairs(g):
    """One bisection per (q,L), reused in every cell of the same group."""
    s, c = [v / 10**6 for v in NOISE[g]]
    eps = 0.0018
    a = 0.8 + Q[:, None, None]
    d = a + 0.4
    r = 1 - d * F0(a, 0.125)
    R = (1 - r**8) / d
    var = s * s / N + c * c
    zh = 2.22 / (40 * s**2 / N)
    As = 2.22 * zh - 2 * (s**2 / N) * zh**2
    cs = s**2 * (1 - 1 / N) + 0.05**2 / 0.18
    xs = [0, 0.15, max(0, min(0.15, zh * cs / As - 1 / zh))]
    spread = math.exp(-0.15 * zh) + max(
        max(zh * cs - As * x, 0) * math.exp(zh * (x - 0.15)) for x in xs
    )
    z = np.arange(700, 801)[None, None, :] / 1000
    x = (L[None, :, None] - z) / s - 0.01
    p = ndtr((eps - (1 - z) / s) / np.sqrt(F0(2 * d)) - 0.07) + np.exp(
        -((eps - 0.00002) ** 2) * K / 2 / np.exp(2 * d / K)
    )
    u = np.exp(d / 2)
    p = (
        p
        + chord(x, x * u, F0(-2 * d, 0.5))
        + chord(x * (1 + u**3) / (u + u**2), x * u**2, F0(-2 * d))
    )
    p = np.minimum(p, 0.25)
    prob = K * np.exp(m * np.log(4 * p) + (N - m) * np.log(4 * (1 - p) / 3))
    ratio = p / (1 - p) * (N - m) / (m + 1)
    mode = np.exp(
        gammaln(N + 1)
        - gammaln(m + 1)
        - gammaln(N - m + 1)
        + m * np.log(0.25)
        + (N - m) * np.log(0.75)
    )
    C = np.minimum(
        prob * np.minimum(1, mode / (1 - ratio)) / (0.5 * ndtr(-0.07 * np.sqrt(N))), 1
    )
    assert np.all(np.diff(C, axis=-1) >= -1.0e-12)
    S = var * F0(2 * a, 0.125) * (r**-16 - 1) / (1 - r**2)
    f = (r**-8 - 1) / (r**-16 - 1)

    def risk(w):
        y = z - w * R
        begin = np.where(z >= w / d, z, np.maximum(y, 0.0))
        end = y * r**-8
        mid = np.where(z >= w / d, w / d + (z - w / d) * r**-4, y * r**-4)
        inter = (mid - f * end) / (1 - f)
        whole = np.minimum(
            chord(begin, end, S), chord(begin, mid, S * f) + chord(inter, end, S)
        )
        hit = np.where(y <= 0, 1.0, whole)
        return C[:, :, 0] + (np.diff(C, axis=2, append=1) * hit).sum(axis=2)

    lo = np.full((len(Q), len(L), 1), 0.5)
    hi = lo * 3.6
    for _ in range(20):
        w = (lo + hi) / 2
        yes = risk(w)[:, :, None] < 0.0499
        lo = np.where(yes, w, lo)
        hi = np.where(yes, hi, w)
    return lo[:, :, 0], spread, var


def choice(data, V):
    w, sp, var = data
    B, C, H = zip(*(vertex(*p) for p in V))
    B = np.maximum.reduce(B)
    M = np.maximum.reduce(C) + SS / 2 * max(H)
    a = 0.8 + Q[:, None]
    d = a + 0.4
    r = 1 - d * F0(a, 0.125)
    R = (1 - r**8) / d
    delta = np.maximum(1 - r**8 * np.exp(d), np.expm1(0.05))
    D = B + DRIFT_ALLOWANCE + delta * (M + 0.05)
    fixed = sp + chord(
        0.9, (0.9 - (M + 0.06) / a) * np.exp(a) + (M + 0.06) / a, var * F0(-2 * a)
    )
    valid = (
        (r > 0)
        & (M + 0.06 <= 0.9 * a)
        & (3 * 0.4 * np.exp(a / 8) <= d)
        & (fixed < 0.0001)
        & ((M + DRIFT_ALLOWANCE - D) * R <= 0.1)
    )
    cap = np.where(valid, w - D, -1)
    i, j = np.unravel_index(np.argmax(cap), cap.shape)
    assert valid[i, j]
    return round(100 * Q[i]), round(100 * L[j])
