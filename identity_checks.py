"""Exact sample checks for the identities in Theorem 1, Proposition 2 and the level refinement check."""

from fractions import Fraction as F
from itertools import product, combinations


def prefix(y, differences):
    path = [F(0)]
    for e in differences:
        path.append(y * path[-1] + e)
    return path


responses = delivery = refinements = 0
for rho, r in [(F(1, 3), F(2, 3)), (F(79, 100), F(4, 5)), (F(3, 4), F(3, 4))]:
    for history in product((-2, -1, 0, 1, 2), repeat=5):
        a, b = prefix(rho, history), prefix(r, history)
        for j in range(1, len(a)):
            assert b[j] - a[j] == (r - rho) * sum(r ** (j - 1 - i) * a[i] for i in range(1, j))
            responses += 1
    for requests in product((F(0), F(2, 5), F(3, 2)), repeat=5):
        for limits in [(F(81, 100),) * 5, tuple(map(F, [0, 1, 2, 0, 1]))]:
            c = g = cumulative = penalty = F(0)
            for j, (d, b) in enumerate(zip(requests, limits)):
                u = min(c + b, d) * (F(1, 2) if j % 2 == 0 else F(1))
                v = min(g + b, d)
                penalty += c - g
                cumulative += v - u
                c = rho * (c + b - u)
                g = rho * (g + b - v)
                assert c >= g >= 0
                assert rho * cumulative == c - g + (1 - rho) * penalty
                delivery += 1


def lower_upper(levels):
    levels = sorted(levels)
    a = [0] + [C[z] for z in levels] + [1]
    t = [1] + [T[z] for z in levels] + [T[5]]
    lo = sum((a[i + 1] - a[i]) * t[i + 1] for i in range(len(levels) + 1))
    hi = sum((a[i + 1] - a[i]) * t[i] for i in range(len(levels) + 1))
    if levels[-1] == 5:
        assert hi - lo == sum((a[i + 1] - a[i]) * (t[i] - t[i + 1]) for i in range(len(levels)))
    return lo, hi


for C, T in [
    ([F(i * i, 25) for i in range(6)], [F(6 - i, 6) for i in range(6)]),
    ([0, 0, F(1, 4), F(1, 4), F(1, 3), F(9, 10)], [1, 1, F(2, 3), F(1, 3), F(1, 3), F(1, 3)]),
]:
    lists = [l for n in range(1, 6) for l in combinations(range(1, 6), n)]
    for a, b in product(lists, repeat=2):
        union = sorted(set(a + b + (5,)))
        lo, hi = lower_upper(union)
        assert lower_upper(a)[0] <= lo <= hi <= lower_upper(b)[1]
        refinements += 1
print(
    f"Responses {responses}, cumulative deliveries {delivery}, common refinements {refinements}."
)
