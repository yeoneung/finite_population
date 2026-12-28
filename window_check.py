"""Exact-arithmetic checks on auxiliary deterministic one-message recursions.

This checks algebra and clipping on a finite grid. Equivalence of path laws
and the positive-probability assumption are analytical parts of the argument.
"""

from fractions import Fraction as F
from itertools import product

v, U = F(81, 100), F(3, 2)
cases = active = saturated = minimax = 0
for r in [F(1, 4), F(1, 2), F(79, 100), F(4, 5), F(97, 100)]:
    for n in range(1, 8):
        u = r**n
        x_star = u * v / (1 + u)
        assert u * v / 2 <= x_star < u * v
        assert x_star == u * (v - x_star)
        for x in [v * i / 1000 for i in range(1001)] + [x_star]:
            assert max(x, u * (v - x)) >= x_star
            minimax += 1
        for limits in product([F(0), F(1, 4), v], repeat=n):
            cases += 1
            B = sum(r ** (n - i - 1) * b for i, b in enumerate(limits))
            full, idle = x_star, v
            for b in limits:
                full = b + r * full
                idle = b + r * idle
            assert idle == B + u * v and full == B + u * x_star
            competitor = min(U, full)
            projection = min(U, idle)
            assert 0 <= competitor <= projection <= U
            assert projection - competitor <= x_star
            if idle <= U:
                assert projection - competitor == x_star
                active += 1
            else:
                saturated += 1
            for cell in [r, (1 + r) / 2]:
                for start in [v - x_star, 0]:
                    s = v - start
                    for b in limits:
                        s = b + cell * s
                    assert s >= competitor
print(
    f"{cases} nonnegative observation sequences, {active} unsaturated, "
    f"{saturated} saturated, {minimax} candidates for the immediate shortfall."
)
