"""Independent checks for the uniform seven-bit upper bound.

Run python -B check_history.py with python-flint 0.9.0. The bounds use
256-bit Arb intervals. The controller implementation and boundary tests
use ordinary floats and are separate from the interval calculations.
"""
from fractions import Fraction
from math import expm1
from bisect import bisect_left, bisect_right
from flint import arb, ctx, fmpq

if not __debug__:
    raise RuntimeError("Enable assertions.")


def exact(value):
    x = Fraction(value)
    return arb(fmpq(x.numerator, x.denominator))


def check_bounds():
    ctx.prec = 256
    v, U, bp = map(exact, ('0.81', '1.5', '1.1708'))
    af, k, a, dt = map(exact, ('0.5', '0.4', '1.35', '1/8'))
    r = 1 - (a + k) * (1 - (-a * dt).exp()) / a
    assert exact('0.79871') < r < exact('0.79872')
    print('retention', r)
    limit = exact('0.07')
    E = (-af * dt).exp()
    K = k * (1 - E)/af
    assert K < exact('0.049') and r < exact('0.8') and E < 1
    assert K*sum(E**i/r**(i + 1) for i in range(7)) < exact('0.729')
    m, s = arb(0), arb(0)
    errors = []
    for i in range(1, 7):
        m = r * (m + (v + k * exact('.002') if i == 1 else bp))
        if i <= 5:
            s = r * s + m
            errors.append(s)
            print('update', i, 'range', float(m), 'scaled error', float(s))
    assert K*sum(errors) < exact('0.934')
    assert errors[-1] < exact('7.443')
    assert exact('3.3461') < m < exact('3.3462')
    low, high = r * s + 2 * U, r * s + 2 * (m - U)
    assert low < exact('8.945') and high < exact('9.637')
    g, h = 4*r*U/3, 4*(1-r)*U
    assert h < g
    assert 4*Fraction('1.5')/3 == 2  # exact g/r
    assert r * low + g < exact('8.742')
    assert r * high + h < exact('8.906')
    assert r * high + 2 * K < exact('7.796')
    assert E + 5 * K + 5*r + g < exact('6.85')
    assert exact('8.945')/128 < exact('0.06989') < limit
    print('low and high bounds at update 6', low, high)
    print('final bounds', r*low+g, r*high+h, r*high+2*K, E+5*K+5*r+g)
    print('guaranteed absolute error', low/128)

# Seven-bit design. Each call receives only the sample number, one integer
# in {0,...,127}, the current nominal limit and the current request.
R = 1 - (1.35 + .4) * (-expm1(-1.35/8)) / 1.35
U, BP = 1.5, 1.1708


def grids():
    levels = [(0.,)]
    cap = .8108
    for j in range(1, 7):
        cap = R*cap
        if j < 6:
            levels.append(tuple(cap*i/128 for i in range(128)))
        else:
            levels.append(tuple(U*i/64 for i in range(64)) +
                          tuple(U+(cap-U)*i/64 for i in range(64)))
        cap += BP
    levels.append(tuple(R*U*i/96 for i in range(96)) +
                  tuple(R*U+(1-R)*U*i/32 for i in range(32)))
    return levels


GRIDS = grids()


def govern(j, index, b, request):
    p = b + GRIDS[j][index]
    d = min(max(0., request), U)
    u = min(d, max(0., p))
    if j == 7:
        return u, 0
    z = R * max(0., p-u)
    nxt = GRIDS[j+1]
    if j == 6 and index >= 64 and b >= 0 and z < R*U:
        idx = bisect_left(nxt, z)
        # q <= r U <= r p. The clamp protects only against roundoff.
        return min(d, max(0., p-nxt[idx]/R)), idx
    return u, bisect_right(nxt, z)-1


def check_edges():
    assert all(len(g) == len(set(g)) == 128 for g in GRIDS[1:])
    assert all(sorted(g) == list(g) and g[0] == 0 for g in GRIDS)
    steps, marked = 0, 0
    for j, grid in enumerate(GRIDS):
        for idx, c in enumerate(grid):
            for b in [-1., 0., .0001, .4492, .45, .81, BP, 2.4]:
                p = b+c
                ds = [-1., 0., .0005, .4, 1., 1.4, U, 2.]
                if j == 6:
                    for y in GRIDS[7]:
                        ds.extend([p-y/R+eps for eps in [-1e-10, 0., 1e-10]])
                for request in ds:
                    steps += 1
                    u, following = govern(j, idx, b, request)
                    assert 0 <= following < 128
                    assert 0 <= u <= min(max(0., request), U, max(0., p))
                    if j == 7:
                        continue
                    q = GRIDS[j+1][following]
                    assert q <= R*max(0., p-u)+2e-15
                    if j == 6 and idx >= 64 and b >= 0:
                        d = min(max(0., request), U)
                        z = R * (p-d)
                        if z < R*U:
                            marked += 1
                            assert -2e-15 <= d-u <= 2/128 + 2e-15
                            assert abs(R*(p-u)-q) < 2e-15
                        else:
                            assert min(z,U)-q <= 4*(1-R)*U/128+2e-15
    print('Boundary cases', steps, 'including', marked, 'upward selections')


if __name__ == '__main__':
    check_bounds()
    check_edges()
    print('All uniform seven-bit upper bound checks passed.')
