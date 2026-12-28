"""Directed bounds for the nonlinear design. All interval primitives use Arb."""

from fractions import Fraction as F
import math
from flint import arb, fmpq, ctx
from design import NOISE, N, m, K

ctx.prec = 192


def A(x):
    """Convert rationals or decimal strings without binary float parsing."""
    q = F(x)
    return arb(fmpq(q.numerator, q.denominator))


def hi(x):
    return math.nextafter(float(x.upper()), math.inf)


def lo(x):
    return math.nextafter(float(x.lower()), -math.inf)


def tail(x):
    return (x / arb(2).sqrt()).erfc() / 2


def f(a, t=1):
    return (1 - (-a * t).exp()) / a


def line(x, y, t):
    assert x > 0 and y >= x and t > 0
    return (
        tail(y / t.sqrt()) + (-2 * x * (y - x) / t).exp() * tail((2 * x - y) / t.sqrt())
    ).min(1)


def roots(a, b, c):
    if c == 0:
        if a and 0 < -b / a < 1:
            yield A(-b / a)
    elif a == 0:
        if b and 0 < -c / b < 1:
            yield A(-c / b)
    else:
        dis = b * b - 4 * a * c
        if dis < 0:
            return
        for sign in (-1, 1):
            x = (-A(b) + sign * A(dis).sqrt()) / (2 * A(a))
            if x > 0 and x < 1:
                yield x
            else:
                assert x < 0 or x > 1


def bounds(V, Q, P):
    """Enclose the one-sided and averaged drift residuals from Appendix C.2."""
    L = A(F(P, 100))
    q = F(Q, 100)
    M = A(".9")
    B = H = C = arb(0)
    for x, y in V:

        def h(z):
            return A(q) * z - A(x) * z.tanh() - A(y) * z.tanh() ** 3

        B = B.max(h(L))
        C = C.max(abs(h(M)))
        for u in roots(-3 * y, 3 * y - x, x - q):
            z = u.sqrt().atanh()
            B = B.max(h(-z))
            if z < L:
                B = B.max(h(z))
            else:
                assert z > L
            if z < M:
                C = C.max(abs(h(z)))
            else:
                assert z > M
        for u in roots(60 * y, 6 * x - 54 * y, 6 * y - 2 * x):
            t = u.sqrt()
            H = H.max(abs(A(6 * y - 2 * x) * t + A(2 * x - 18 * y) * t**3 + A(12 * y) * t**5))
    return B, C + A(".075") * H


k = A(".4")
Delta = A("1/8")
eps = A(".0018")
eta = A(".00002")
rho = A(".79")
S = A(".15")
M = A(".9")
ch = A(".0833")
th = A(".25")
assert abs(ch - (A(".15") * S + A(".01") + k * A(".002") + A(".05"))) < A("1e-50")
bin_coeff = A(math.comb(N, m)) * th**m * (1 - th) ** (N - m)
shift = A(".07")
penalty = tail(shift * arb(N).sqrt()) / 2


class Ref:
    """Group-specific kernels and noise bounds for a fixed (q, L)."""

    def __init__(self, g, Q, P):
        s, c = [A(F(y, 10**6)) for y in NOISE[g]]
        self.s = s
        self.var = s * s / N + c * c
        self.L = A(F(P, 100))
        a = self.a = A(F(Q + 80, 100))
        d = self.d = a + k
        r = self.r = 1 - d * f(a, Delta)
        assert r > rho and d > 3 * k * (a * Delta).exp()
        self.R = (1 - r**8) / d
        self.delta = (1 - r**8 * d.exp()).max((k * Delta).exp() - 1)
        self.sd = f(2 * d).sqrt()
        self.S = self.var * f(2 * a, Delta) * (r**-16 - 1) / (1 - r * r)
        self.fr = (r**-8 - 1) / (r**-16 - 1)
        self.HT = f(-2 * d)
        self.HH = f(-2 * d, A(".5"))
        self.u = (d / 2).exp()
        scale = (2 * d / K).exp() / K
        self.err = (-((eps - eta) ** 2) / (2 * scale)).exp()
        x = A(".01") * arb(N).sqrt()
        survive = 1 - line(x, x * d.exp(), self.HT)
        inc = 1 - 2 * tail(eta * (arb(N) / scale).sqrt())
        self.factor = survive * inc
        assert self.factor > A(".5")
        ds = A("2.22")
        cs = s * s * (1 - arb(1) / N) + A("1/400") / A(".18")
        z = ds * N / (40 * s * s)
        As = ds * z - 2 * s * s * z * z / N
        assert As > 0

        def drift(u):
            return (z * cs - As * u).max(0) * (z * (u - S)).exp()

        u = (z * cs / As - 1 / z).min(S).max(0)
        self.spread = (-z * S).exp() + drift(arb(0)).max(drift(S)).max(drift(u))

    def count(self, z):
        """Private excursions and binomial prefactor in Appendix B.2."""
        s = self.s
        x = (self.L - z) / s - A(".01")
        u = self.u
        assert (1 - z) / s > eps and x > 0
        p = tail(((1 - z) / s - eps) / self.sd + shift) + self.err
        p += line(x, x * u, self.HH) + line(x * (1 + u**3) / (u + u * u), x * u * u, self.HT)
        if p >= th:
            return arb(1)
        assert p < th
        ratio = (N - m) * p / ((m + 1) * (1 - p))
        pr = K * (p / th) ** m * ((1 - p) / (1 - th)) ** (N - m)
        return (pr * (bin_coeff / (1 - ratio)).min(1) / penalty).min(1)

    def mean(self, z, w):
        if z < w * self.R:
            return arb(1)
        assert z > w * self.R
        g = z - w * self.R
        if z > w / self.d:
            begin = z
            mid = w / self.d + (z - w / self.d) * self.r**-4
        else:
            assert z < w / self.d
            begin = g
            mid = g * self.r**-4
        end = g * self.r**-8
        t = line(begin, end, self.S)

        inter = (mid - self.fr * end) / (1 - self.fr)
        return t.min(line(begin, mid, self.S * self.fr) + line(inter, end, self.S))
