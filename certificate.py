"""Reproduce the risk calculations of Section 6.2 and extra design checks.

Run without Python's optimization flag. Assertions check interval decisions.
All inputs are specified in the manuscript. No reference table is read.
"""

from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv
import json
import math

if not __debug__:
    raise RuntimeError("Run without -O or -OO so the interval checks are active.")

from flint import arb, ctx
from design import CAP, cells, choice, screen_pairs
from enclosure import A, M, ch, k, f, bounds, Ref, lo, hi, line

HERE = Path(__file__).resolve().parent
GRID = [A(F(j, 1000)) for j in range(700, 801)]


@lru_cache(None)
def kernels(g, Q, P):
    r = Ref(g, Q, P)
    return r, [r.count(z) for z in GRID]


def certify(g, idx, vertices, Q, P):
    """Recompute a selected pair with exact vertices and 192-bit balls."""
    r, C = kernels(g, Q, P)
    B, BM = bounds(vertices, Q, P)
    D = B + ch + r.delta * (BM + A(".05"))
    dm = BM + A(".06")
    assert (BM + ch - D) * r.R < M - A(".8") and dm < r.a * M
    assert r.factor > A(".585")
    fixed = r.spread + line(M, (M - dm / r.a) * r.a.exp() + dm / r.a, r.var * f(-2 * r.a))
    assert fixed < A(".0001")
    v = A(F(CAP[g], 1000))
    assert v > k * (M + A(".002"))
    T = [r.mean(z, v + D) for z in GRID]
    upper = (
        fixed + C[0] + sum((u - l) * t for u, l, t in zip(C[1:] + [arb(1)], C, T, strict=True))
    )
    single = arb(1)
    for c, t in zip(C, T, strict=True):
        single = single.min(c + (1 - c) * t)
    single += fixed
    assert upper < A(".05") and hi(upper) - lo(upper) < 1.0e-13
    n, i, j = idx
    return dict(
        group="AB"[g],
        n=n,
        i=i,
        j=j,
        q=Q / 100,
        L=P / 100,
        D_ub=hi(D),
        r_lb=lo(r.r),
        factor_lb=lo(r.factor),
        fixed_ub=hi(fixed),
        risk_lb=lo(upper),
        risk_ub=hi(upper),
        one_level_lb=lo(single),
        one_level_ub=hi(single),
    )


def exclude(g, vertices, Q, P):
    """For the intercept screen, relax the domain and keep only lower-sum terms."""
    r = Ref(g, Q, P)
    B, BM = bounds(vertices, Q, P)
    w = A(F(CAP[g] + 3, 1000)) + B + ch + r.delta * (BM + A(".05"))
    for den in (100, 1000):
        last = arb(0)
        loss = arb(0)
        for i in range(7 * den // 10, 9 * den // 10 + 1):
            z = A(F(i, den))
            c = r.count(z)
            loss += (c - last) * r.mean(z, w)
            if loss > A(".05"):
                return dict(
                    group="AB"[g],
                    q=Q / 100,
                    L=P / 100,
                    v=(CAP[g] + 3) / 1000,
                    step=1 / den,
                    stop=i / den,
                    lower=lo(loss),
                )
            if c.is_exact() and c == 1:
                break
            last = c
    raise ArithmeticError((g, Q, P, loss))


def auxiliary_single_step(r_min):
    v, rho = A(".810"), A(".79")
    excess = rho * v
    gap = excess / (1 + r_min)
    assert gap > A(".35575") and gap < A(".35576")
    entries = [
        ("Pointwise", v, v, excess),
        ("Minimax current-state", v - gap, v + excess - gap, gap),
        ("Full recursion", v, v + excess, arb(0)),
    ]
    # This extra single-step calculation uses an upper bound on the standard deviation of the mean.
    noise = Ref(1, 55, 170)
    sd = (noise.var * f(A("1.6"), A(".125"))).sqrt()
    assert sd < A(".07039")
    normal = lambda x: (x / arb(2).sqrt()).erfc() / 2
    response = f(A(".8"), A(".125"))
    assert A("-.0419") - A(".7") * response > A("-.12525")
    assert A("1.92") + A(".85") * response < A("2.025")
    assert 1 - normal(A(".0419") / sd) - normal(A("1.92") / sd) > A(".72")
    assert normal(A("1.92") / sd) < A("1e-12")
    assert A(".28") * response < A(".0501")
    trunc = A(".4") * sd / (2 * arb.pi()).sqrt()
    assert trunc < A(".01124")
    lower = (excess - A(".01124") - (A("1.5") + excess) * A("1e-12")) / 2
    assert lower > A(".3143")
    return dict(
        shortfall=[lo(gap), hi(gap)],
        gain_lower=lo(lower),
        rows=[[name] + [format(float(x), ".4f") for x in values] for name, *values in entries],
    )


def write_csv(filename, rows):
    with (HERE / filename).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Historical JSON field names are retained for file compatibility.
    summary = {"precision_bits": ctx.prec, "table2": []}
    selected = []
    rejected = []
    for g in range(2):
        design = screen_pairs(g)
        region = dict(cells(g))
        results = [certify(g, idx, v, *choice(design, v)) for idx, v in region.items()]
        assert len(results) == [61, 93][g] and max(x["q"] for x in results) == 0.55
        worst = max(results, key=lambda x: x["risk_ub"])
        idx = tuple(worst[s] for s in ("n", "i", "j"))
        low = [exclude(g, region[idx], Q, P) for Q in range(20, 61) for P in range(135, 226, 5)]
        assert len(low) == 779 and min(x["lower"] for x in low) > 0.05
        assert max(x["one_level_lb"] for x in results) > 0.05
        percent = lambda x: math.ceil(1_000_000 * x) / 10_000
        single = max(x["one_level_ub"] for x in results)
        row = dict(
            group="AB"[g],
            cells=len(results),
            v=CAP[g] / 1000,
            rho=0.79,
            worst_cell=idx,
            pair=[worst["q"], worst["L"]],
            risk_upper=worst["risk_ub"],
            all_levels_percent=percent(worst["risk_ub"]),
            one_level_percent=percent(single),
            single_level_upper=single,
            excluded=(CAP[g] + 3) / 1000,
            pairs=len(low),
            fine_pairs=sum(x["step"] == 0.001 for x in low),
            min_lower=min(x["lower"] for x in low),
        )
        print(row, flush=True)
        summary["table2"].append(row)
        selected.extend(results)
        rejected.extend(low)
    summary["table3"] = auxiliary_single_step(Ref(1, 55, 170).r)
    print(summary["table3"])
    write_csv("certified_cells.csv", selected)
    write_csv("excluded_pairs.csv", rejected)
    (HERE / "certificate.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode("utf8")
    )


if __name__ == "__main__":
    main()
