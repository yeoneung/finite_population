"""Certify the numerical inequalities in the repeated-request lower bound.

The support and limiting arguments are analytical. This verifies every
target, continuation and separation inequality with 256-bit Arb intervals.
"""
from fractions import Fraction
from flint import arb, ctx, fmpq

if not __debug__:
    raise RuntimeError("Enable assertions.")
ctx.prec=256

def a(s):
    q=Fraction(str(s))
    return arb(fmpq(q.numerator,q.denominator))

def F(l):
    return (1-(-l/8).exp())/l

r=1-a('1.75')*F(a('1.35'))
v,k,e,U=map(a,('.81','.4','.07','1.5'))
chi=k*F(a('.5'))
E=(-a('.5')/8).exp()
z2,z3,z4=map(a,('.0034','.0066','.0096'))
for i,cap in enumerate([z2,z3,z4],1):
    assert chi*e*sum(E**h for h in range(i))<cap
assert v-k*U/2>a('.4492') and v<a('1.1708')
assert v-k*U*F(a('.8'))>a('.738')
assert v-k*U*F(a('1.13'))<a('.741')
assert r*e<a('.056') and e+chi*e<a('.0734')
assert r*(e+z2-a('.073'))<a('.00032')
assert e+z3+(e+z4)/r<a('.1763')
assert a('.0766')+a('.00032')<a('.0771')
assert a('.1763')+a('.00032')<a('.1775')
assert r*(a('1.575')+v-U)+a('.741')<U
assert r*(1+r)*v>a('1.1635')
# Use exact rationals for open intervals with a shared endpoint.
xlist=list(map(Fraction,'0 .1295 .259 .3885 .518 .6475 .7765 .9055 1.0345 1.1635'.split()))
last=None
tests=0
for i,xq in enumerate(xlist):
    x=a(xq)
    d1=(1+r)*v-x/r
    assert 0<d1<U
    radius=Fraction('.0734' if i<6 else '.073')
    if last is not None:
        assert xq-radius>=last
    last=xq+Fraction('.056')
    if i<6:
        assert x+v<U
        tests+=1
        continue
    assert r*(x+a('.738')-U)>0
    # d2 = U - offset/r independently of the deterministic B in the proof.
    prev=None
    for j in range(10):
        offset=a('.0771')*min(j,4)+a('.1775')*max(j-4,0)
        assert offset<r*U
        y_upper=r*(x+v-U)+offset
        assert y_upper<a('.69' if j<=4 else '1.575')
        if j:
            assert offset-a('.0766' if j<=4 else '.1763')>prev
        prev=offset+a('.00032')
        tests+=1
assert tests==46
print("All 46 tests certified: 10 disjoint ranges at update 2,")
print("or 10 disjoint ranges at update 3. At least four bits are necessary.")
