"""Verify a time-only cap under constraint (1) of the Kweon-Kim paper.

Use Python 3.11+ with python-flint 0.9.0. Run 'python check_caps.py'.
No files, paths, external data or network access are needed. The inputs below
are the group B square indices and designs from certified_cells.csv. All
bounds are recomputed rather than taken from that table.

The check uses Lemmas 7 and 8's residual and counting estimates, applied to
positive open-loop kernels, and one Brownian chord. It does not apply
Theorem 10 to a controller outside that theorem's hypotheses. See Section 7.6.
"""
from fractions import Fraction as F
from itertools import product
from flint import arb, ctx, fmpq

if not __debug__:
    raise ValueError("Use normal Python mode so all inequalities are checked.")
ctx.prec = 256

# (n,i,j,100*q,100*L). The square is [i,i+1] x [j,j+1] divided by n.
DESIGNS = [
    (10,0,3,24,200), (10,0,4,27,185), (10,0,5,30,185),
    (10,0,6,34,185), (10,0,7,38,195), (10,1,2,24,175),
    (10,1,3,27,175), (10,1,4,30,180), (10,1,5,35,175),
    (10,1,6,40,175), (10,1,7,45,175), (10,2,0,21,185),
    (20,4,2,22,175), (20,4,3,23,175), (20,5,2,23,175),
    (20,5,3,24,185), (20,4,4,24,180), (20,4,5,26,180),
    (20,5,4,27,175), (20,5,5,29,180), (10,2,3,31,180),
    (10,2,4,36,175), (10,2,5,41,175), (10,2,6,46,175),
    (10,2,7,51,170), (40,12,0,21,175), (40,12,1,21,180),
    (160,52,0,21,175), (160,52,1,21,175), (160,53,0,21,175),
    (160,53,1,21,180), (80,26,1,21,180), (80,27,0,21,185),
    (80,27,1,22,180), (80,26,2,22,175), (80,26,3,22,185),
    (80,27,2,23,175), (80,27,3,23,180), (40,12,2,22,175),
    (40,12,3,23,180), (40,13,2,23,185), (40,13,3,24,185),
    (80,28,0,22,180), (80,28,1,23,175), (80,29,0,23,180),
    (80,29,1,24,175), (40,14,1,24,175), (40,15,0,24,180),
    (40,15,1,26,170), (40,14,2,25,180), (40,14,3,26,180),
    (40,15,2,27,175), (40,15,3,28,175), (20,6,2,25,180),
    (20,6,3,28,175), (20,7,2,28,180), (20,7,3,31,175),
    (10,3,2,32,180), (10,3,3,37,175), (10,3,4,42,175),
    (10,3,5,47,175), (10,3,6,51,175), (10,3,7,55,170),
    (40,16,0,26,175), (40,16,1,27,180), (40,17,0,28,175),
    (40,17,1,29,175), (20,8,1,29,180), (20,9,0,30,175),
    (20,9,1,33,170), (20,8,2,32,170), (20,8,3,34,175),
    (20,9,2,35,175), (20,9,3,37,175), (10,4,2,39,170),
    (10,4,3,44,170), (10,4,4,48,175), (10,4,5,52,170),
    (10,4,6,55,170), (20,10,0,34,170), (20,10,1,36,170),
    (20,11,0,37,170), (20,11,1,40,165), (10,5,1,40,175),
    (10,5,2,46,165), (10,5,3,49,170), (10,5,4,52,170),
    (10,6,0,43,165), (10,6,1,47,165), (10,6,2,50,165),
    (10,6,3,53,165), (10,7,0,48,165), (10,7,1,51,165),
]


def a(x):
    y = F(x)
    return arb(fmpq(y.numerator, y.denominator))


def kernel(rate, t=1):
    return (1 - (-rate*t).exp()) / rate


def tail(x):
    return (x / arb(2).sqrt()).erfc() / 2


def chord(x, y, s):
    assert x > 0 and y > x and s > 0
    return tail(y / s.sqrt()) + (2*x*(x-y)/s).exp()*tail((2*x-y)/s.sqrt())


def vertices(n, i, j):
    x0,x1,y0,y1 = (F(v,n) for v in (i,i+1,j,j+1))
    assert 0 <= x0 < x1 <= F(4,5) and 0 <= y0 < y1 <= F(4,5)
    lo,hi,k = F(33,100),F(4,5),F(3,5)
    v = set(product((x0,x1), (y0,y1)))
    for h in (lo,hi):
        v.update((x,(h-x)/k) for x in (x0,x1))
        v.update((h-k*y,y) for y in (y0,y1))
    return sorted((x,y) for x,y in v if x0<=x<=x1 and y0<=y<=y1 and lo<=x+k*y<=hi)


def check_cover():
    # Exact coverage, independent of the subdivision algorithm. The interiors
    # are disjoint and every 1/160 square inside the strip is covered.
    occupancy = set()
    for n,i,j,_,_ in DESIGNS:
        assert 160 % n == 0
        r = 160 // n
        for xy in product(range(i*r,(i+1)*r), range(j*r,(j+1)*r)):
            assert xy not in occupancy
            occupancy.add(xy)
    for i,j in product(range(128), repeat=2):
        if F(i,160)+F(3*j,800)<F(4,5) and F(i+1,160)+F(3*(j+1),800)>F(33,100):
            assert (i,j) in occupancy
    # The closed cells also cover the closure of the interior.


def zeros(A,B,C):
    # Inputs are exact fractions. Only open-unit roots are needed.
    if A==0:
        if B and 0 < -C/B < 1:
            yield a(-C/B)
        return
    if C==0:
        if 0 < -B/A < 1:
            yield a(-B/A)
        return
    d=B*B-4*A*C
    if d>=0:
        for s in (1,-1):
            u=(-a(B)+s*a(d).sqrt())/a(2*A)
            if u>0 and u<1:
                yield u
            else:
                assert u<0 or u>1


def residuals(points,q,L):
    b0,bp,curv=arb(0),arb(0),arb(0)
    assert len(points)>=3
    for x,y in points:
        def h(t):
            return a(q)*t-a(x)*t.tanh()-a(y)*t.tanh()**3
        bp=bp.max(h(L))
        b0=b0.max(abs(h(M)))
        for u in zeros(-3*y,3*y-x,x-q):
            t=u.sqrt().atanh()
            bp=bp.max(h(-t))
            if t<L:
                bp=bp.max(h(t))
            else:
                assert t>L
            if t<M:
                b0=b0.max(abs(h(t)))
            else:
                assert t>M
        for u in zeros(60*y,6*x-54*y,6*y-2*x):
            v=u.sqrt()
            curv=curv.max(abs(a(6*y-2*x)*v+a(2*x-18*y)*v**3+a(12*y)*v**5))
    return bp,b0+a('.075')*curv


N,m,K=8192,2048,2**23
M,S,LAMBDA=a('.9'),a('.15'),a('.8')
sigma,sigma0=a('.514251'),a('.209030')
variance=sigma**2/N+sigma0**2
tau,U,later,z=a('.25'),a('1.5'),a('.30'),a('.76')


def spread_bound():
    d=a('2.22')
    eta=sigma**2/N
    c=sigma**2*(1-a(1)/N)+a('.05')**2/a('.18')
    j=d/(40*eta)
    b=d*j-2*eta*j**2
    assert b>0
    t=(j*c/b-1/j).min(S).max(0)
    def val(v):
        return (j*c-b*v).max(0)*(j*(v-S)).exp()
    return (-j*S).exp()+val(arb(0)).max(val(S)).max(val(t))


def counts(mu,L):
    # Section 6.2 at a single level, using just the Chernoff factor.
    shift,ell,theta,eta=a('.07'),a('.01'),a('.0018'),a('.00002')
    x=(1-z)/sigma
    xl=(L-z)/sigma
    assert 0<eta<theta<x and 0<ell<xl
    tmu=(2*mu/K).exp()/K
    clock=kernel(-2*mu)
    v=ell*arb(N).sqrt()
    survival=1-chord(v,v*mu.exp(),clock)
    increment=1-2*tail(eta*(arb(N)/tmu).sqrt())
    assert survival>0 and increment>0 and survival*increment>a('.585')
    pmin=tail(shift*arb(N).sqrt())/2
    y=xl-ell
    half=kernel(-2*mu,a('.5'))
    b=y*(mu/2).exp()
    end=y*mu.exp()
    intercept=(clock*b-half*end)/(clock-half)
    p=tail((x-theta)/kernel(2*mu).sqrt()+shift)
    p+=chord(y,b,half)+chord(intercept,end,clock)
    p+=(-((theta-eta)**2)/(2*tmu)).exp()
    assert 0<p<a('.25')
    return K*(4*p)**m*(4*(1-p)/3)**(N-m)/pmin


def evaluate(row):
    n,i,j,Q,P=row
    q,L=F(Q,100),a(F(P,100))
    b,bm=residuals(vertices(n,i,j),q,L)
    rate=LAMBDA+a(q)
    mu=rate+a('.4')
    d=b.max(bm)+a('.05')+a('.01')+a('.15')*S
    dminus=bm+a('.06')
    assert M>z and L>1 and rate*M>dminus
    assert d+later < rate*z < d+U
    h=z*(rate*tau).exp()-(d+U)*kernel(-rate,tau)
    y=z*rate.exp()-(d+later)*kernel(-rate)-(U-later)*kernel(-rate,tau)
    s=variance*kernel(-2*rate)
    s0=variance*kernel(-2*rate,tau)
    x=(s*h-s0*y)/(s-s0)
    assert 0<x<h<y
    pos=chord(x,y,s)
    neg=chord(M,(M-dminus/rate)*rate.exp()+dminus/rate,s)
    private=counts(mu,L)
    fixed=spread_bound()+neg
    risk=fixed+private+pos
    assert x>a('.454') and fixed<a('0.000000191')
    assert risk<a('.04430')
    return risk,pos,fixed,private,x


if __name__=='__main__':
    assert len(DESIGNS)==93
    check_cover()
    values=[evaluate(row) for row in DESIGNS]
    i=max(range(len(values)),key=lambda k:float(values[k][0]))
    assert all(i==k or values[i][0]>r[0] for k,r in enumerate(values))
    print("All 93 closed cells covered. Every risk bound is below 0.04430.")
    print("Maximizing cell and design:",DESIGNS[i])
    print("Upper-bound expression at that cell:",values[i][0])
    for name,col in zip(("risk","upper mean","spread + lower mean","private count"),
                        zip(*values)):
        maximum=arb(0)
        for value in col:
            maximum=maximum.max(value)
        print("Maximum",name,maximum)
