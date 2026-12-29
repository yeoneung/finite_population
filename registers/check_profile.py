"""Interval checks for the unknown-arrival results and threshold examples.
Run python -B check_profile.py. All decimal constants are rational inputs.
The first part verifies inequalities with Arb. The implementation
checks at the end are floating point diagnostics, not the proof.
"""
from fractions import Fraction
from flint import arb,ctx,fmpq
import math
if not __debug__: raise RuntimeError('Run with assertions enabled.')
ctx.prec=256
def a(x):
    z=Fraction(str(x))
    return arb(fmpq(z.numerator,z.denominator))
def tail(x): return (x/a(2).sqrt()).erfc()/2
def F(l,t): return (1-(-l*t).exp())/l
def ceilpos(x):
    i=math.ceil(float(x))
    assert a(i-1)<x<a(i)
    return i
r=1-a('1.75')*F(a('1.35'),a('1/8'))
v=a('.81')
beta=a('.8092')
w=a('.0016')
bp=a('1.1708')
U=a('1.5')
k=a('.4')
e=a('.07')
J=8
lam=a('.8')
nu2=a('.514251')**2/8192+a('.209030')**2
def sd(t):return (nu2*F(2*lam,t)).sqrt()

bm=a('.4492')
def profile(lo, last):
    """Theorem 4. The second run enlarges the comparison interval to zero."""
    m=r*beta
    deficits=[]
    amounts=[]
    for i in range(1,8):
        amounts.append(lo+m)
        deficits.append(U-lo-m)
        m=r*(m+lo)
    assert all(d>0 for d in deficits[:last])
    assert all(d<0 for d in deficits[last:])
    D=deficits[last-1]
    widths=[r**last*w]+[r**(last-i)*(bp-lo) for i in range(1,last)]
    raw=lower=A=z=h=arb(0)
    V=r*w
    H=[]
    for i,omega in enumerate(widths):
        raw+=omega
        z+=(omega-e).max(arb(0))
        lower+=z.min((D-e).max(arb(0)))
        A+=raw.min(D)
        cap=deficits[i]
        for k in range(i+1,last):
            cap=cap.max(deficits[k]/r**(k-i))
        h=r*h+V.min(cap)
        H.append(h)
        V=r*(V+bp-lo)
    assert r**last*beta>(1+r**last)*e
    assert raw>D and all(x<A for x in H[:-1])
    # Exact equality H_last = A follows by inspection of the active branches.
    assert A.overlaps(h)
    low,high=1+ceilpos(lower.max(D)/e),1+ceilpos(h/e)
    print('Floor, last unsaturated update, lower and upper counts',float(lo),last,low,high)
    print('Available amounts', [round(float(x),8) for x in amounts])
    if last==2:
        assert (low,high)==(4,4)
        assert a('.17579')<D<a('.17580') and r*(bp-lo)>D
        assert h<a('.17682') and r*w<deficits[0]
        assert r**2*w<D
        assert a('138.362')<A/(r*w)<a('138.363')
        for x,five in zip(amounts,['1.09552','1.32420','1.50685']):
            assert abs(x-a(five))<a('.000005')
        assert amounts[6]>a('1.9366')>U
        print('D2, H2, asymptotic ratio',D,h,A/(r*w))
    else:
        assert last==7 and (low,high)==(80,89)
        assert lower>a('5.51611') and a('6.1474378')<A<a('6.1474379')
    return D
def certify():
    assert abs(v-k*(a('.9')+a('.002'))-bm)<a('1e-70')
    assert abs(v+k*(a('.9')+a('.002'))-bp)<a('1e-70')
    profile(bm,2)
    profile(arb(0),7)
    assert r*beta>(1+r)*e
    ns=[1+ceilpos(r*w/a(ee)) for ee in ['.07','.001','.0001','.00001']]
    assert ns==[2,3,14,129]
    print('Joint alphabet sizes', ns)
    for i in range(2,8):
        lower=a('.55') if i==2 else a('.4492')
        assert r**i*beta+lower*sum(r**h for h in range(i))>a('1.505')
    extra=sum(tail(((beta-a('.55'))/k-a('1.33')*F(lam,t))/sd(t))for t in (a('1/8'),a('1/4')))
    assert extra<a('.000131') and extra+a('.049655')<a('.05')
    print('Early threshold bound',extra)
    delta=a('1/8')
    z=sd(delta)
    assert z<a('.07039')
    upper=v+k*(a('.020')+a('.7')*F(lam,delta))
    upper2=v+k*(a('.024')+a('.7')*F(lam,delta))
    lower=v-k*(a('.65')+a('1.66')*F(lam,delta))
    assert upper<a('.85131')<U-r*(beta+w)
    assert upper2<a('.85291')<U-r*v
    assert lower>bm
    p=1-tail(a('.020')/z)-tail(a('.65')/z)
    p2=1-tail(a('.024')/z)-tail(a('.65')/z)
    assert p>a('.61') and p2>a('.6334')
    print('Nonsaturation lower bounds',p,p2)
    chi=k*F(a('.5'),delta)
    assert r+chi<1
    # On the test plant, n values fail strictly below excluded(n).
    # The construction for the full uncertainty set succeeds from sufficient(n).
    def excluded(n):return r*v/(n*(1+r+chi))
    def sufficient(n):return r*beta/(n*(1+r))+w
    assert sufficient(6)<a('.06149')<a('.0615')<e<a('.07004')<excluded(5)
    assert sufficient(8)<a('.0466')<e<a('.0875')<excluded(4)
    assert r*v/(6*(1+r))<a('.06')
    print('Two requests, six values on [0.0615, 0.07004)',sufficient(6),excluded(5))
    print('Two requests, three bits on [0.0466, 0.0875)',sufficient(8),excluded(4))


def implementation_test():
    from random import Random
    rng=Random(125681)
    R,B,W,U0,lo,hi=map(float,(r,beta,w,U,bm,bp))
    D=U0-lo-R*(R*B+lo)
    def encode(t,m,width):return min(m-1,max(0,math.floor(t*m/width)))
    peak=0.
    for trial in range(10000):
        limits=[B+rng.random()*W]+[rng.uniform(lo,hi)for _ in range(7)]
        if trial<128:
            limits=[B+W*(trial%2)]+[hi if trial&(1<<(j%7)) else lo for j in range(1,8)]
        c=R*limits[0]
        index=encode(R*(limits[0]-B),3,R*W)
        for i in range(1,8):
            if i==1:
                q=index*R*W/3
                offer=limits[1]+R*B+q
                index=encode(R*(q+limits[1]-lo),3,D)
            elif i==2:
                offer=limits[2]+R*(R*B+lo)+index*D/3
            else:
                offer=U0
            diff=min(c+limits[i],U0)-min(offer,U0)
            assert -1e-12<=diff<=.07
            peak=max(diff,peak)
            c=R*(c+limits[i])
    print('Single-arrival regression, 70000 decisions, peak shortfall',peak)

if __name__=='__main__':
    certify()
    implementation_test()
