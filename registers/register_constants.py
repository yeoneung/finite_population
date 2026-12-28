"""Validate the storage constants and displayed numerical intervals with Arb.
No external data. python -B register_constants.py (python-flint 0.9.0).
"""
from fractions import Fraction
from flint import arb,ctx,fmpq

if not __debug__:
    raise RuntimeError("Enable interval comparisons.")
ctx.prec=256

def q(s):
    p=Fraction(s)
    return arb(fmpq(p.numerator,p.denominator))

def F(a,t):
    return (1-(-a*t).exp())/a

def check():
    k,v,delta,bplus=q('.4'),q('.81'),q('1/8'),q('1.1708')
    af=q('.8')-2*q('.15')
    E=(-af*delta).exp()
    I=F(af,delta)
    # Largest selected q is 0.55 in both groups.
    lib=[q('.8')+q(Fraction(j,100)) for j in range(20,61)]
    for a in lib:
        assert -delta*(-a*delta).exp()+k*delta**2/2<0
    cell=q('1.35')
    star=1-(cell+k)*F(cell,delta)
    assert q('.79871')<star<q('.79872')
    one=star*v/(1+star)
    assert q('.359675')<one<q('.359685')
    assert q('.022475')<one/16<q('.022485')
    assert q('.1211735')<I<q('.1211745')
    assert q('.9878825')<E+k*I<q('.9878835')
    for r in [star,q('.79')]:
        assert 0<k*I<r<E+k*I<1
        eta=E+k*I
        top=r*bplus/(1-r)
        lo=r*v/(1+r+k*I)
        fixed=top*sum(eta**h for h in range(7))
        timed=top*sum((1-r**i)*eta**(7-i) for i in range(1,8))
        print('factor',r)
        print('fixed upper, scaled by alphabet size',fixed)
        print('time-dependent upper, scaled by alphabet size',timed)
        if r>q('.79'):
            print('minimax lower, scaled by alphabet size',lo)
            assert lo>q('.3502') and lo/2>q('.1')
            assert fixed<q('31.362') and timed<q('17.419')
            assert k*I*sum(E**i/r**(i+1) for i in range(7))<q('.729')
            sharp=top*sum((1-r**i)*r**(7-i) for i in range(1,8))
            B=cost=arb(0)
            for i in range(7):
                B=r*(B+(q('.8108') if not i else bplus))
                cost=r*cost+B
            assert q('11.550')<sharp<q('11.551')
            assert q('11.028')<cost<q('11.029')
            print('Refined time grid, with initial bound',sharp,cost)
            assert timed/256<q('.0681')
        else:
            assert fixed/256<q('.11615') and timed/256<q('.06627')
            assert q('4.40435')<top<q('4.40445')
    tail=lambda x:(x/arb(2).sqrt()).erfc()/2
    g=F(q('.8'),delta)
    sigma=q('.514251')
    sigma0=q('.209030')
    sd=((sigma**2/8192+sigma0**2)*F(q('1.6'),delta)).sqrt()
    assert sd<q('.07039')
    assert v-k*(q('.65')+q('1.66')*g)>q('.4492')
    assert v+k*(q('.024')+q('.7')*g)<q('.85291')<q('1.5')-star*v
    prob=1-tail(q('.024')/q('.07039'))-tail(q('.65')/q('.07039'))
    assert prob>q('.6334')
    assert (q('1.21')-q('1.5')+star*q('1.21'))/k>q('1.69')
    assert q('.3502')/4>q('.07')>q('.0681')
    print('Common-probability check',prob)
    print("All register-constant inequalities hold.")

if __name__=='__main__':
    check()
