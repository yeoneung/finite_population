"""Group B probability bound for sixbit.py via five levels per cell.
Run python -B check_six_risk.py BASE where BASE holds the baseline
design.py, enclosure.py and certified_cells.csv. Requires short_lists.py,
sixbit.py and python-flint. No new Monte Carlo data are used.
"""
import sys,csv
from fractions import Fraction as F
from pathlib import Path
from flint import arb,ctx
from sixbit import lower, upper, lo, hi, E, K, slope

base=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base))
from short_lists import evaluate
from design import cells
from enclosure import A, f, Ref, tail

ctx.prec=256
if not __debug__:
    raise RuntimeError('Enable assertions.')

rstar=1-A('1.75')*f(A('1.35'),A('1/8'))
assert A(lo)<rstar<A(hi)
assert (-A('.1')).exp()<A(E) and A('.4')*f(A('.8'),A('1/8'))<A(K)
assert A('.4')*f(A('1.35'),A('1/8'))/rstar>A(slope)
assert lower[0]==F('.8092') and upper[0]==F('.8108')

def assess(D,row):
    err,idx,d=evaluate(D,row,5)
    ref=Ref(1, int(100*F(row['q'])),int(100*F(row['L'])))
    a,r=ref.a,ref.r
    assert F(row['q'])<=F('.55') and r>A(lo)
    # Off the charged events, Z_* < last and M+D_a <= last + .9-z_c.
    last=A(F(d['ends'][-1],1000))
    low=A('.8092')-A('.4')*(last+A('.9')-d['zc'])
    assert low>A('.478')
    assert all(x==F('.478') for x in lower[4:])
    L=H=arb(0)
    for i in range(1,5):
        if i<=3:
            sd=(ref.var*f(2*a,A('1/8'))*(1-r**(2*i))/(1-r*r)).sqrt()
            mean=(A('.81')+d['Dplus'])*(1-r**i)/(a+A('.4'))
            z=((A('.8092')-A(lower[i]))/A('.4')-mean)/sd
            assert z>0
            L+=tail(z)
        t=A(F(i,8))
        z=((A(upper[i])-A('.8108'))/A('.4')-d['Dminus']*f(a,t))/(ref.var*f(2*a,t)).sqrt()
        assert z>0
        H+=tail(z)
    assert all(x>=F('1.1708') for x in upper[5:])
    return err+L+H,idx,err,L,H,low

if __name__=='__main__':
    D=[dict(cells(j)) for j in range(2)]
    with (base/'certified_cells.csv').open(encoding='utf8') as fd:
        rows=[x for x in csv.DictReader(fd) if x['group']=='B']
    assert max(F(x['q']) for x in rows)==F('.55')
    results=[assess(D,row) for row in rows]
    assert len(results)==len(D[1])==93 and {x[1] for x in results}==set(D[1])
    top=max(results,key=lambda z:float(z[0]))
    assert all(y[1]==top[1] or y[0]<top[0] for y in results)
    assert all(y[0]<A('.049911') for y in results)
    print('Verified',len(results),'cells, maximizing cell',top[1])
    for name,x in zip(['five levels','lower limit violations','upper limit violations','joint bound'],[*top[2:5],top[0]]):
        print(name,x)
    print('Lower intercept across cells',min(float(x[5])for x in results))
