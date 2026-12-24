"""Audit the short level lists using the public design.py and enclosure.py.
Run python -B short_lists.py <directory holding the public baseline files>.
Input: certified_cells.csv for the chosen q and L only.
"""
import csv, sys
from fractions import Fraction as F
from pathlib import Path
from flint import arb, ctx

if not __debug__:
    raise RuntimeError("Run with checks enabled.")
base=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base))
from design import cells
from enclosure import A, f, k, line, bounds, M, ch, Ref
ctx.prec=256

def evaluate(dct, row, count):
    group = 'AB'.index(row['group'])
    idx = tuple(int(row[field]) for field in ['n','i','j'])
    q,L = (int(F(row[field])*100) for field in ['q','L'])
    vertices=dct[group][idx]
    r=Ref(group,q,L)
    bp,bm=bounds(vertices,q,L)
    dx=bp+ch+r.delta*(bm+A('.05'))
    dm=bm+A('.06')
    w=A('1.21' if group==0 else '.81')+dx
    zc=M-(bm+ch-dx).max(0)*r.R
    assert zc>A('.8') and dm<r.a*M and r.r>A('.79') and r.factor>A('.585')
    neg=line(M,(M-dm/r.a)*r.a.exp()+dm/r.a,r.var*f(-2*r.a))
    zlist=[A(F(i,1000))for i in range(700,801)]
    c=[r.count(z)for z in zlist]
    assert c[0]<1
    last=max(i for i,x in enumerate(c) if x<1)
    assert all(x.is_exact() and x==1 for x in c[last+1:])
    assert last>=count-1 and last<100
    ids=list(range(last+1-count,last+1))
    cz=[c[i] for i in ids]
    hz=[r.mean(zlist[i],w) for i in ids]
    terms=[(s-y)*p for s,y,p in zip(cz[1:]+[arb(1)],cz,hz,strict=True)]
    total=neg+r.spread+cz[0]+sum(terms)
    return total,idx,dict(ends=[i+700 for i in ids],C=cz,H=hz,terms=terms,bp=bp,bm=bm,dx=dx,w=w,zc=zc,
            R=r.R,neg=neg,spread=r.spread,rate=r.r,delta=r.delta,gate=r.factor,sH=r.S,Dminus=dm,Dplus=bm+ch)

if __name__=='__main__':
    cells_by_group=[dict(cells(i)) for i in range(2)]
    with (base/'certified_cells.csv').open(encoding='utf8') as s:
        rows=list(csv.DictReader(s))
    for group in 'AB':
        inputs=[r for r in rows if r['group']==group]
        coords={tuple(int(r[f]) for f in ['n','i','j']) for r in inputs}
        assert coords==set(cells_by_group['AB'.index(group)]) and len(coords)==len(inputs)
        results=[evaluate(cells_by_group,row,5) for row in inputs]
        v,index,details=max(results,key=lambda x:float(x[0]))
        assert all(j==index or v>y for y,j,z in results)
        print('Group',group,'cells',len(inputs),'largest bound',v,'at',index)
        for k,t in details.items():
            print(k, [float(x) for x in t] if isinstance(t,list) else float(t))
        print('Range of last grid indices',min(t['ends'][-1] for y,j,t in results),max(t['ends'][-1] for y,j,t in results))
        assert v<A('.05')
