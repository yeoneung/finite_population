"""Six-bit governor. The offline tables and their error bounds use exact fractions.
Run python -B sixbit.py. Use -o table.json to export rational controller rows.
The on-line function command() only needs the row for (time, stored index),
the next grid and the next row's safety estimate. Tests with float inputs
are diagnostics. Certification refers to exact arithmetic.
"""
from fractions import Fraction as f
from bisect import bisect_left
from math import ceil, floor
from typing import NamedTuple
import json, argparse

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

def numbers(s):
    return tuple(map(f, s.split()))

lo, hi, E, K, EPS, U, slope = numbers('.79871118 .79871119 .904838 .047582 .06995 1.5 .0575')
lower = numbers('.8092 .64 .57 .52 .478 .478 .478 .478')
upper = numbers('.8108 .929 .970 .997 1.019 1.171 1.171 1.171')
ends = numbers('0 .6476 1.2593 1.7811 2.2194 2.5884 2.132 .975')
extra = numbers('0 0 .025 .040 0 0 0')
knots = {5: [(10, '.400'), (21, '.766')], 6: [(16, '.542'), (33, '1.018')],
         7: [(1, '.042'), (2, '.074'), (3, '.096'), (48, '.782')]}
scale = 10**9
zero = f(0)
def up(x):
    return f(ceil(scale*x),scale)

def down(x):
    return f(floor(scale*x),scale)

def last(i):
    return 62 if i in (3,4) else 63

def grid(i):
    if not i:
        return (zero,)
    points = [(0, zero)]+[(k,f(x)) for k,x in knots.get(i,[])]+[(last(i),ends[i])]
    out = [v+(u-v)*(k-j)/(h-j) for (j,v),(h,u) in zip(points,points[1:]) for k in range(j,h)]
    return tuple(out+[ends[i]])

grids = tuple(grid(j) for j in range(8))
beta = [f(1)]
for _ in range(7):
    beta.append(1+E*beta[-1]/lo)

class Row(NamedTuple):
    g:f
    q:f
    a:f
    b:f
    v:tuple

    @property
    def P(self):
        return self.g+self.a-self.q

    @property
    def width(self):
        return self.v[0]+self.a

def construct(verbose=False):
    # a,b bound positive and negative state errors. The proof bounds
    # g - c_reference + beta[l] * negative_state_error by v[l].
    tables = [[Row(zero,zero,zero,zero,tuple([zero]*8))]]
    links = 0
    for i in range(8):
        rows = tables[-1]
        assert len(rows)<=63 or rows[0].q==0
        largest = max(t.g+t.a+upper[i] for t in rows)
        assert all(t.width <= 2*EPS and t.q>=0 for t in rows)
        assert all(t.width <= t.g+t.a+lower[i]+slope*t.q for t in rows)
        if i<5:
            assert hi*largest <= ends[i+1]
        if i in (6,7):
            t=rows[-1]
            assert t.g+t.a+lower[i]+slope*t.q-U >= (ends[7]/hi if i==6 else 0)
        if verbose:
            print('stage',i,'upper bounds for A, B, width',
                  *(float(max(z)) for z in ([t.a for t in rows],[t.b for t in rows],[t.width for t in rows])))
        if i==7:
            assert max(t.P for t in rows)<=EPS
            break
        out = []
        for j,g in enumerate(grids[i+1]):
            left = grids[i+1][j-1]/hi if j else zero
            right = g/hi if j<last(i+1) else None
            arcs = []
            for t in rows:
                amin = lower[i]+slope*t.q
                x0 = t.g+t.a+amin-U
                if right is not None and x0>right:
                    continue
                if left>t.g+t.a+upper[i]:
                    continue
                x = max(left,x0)
                m = max(amin,left-t.g-t.a)
                arcs.append((t,x,m))
            links+=len(arcs)
            assert arcs
            q = down(min(g+extra[i], min(lo*min(t.q+m,x+EPS-t.P) for t,x,m in arcs)))
            assert q>=0
            a = b = zero
            v = [zero]*(7-i)
            for t,x,m in arcs:
                s = max(zero,t.P+q/lo-x,t.width-x-EPS)
                assert s<=EPS and q<=lo*(m+t.q)
                over = max(zero,min(EPS,t.width-max(x,t.P+q/lo)))
                a=max(a,E*t.a+K*over)
                b=max(b,E*t.b+K*s)
                for h in range(7-i):
                    z=beta[h]
                    cap=g+z*E*t.b
                    cont=g-lo*x+lo*(t.a+t.v[h+1])
                    v[h]=max(v[h],min(cap,cont)+z*K*s)
            out.append(Row(g,q,up(a),up(b),tuple(map(up,v))))
        tables.append(out)
    if verbose:
        print('arcs',links,'stages',len(tables),'maximum number of indices',max(map(len,tables)))
        print('largest P at the last decision',float(max(t.P for t in tables[-1])))
    return tables

def command(tables,i,index,limit,request):
    d=max(0,min(request,U))
    if index==63 and i in (3,4):
        return min(d,max(0,limit)), 63 if i==3 else 0
    row=tables[i][index]
    if not lower[i]+slope*row.q <= limit <= upper[i]:
        return min(d,max(0,limit)),63 if i in (2,3) else 0
    p=row.g+row.a+limit
    x=max(0,p-d)
    if i<7:
        nxt=min(last(i+1),bisect_left(grids[i+1],hi*x))
        q=tables[i+1][nxt].q
    else:
        nxt,q=0,zero
    s=max(0,row.P+q/lo-x,row.width-x-EPS)
    return min(d,p)-s,nxt

def export(tables):
    return [[[str(z) for z in (t.g,t.q,t.a,t.width)]for t in rows] for rows in tables]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('-o','--output')
    args=parser.parse_args()
    tables=construct(True)
    if args.output:
        with open(args.output,'w',encoding='utf8')as fd:
            json.dump(export(tables),fd,indent=1)
