"""Diagnostics for the single and double requests and the first table lookup.
For the interval proofs see check_profile.py, check_handover.py and sixbit.py.
"""
from flint import arb,ctx,fmpq
from fractions import Fraction
from sixbit import construct,command
if not __debug__: raise RuntimeError("Run with assertions enabled")
ctx.prec=256
def f(s):
    q=Fraction(s)
    return arb(fmpq(q.numerator,q.denominator))
def F(a,t):return (1-(-a*t).exp())/a
r=1-f('1.75')*F(f('1.35'),f('1/8'))
k=f('.4')
chi=k*F(f('.5'),f('1/8'))
amount=r*f('.8092')
for i in range(1,7):
    amount=r*(amount+f('.4492'))
assert amount+f('.4492')>f('1.9366')>f('1.5')
print('Known last call, minimum available amount',amount+f('.4492'))
tables=construct()
u,j=command(tables,0,0,Fraction('.81'),Fraction('.5'))
assert j==25 and tables[1][j].q==Fraction('.256984126')
assert abs(u-Fraction('.48825'))<Fraction('.000005')
assert abs(tables[1][j].g-Fraction('.25698'))<Fraction('.000005')
print('First action, index, next estimate',float(u),j,float(tables[1][j].q))
# Deterministic rules. 'vmin' is .81 in the ideal experiment, .8092 in the
# uniform experiment. The flag starts True. The two-request index starts 0.
def single_step(j,flag,b,d,vmin=.8092):
    d=min(1.5,max(0,d))
    threshold=[vmin,.55,.55]+([.45]*5 if vmin==.81 else [.4492]*5)
    valid=flag and b>=threshold[j]
    u=min(d,max(0,b))
    if flag and j==1: u=min(d,max(0,b+float(r)*vmin))
    if valid and j>=2: u=d
    return u, valid and d==0

def double_step(j,index,b,d,vmin=.8092):
    d=min(1.5,max(0,d))
    L=vmin/6
    if j==0:
        y=min(d,vmin)
        index=min(5,int(y/L))
        return min(y,index*L+L/(1+float(r))),index
    q=float(r)*(vmin-(index*L+L/(1+float(r)))) if j==1 else 0.
    return min(d,max(0,b+q)),0

# Endpoint tests of both information patterns.
for vmin in (.8092,.81):
    for when in range(8):
        for height in (.01,.79,1.5):
            flag=True
            cp=0.
            for j in range(8):
                d=height if j==when else 0.
                b=vmin if j==0 else .55 if j<3 else .45
                u,flag=single_step(j,flag,b,d,vmin)
                assert abs(u-min(d,b+cp))<1.e-12
                cp=float(r)*(cp+b-u)
    for i in range(7):
        for shift in (-1.e-10,0,1.e-10):
            d=min(1.5,max(0,i*vmin/6+shift))
            for b0 in [vmin,.8108]:
                u0,index=double_step(0,0,b0,d,vmin)
                y=min(b0,d)
                assert 0<=u0<=y and y-u0<.062
                for b in (-.5,.3,.85,1.3):
                    for sign in (-1,1):
                        u1,_=double_step(1,index,b,1.5,vmin)
                        ideal=min(1.5,max(0,b+sign*float(chi)*(y-u0)+float(r)*(b0-y)))
                        assert u1<=max(0,b+float(r)*(b0-u0))+1.e-12
                        assert abs(u1-ideal)<.06149
print('Endpoint diagnostics for both rules passed')
