"""Auxiliary checks for the single-message problem. Run python -B check_messages.py.
No input files. Uses numpy and scipy.optimize.linprog. A numerical check of
decision inequalities on a grid does not prove the path-law equivalence.
"""
from itertools import product
import numpy as np
from scipy.optimize import linprog

def partitions(length, m):
    # Restricted growth strings, including nonmonotone and non-surjective maps.
    def visit(idx):
        if len(idx) == length:
            yield tuple(idx)
            return
        for i in range(min(m, max(idx) + 2)):
            yield from visit(idx+[i])
    yield from visit([0])

def validate(v, U, r, n, low, m, x):
    gamma = r**n
    width = min(v,max(0,(U-low)/gamma))
    cut = v-width
    # Seven active points. Six increments are divisible by m = 1, 2 or 3.
    # An exact witness for the continuum lower bound is therefore present.
    d = np.unique(np.r_[0.,np.linspace(cut,v,7)])
    length = len(d)
    observations = (low, low+.25, low+2*U)
    value = np.inf
    count = 0
    # One variable for each first command, one later command for each
    # message-observation pair and one uniform loss epigraph variable.
    cost = np.zeros(length+m*len(observations)+1)
    cost[-1] = 1.
    bounds = [(max(0.,a-x) if x is not None else 0.,a) for a in d]
    bounds += [(0.,U)]*(m*len(observations))+[(0.,None)]
    for codes in partitions(length,m):
        rows, rhs = [], []
        for i,request in enumerate(d):
            if x is None:
                row = np.zeros_like(cost)
                row[i] = row[-1] = -1.
                rows.append(row)
                rhs.append(-request)
            for j,obs in enumerate(observations):
                loc = length+j*m+codes[i]
                row = np.zeros_like(cost)
                row[i], row[loc] = gamma, 1.
                rows.append(row)
                rhs.append(obs+gamma*v)
                row = np.zeros_like(cost)
                row[loc] = row[-1] = -1.
                rows.append(row)
                rhs.append(-min(U,obs+gamma*(v-request)))
        result = linprog(cost, A_ub=rows, b_ub=rhs, bounds=bounds,method="highs")
        if not result.success:
            raise AssertionError(result.message)
        value = min(value,result.fun)
        count += 1
    target = gamma*width/(m*(1+gamma)) if x is None else gamma*max(0.,width/m-x)
    error = abs(value-target)
    if error>1e-8:
        raise AssertionError((v,U,r,n,low,m,x,value,target))
    return count, error

def construction(v,U,r,n,low,m):
    # Independent test of the explicit encoder and decoder, including bin ties.
    g = r**n
    width = min(v,max(0.,(U-low)/g))
    start = v-width
    w = width/m
    total=0
    for x in (0.,g*w/(1+g),.3*w,w,v):
        for d in np.unique(np.r_[np.linspace(0,v,61),np.linspace(start,v,m+1)]):
            index = min(m-1,max(0,int((d-start)/w))) if w else 0
            h = start+(index+1)*w
            pivot = h-min(w,x)
            first = min(d,pivot)
            if first < -1e-12 or d-first>x+1e-12:
                raise AssertionError("first request")
            for obs in (low,low+1e-8,low+.03, low+.3, low+U):
                u = min(U,obs+g*(v-pivot))
                a = min(U,obs+g*(v-d))
                if u>min(U,obs+g*(v-first))+1e-12 or a-u>g*max(0.,w-x)+1e-12:
                    raise AssertionError((d, first, obs, u, a))
                total+=1
    return total

if __name__=='__main__':
    cases = [(0.810,1.5,0.798715,1,0.0),(0.810,1.5,0.798715,5,0.0),
             (1.,1.5,.8,1,1.),(1.,1.5,.8,2,1.8)]
    problems, count, worst, extra = 0, 0, 0., 0
    for case,m in product(cases,(1,2,3)):
        for x in (None,0.,.125,.4):
            k,err=validate(*case,m,x)
            problems+=1
            count+=k
            worst=max(worst,err)
    for case,m in product(cases,(1,2,3,4,8,16,64,256)):
        extra+=construction(*case,m)
    print("Information problems:",problems)
    print("Linear programs across all partitions:",count)
    print("Largest discrepancy:",worst)
    print("Additional explicit decisions tested:",extra)
