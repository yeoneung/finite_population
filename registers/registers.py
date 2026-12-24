"""Paired comparisons with a register updated on every hold.

Python 3.12, NumPy 2.5.2. Run python -B registers.py 4
All inputs are generated here. No downloads or manuscript files.
The script compares Euler trajectories, not crossing probabilities.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import math, sys, hashlib, csv

DIR=Path(__file__).resolve().parent
V, U, K, N, J, DT = .810, 1.5, .4, 8192, 8, 1/8
BMAX = V+K*(.9+.002)
RSTAR = 1-(1.35+K)*(-math.expm1(-1.35*DT)/1.35)
BITS = np.arange(9)
LEVELS = np.tile(2.**BITS,2)
LABELS = ['fixed']*len(BITS)+['time']*len(BITS)
SIZE = len(LEVELS)
alpha=.8-2*.15
expo=math.exp(-alpha*DT)
F=-math.expm1(-alpha*DT)/alpha

def profile(case):
    if case=='baseline':
        return .79,-.002,.01,.05
    return RSTAR,0.,0.,0.

def limits(rho,j):
    ctop=rho*BMAX/(1-rho)
    ceiling=np.where(np.arange(SIZE)<len(BITS),ctop,ctop*(1-rho**j))
    return ceiling/LEVELS

def budgets(rho):
    eta=max(expo+K*F, rho)
    weight=max(rho,K*F)/rho
    bnd=np.zeros((SIZE,J))
    for j in range(1,J):
        bnd[:,j]=eta*bnd[:,j-1]+weight*limits(rho,j)
    return np.minimum(U,bnd)

def simulate(dw,db,case):
    rho,err,act,dr=profile(case)
    steps=len(db)
    h=1./steps
    x=np.zeros((SIZE+1,N))
    c,mean,q,energy,acc=np.zeros((5,SIZE+1))
    old=np.zeros(SIZE)
    active=np.ones(SIZE,dtype=bool)
    peak=np.zeros(SIZE)
    violation=np.zeros(SIZE)
    ulist=[]
    bounds=budgets(rho)
    sumerr=np.zeros(SIZE)
    eta=max(rho,expo+K*F)
    for i,common in enumerate(db):
        if i%(steps//J)==0:
            j=len(ulist)
            limit=V-K*(mean+err)
            active &= (limit[:-1]>=0)&(limit[:-1]<=BMAX)
            req=0. if j<4 else U
            u=np.minimum(req,np.clip(limit+c,0,U))
            ulist.append(u.copy())
            gap=np.abs(u[:-1]-u[-1])
            # Track the register on issued commands and the weighted discrepancy.
            assert (c[:-1]<=old+1e-12).all()
            vdist=np.sqrt(np.mean((x[:-1]-x[-1])**2,axis=1))
            total=vdist/F+np.abs(c[:-1]-c[-1])/rho
            # The analytic bound is for the continuous model. Test it on the
            # computed paths as a diagnostic only. The samples do not prove it.
            assert (total[active]<=sumerr[active]+1e-10).all()
            assert (gap[active]<=bounds[active,j]+1e-10).all()
            peak=np.maximum(peak,gap)
            violation=np.maximum(violation,gap-bounds[:,j])
            old=rho*np.maximum(0.,old+limit[:-1]-u[:-1])
            pre=rho*np.maximum(0.,c+limit-u)
            rem=rho*np.maximum(0.,c+limit-req)
            assert np.allclose(pre,rem,atol=1e-13,rtol=0.)
            split=gap+np.abs(pre[:-1]-pre[-1])/rho
            assert (split<=np.abs(c[:-1]-c[-1])+K*vdist+1e-12).all()
            width=limits(rho,j+1)
            c=pre.copy()
            c[:-1]=width*np.minimum(LEVELS-1,np.floor(c[:-1]/width))
            diff=pre[:-1]-c[:-1]
            assert (diff>=-1e-12).all() and (diff[active]<=width[active]+1e-12).all()
            sumerr=eta*sumerr+width/rho
            applied=u+act
        t=np.tanh(x)
        drift=(applied+dr+.15*q)[:,None]-.8*x-.4*(x-mean[:,None])-t*(.5+.2*t*t)
        x+=h*drift+(.513189*dw[i]+.209030*common)
        mean=x.mean(axis=1)
        q=(np.tanh(x-mean[:,None])**2).mean(axis=1)
        energy+=h*applied**2
        acc+=h*q
    cmds=np.stack(ulist)
    loss=(mean-.75)**2+.08*energy+.05*acc
    return np.stack([cmds.mean(axis=0),energy,loss,cmds[4],cmds[5]]),peak,active

def run(idx):
    gen=np.random.Generator(np.random.PCG64([15122026,1,idx]))
    dw=gen.standard_normal((1024,N))/32
    db=gen.standard_normal(1024)/32
    H=hashlib.sha256(dw.tobytes())
    H.update(db.tobytes())
    store={}
    for case in ['baseline','exact']:
        store[case,1024]=simulate(dw,db,case)
        store[case,512]=simulate(dw[::2]+dw[1::2],db[::2]+db[1::2],case)
    return H.hexdigest(),store

def summarize(res):
    fields=['case','steps','rule','bits','delivery','energy','loss','u4','u5',
            'mean_peak','max_peak','bound','eligible','delivery_gain','sd_gain','wins','losses']
    data=[]
    for case in ['baseline','exact']:
        for steps in (1024,512):
            block=[r[1][case,steps] for r in res]
            scores,peak,eligible=map(np.stack,zip(*block))
            pairs=scores[:,0,len(BITS):SIZE]-scores[:,0,:len(BITS)]
            bound=budgets(profile(case)[0]).max(axis=1)
            for i in range(SIZE+1):
                if i==SIZE:
                    data.append([case,steps,'full','',*scores.mean(axis=0)[:,i],*['']*8])
                    continue
                pd=pairs[:,i%len(BITS)]
                extra=[pd.mean(),pd.std(ddof=1),(pd>1e-12).sum(),(pd< -1e-12).sum()]
                data.append([case,steps,LABELS[i],int(BITS[i%len(BITS)]),*scores.mean(axis=0)[:,i],
                         peak[:,i].mean(),peak[:,i].max(),bound[i],eligible[:,i].sum(),
                         *(extra if LABELS[i]=='time' else ['']*4)])
    with (DIR/'registers.csv').open('w',newline='',encoding='ascii') as out:
        wr=csv.writer(out,lineterminator='\n')
        wr.writerow(fields)
        wr.writerows(data)
    (DIR/'register_inputs.txt').write_bytes(('\n'.join(row[0] for row in res)+'\n').encode())
    print('Paired simulations completed. Register diagnostics passed for both meshes.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        summarize(list(pool.map(run,range(64))))
