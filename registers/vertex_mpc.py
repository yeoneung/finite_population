"""Group B vertex test with a three-step Gaussian chance-constrained MPC.
python -B vertex_mpc.py --workers 8 --paths 1000 --output paired.npz
Rerun from the directory containing sixbit.py. No data are downloaded.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import NormalDist
import argparse, time
import numpy as np
from scipy.special import betaincinv
from scipy.stats import binomtest
import sixbit as sb

N, m, J, U = 8192, 2048, 8, 1.5
sigma, sigma0 = .514251, .209030
r=1-1.75*(-np.expm1(-1.35/8))/1.35
def F(a,t):
    return -np.expm1(-a*t)/a
def qps():
    # Projection onto A u <= d. Nonnegative impulse response means
    # truncating any coordinate above request also preserves feasibility.
    # Enumerate independent active normals. All horizons are at most three.
    lam=1.13
    nu=np.sqrt(sigma0**2+sigma**2/N)
    prob=.05/(2*J)
    zm=NormalDist().inv_cdf(1-prob)
    zp=NormalDist().inv_cdf(1-betaincinv(m,N-m+1,prob))
    systems=[]
    for j in range(J):
        H=min(3,J-j)
        t=np.arange(1,H+1)/8
        decay=np.exp(-lam*t)
        bound=1-.0825*F(lam,t)-zm*nu*np.sqrt(F(2*lam,t))-zp*sigma*np.sqrt(F(2*(lam+.4),t+j/8))
        B=F(lam,1/8)*np.tril(np.exp(-lam*(t[:,None]-t)))
        A=np.vstack((B,-np.eye(H)))
        cand=[]
        for k in range(1,H+1):
            for ids in combinations(range(2*H),k):
                normals=A[list(ids)]
                if np.linalg.matrix_rank(normals)<k: continue
                cand.append((np.array(ids),normals.T,np.linalg.inv(normals@normals.T)))
        systems.append((decay,bound,A,cand))
    return systems
QPS=qps()

def mpc(j,measured,d):
    if d==0: return 0.,False
    z,B,A,cases=QPS[j]
    rhs=np.r_[B-z*(measured+.002),np.zeros_like(z)]
    if np.any(rhs<0): return 0.,True
    x=np.full(len(z),d)
    excess=A@x-rhs
    if max(excess)<=1e-12: return d,False
    for ids,NT,inv in cases:
        lam=inv@excess[ids]
        if np.min(lam)<-1e-9: continue
        opt=x-NT@lam
        if max(A@opt-rhs)<=1e-10:
            return max(0.,min(d,opt[0])),False
    raise ArithmeticError((j,measured,d))

def init():
    global TAB,GRID
    TAB=[[tuple(map(float,(t.g+t.a,t.q,t.width)))for t in rows]for rows in sb.construct()]
    GRID=[np.array(g,dtype=float)for g in sb.grids]

def six(i,idx,b,d):
    if idx==63 and i in (3,4):
        return min(d,max(0.,b)),(63 if i==3 else 0),True
    h,q,W=TAB[i][idx]
    if not float(sb.lower[i])+.0575*q <= b <= float(sb.upper[i]):
        return min(d,max(0.,b)),(63 if i in (2,3) else 0),True
    p=h+b
    x=max(0.,p-d)
    nxt=min(sb.last(i+1),np.searchsorted(GRID[i+1],float(sb.hi)*x)) if i<7 else 0
    qout=TAB[i+1][nxt][1] if i<7 else 0
    s=max(0.,h-q+qout/float(sb.lo)-x,W-x-float(sb.EPS))
    u=min(d,p)-s
    assert -1e-11<=u<=min(d,b+q)+1e-11 and qout<=r*max(0.,q+b-u)+1e-11
    return max(0.,u),nxt,False

labels=['full/exact','full/six','full/MPC','full/protected',
        'delayed/exact','delayed/six','delayed/MPC','delayed/protected','delayed/pointwise']
def run(dw,dc):
    H=len(dc)
    k=len(labels)
    record,mean,energy,integral,peak,stop,miss=np.zeros((7,k))
    x=np.zeros((k,N))
    z=np.empty_like(x)
    a=np.empty_like(x)
    idx=[0,0]
    commands=[]
    for t in range(H):
        if t%(H//J)==0:
            j=t//(H//J)
            measured=mean-.002
            b=.81-.4*measured
            if j==0: b.fill(.8108)  # exact decimal set point at the initial boundary
            d=np.array([U]*4+[float(j>=4)*U]*5)
            u=np.minimum(d,np.maximum(0,b+record))
            u[-1]=min(d[-1],max(0.,b[-1]))
            for l,i in enumerate([1,5]):
                if idx[l]<len(TAB[j]): assert TAB[j][idx[l]][1]<=record[i]+1e-11
                u[i],idx[l],failure=six(j,idx[l],b[i],d[i])
                miss[i]+=failure
            for i in (2,3,6,7):
                val,failed=mpc(j,measured[i],d[i])
                u[i]=val if i in (2,6) else min(val,u[i])
                miss[i]+=failed
            record=r*np.maximum(0,record+b-u)
            commands.append(u.copy())
            energy+=(u+.01)**2/8
        np.subtract(x,mean[:,None],out=z)
        np.tanh(z,out=a)
        Q=np.einsum('ij,ij->i',a,a)/N
        if t>0:integral+=Q/H
        np.tanh(x,out=a)
        a*=-.33
        a-=.8*x
        a-=.4*z
        a+=(u+.06+.15*Q)[:,None]
        a/=H
        a+=sigma*dw[t]+sigma0*dc[t]
        x+=a
        mean=x.mean(axis=1)
        S=np.einsum('ij,ij->i',x,x)/N-mean**2
        np.maximum(peak,(x>=1).sum(axis=1),out=peak)
        np.maximum(stop,(S>=.15)|(np.abs(mean)>=.9),out=stop)
    integral+=(np.tanh(x-mean[:,None])**2).mean(axis=1)/H
    loss=(mean-.75)**2+.08*energy+.05*integral
    return np.array([peak,stop,miss,energy,loss,*commands])

def trial(i):
    rng=np.random.Generator(np.random.PCG64([24122026,83,i]))
    dw=rng.standard_normal((1024,N))/32
    dc=rng.standard_normal(1024)/32
    return np.array([run(dw,dc),run(dw[::2]+dw[1::2],dc[::2]+dc[1::2])])

def report(data):
    for h,steps in enumerate([1024,512]):
        block=data[:,h]
        print(steps,'delivery energy loss hits lower% upper% stops paths_branch fallback_count peak_delta')
        for j,name in enumerate(labels):
            a=block[:,:,j]
            n=int((a[:,0]>=m).sum())
            lo,hi=binomtest(n,len(a)).proportion_ci(.95)
            peak=np.abs(a[:,5:]-block[:,5:,4*(j>=4)]).max()
            print(name,*[round(v,6) for v in (a[:,5:].mean(),a[:,3].mean(),a[:,4].mean())],n,
                  round(lo*100,3),round(hi*100,3),int(a[:,1].sum()),int((a[:,2]>0).sum()),int(a[:,2].sum()),round(peak,6))
            if j in [1,5]:
                assert peak<.07 or a[:,2].sum()>0
        for j in (2,6):
            delta=block[:,5:,j].mean(axis=1)-block[:,5:,j+1].mean(axis=1)
            print(labels[j],'minus protected',delta.mean(),delta.std(ddof=1)/np.sqrt(len(delta)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--paths',type=int,default=1000)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--output',default='paired.npz')
    p.add_argument('--read',action='store_true')
    args=p.parse_args()
    if args.read:
        report(np.load(args.output)['data'])
    else:
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init)as pool:
            results=[]
            for i,x in enumerate(pool.map(trial,range(args.paths)),1):
                results.append(x)
                if i==5 or i%100==0 or i==args.paths:
                    print(i,time.perf_counter()-start,flush=True)
                    np.savez_compressed(args.output,data=np.array(results),labels=labels)
        report(np.array(results))
