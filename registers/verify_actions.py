"""Implementation checks for the six-bit rule and the QP in vertex_mpc.py."""
import numpy as np
import sixbit as sb
import vertex_mpc as sim
from scipy.optimize import minimize

def check_actions():
    from fractions import Fraction as f
    rows=sb.construct()
    sim.init()
    rng=np.random.default_rng(60012)
    points=0
    for i,lev in enumerate(rows):
        for j,t in enumerate(lev):
            low=sb.lower[i]+sb.slope*t.q
            high=sb.upper[i]
            for b in (low-f(1,10**5),low,(low+high)/2,high,high+f(1,10**5)):
                ds=[0,sb.U,f(3,7)]
                if i<7:
                    for z in sb.grids[i+1]:
                        d=t.g+t.a+b-z/sb.hi
                        if 0<=d<=sb.U:
                            ds.extend((d-f(1,10**9),d,d+f(1,10**9)))
                for d in ds:
                    u,n=sb.command(rows,i,j,b,d)
                    assert 0<=u<=min(sb.U,max(0,d),b+t.q)
                    if i<7:
                        assert 0<=n<64
                        q=rows[i+1][n].q if n<len(rows[i+1]) else 0
                        assert q<=sb.lo*max(0,t.q+b-u)
                    points+=1
            for _ in range(10):
                b=f(int(rng.integers(3000001,13000000)),10**7)
                d=f(int(rng.integers(0,15000001)),10**7)
                u,n=sb.command(rows,i,j,b,d)
                x,y,_=sim.six(i,j,float(b),float(d))
                assert n==y and abs(x-float(u))<1e-11
    for i in (3,4):
        for b in (f(-9),f(0),f(1,20),f(3)):
            for d in (0,f(1,3),2):
                u,n=sb.command(rows,i,63,b,d)
                assert u==min(sb.U,d,max(0,b)) and n==(63 if i==3 else 0)
                x,y,_=sim.six(i,63,float(b),min(float(d),1.5))
                assert n==y and abs(float(u)-x)<1e-11
    print('Exact checks including both sides of breakpoints:',points)
    print('Floating-point cross checks off the grid:',10*sum(map(len,rows)))

def check_qps():
    tested=0
    worst=0
    for j,(z,B,A,_) in enumerate(sim.QPS):
        n=len(z)
        for measured in np.linspace(-.6,1.,37):
            bound=B-z*(measured+.002)
            for d in (.35,.9,1.5):
                u,fail=sim.mpc(j,measured,d)
                if min(bound)<0:
                    assert fail and u==0
                    continue
                assert not fail
                sol=minimize(lambda x:.5*sum((x-d)**2),np.zeros(n),method='SLSQP',
                      jac=lambda x:x-d,bounds=[(0.,d)]*n,
                      constraints={'type':'ineq','fun':lambda x:bound-A[:n]@x,'jac':lambda x:-A[:n]},
                      options={'ftol':1e-12,'maxiter':100})
                assert sol.success and abs(sol.x[0]-u)<1e-7
                worst=max(worst,abs(sol.x[0]-u))
                tested+=1
    print('QP solutions checked independently:',tested,'max difference',worst)

def check_data():
    """Reproduce the entries and paired effects in the boundary experiment."""
    from pathlib import Path
    path=Path(__file__).with_name('paired.npz')
    if not path.exists():
        print('Run vertex_mpc.py to enable the 1000-path results check.')
        return
    with np.load(path,allow_pickle=False) as z:
        assert list(z['labels'])==sim.labels
        data=z['data']
    assert data.shape==(1000,2,13,9) and np.isfinite(data).all()
    assert data[:,:,5:].min()>=0 and data[:,:,5:].max()<=1.5
    # Under full requests, u < U makes r * max(0, c + b - u) zero.
    # Starting from c=0, Pointwise therefore matches every command by induction.
    full=data[:,:,5:,sim.labels.index('full/exact')]
    assert full.shape==(1000,2,8) and np.all(full<sim.U)
    print('Persistent demand, commands strictly below U on both meshes',full.size)
    assert np.max(np.abs(((data[:,:,5:]+.01)**2).mean(axis=2)-data[:,:,3]))<1e-12
    for mesh,hits in [(0,[11,10,12,1,10,10,1,1,0]),(1,[10,10,12,1,10,10,1,1,0])]:
        block=data[:,mesh]
        assert np.array_equal((block[:,0]>=sim.m).sum(0),hits)
        assert np.max(block[:,2,[1,5]])==0
        for j in [1,5]:
            assert np.max(np.abs(block[:,5:,j]-block[:,5:,j-1]))<.07
    cmd=data[:,0,5:].mean(axis=1)
    assert np.array_equal(cmd.mean(0).round(5),[.70817,.70376,.96992,.70508,.55723,.55098,.66065,.54582,.37447])
    assert np.array_equal(data[:,0,4].mean(0).round(5),[.14274,.14338,.11899,.14296,.16531,.16636,.12518,.16166,.22053])
    assert np.array_equal((data[:,0,2]>0).sum(0),[0,0,52,13,0,0,2,2,0])
    for j in (2,6):
        diff=cmd[:,j]-cmd[:,j+1]
        print('MPC minus protected mean and paired SE',diff.mean(),diff.std(ddof=1)/np.sqrt(len(diff)))
    print('Six-bit delivery change in percent relative to pointwise, delayed greedy, persistent greedy')
    print([100*(cmd[:,j].mean()/cmd[:,k].mean()-1)for j,k in ((5,8),(5,4),(1,0))])
    print('Paired archive checks passed')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions.')
    check_qps()
    check_actions()
    check_data()
