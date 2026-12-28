"""Exercise the seven-bit rule with two terminal full requests.
Run python -B test_history_paths.py 4. Uses check_history.py and NumPy.
These Euler checks exercise both branches of the implementation.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from check_history import R, BP, U, GRIDS, govern


def simulate(dw, common, delayed):
    N = 8192
    nsteps, c, idx, j = len(common), 0., 0, 0
    x = np.zeros((2, N))
    req = [0.]*4 + [U]*4 if delayed else [0.]*5 + [.8, U, U]
    first = np.zeros(2)
    old, upward, peak = 0., 0., 0.
    mean, q = np.zeros(2), np.zeros(2)
    active = True
    for i, dz in enumerate(common):
        if i % (nsteps//8) == 0:
            b = .81-.4*mean
            active &= .4492 <= b[0] <= BP
            assert GRIDS[j][idx] <= old+2e-13
            u, nxt = govern(j,idx,b[0],req[j])
            assert 0 <= u <= min(req[j], max(0., b[0]+old))+2e-13
            if j == 6 and idx >= 64 and b[0] >= 0 and R*(GRIDS[6][idx]+b[0]-req[j]) < R*U:
                upward = 1.
            old = R*max(0.,old+b[0]-u)
            v = min(req[j],max(0.,b[1]+c))
            c = R*max(0.,c+b[1]-v)
            applied = np.array([u,v])
            first += applied/8
            if active:
                peak = max(peak,abs(u-v))
                assert peak < .06989
            idx,j = nxt,j+1
        t = np.tanh(x)
        drift = (applied+.15*q)[:,None]-.8*x-.4*(x-mean[:,None])-t*(.5+.2*t*t)
        x += drift/nsteps+(.513189*dw[i]+.209030*dz)
        mean = x.mean(axis=1)
        q = (np.tanh(x-mean[:,None])**2).mean(axis=1)
    return *first,peak,float(active),upward


def trial(seed):
    gen = np.random.Generator(np.random.PCG64([15122026,1,seed]))
    dw = gen.standard_normal((1024,8192))/32
    dc = gen.standard_normal(1024)/32
    meshes = [(dw,dc),(dw[::2]+dw[1::2],dc[::2]+dc[1::2])]
    return np.array([[simulate(w,c,d) for w,c in meshes] for d in (True,False)])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        data = np.stack(list(pool.map(trial,range(64))))
    for i,description in enumerate(('delayed','terminal')):
        for j,steps in enumerate((1024,512)):
            block = data[:,i,j,:]
            print(description,steps,'seven-bit mean, reference mean, peak, in range, upward updates',
                  *block[:,:2].mean(axis=0),block[:,2].max(),*block[:,3:].sum(axis=0))
    assert round(data[:,0,0,1].mean(),5) == .56302
    assert np.all(data[:,:,:,3] == 1.)
    assert np.all(data[:,0,:,4] == 0.) and np.all(data[:,1,:,4] == 1.)
    peaks = data[:,:,:,2].max(axis=0)
    assert np.all(np.round(peaks[:,0],5) == [.05839,.04807])
    assert np.all(np.abs(peaks[:,0]-peaks[:,1]) < .0001)
    print('All path checks passed.')
