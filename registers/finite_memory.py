"""Independent paired check for group B. Requires Python 3.12, NumPy 2.5.2.
Run 'python -B finite_memory.py 3'. No simulation files are required as input.
The last argument specifies the number of processes. All data are synthetic.
"""
import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import stdev
import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
LABELS = [str(b) for b in BITS] + ["full", "time_cap"]
N, J, U, RHO, V = 8192, 8, 1.5, 0.79, 0.810
BMAX = V + 0.4 * (0.9 + 0.002)
RANGE = RHO * BMAX / (1 - RHO)
LEVELS = np.array([2**b for b in BITS])
WIDTH = RANGE / LEVELS
SCORES = ["delivery", "terminal_mse", "energy", "loss", "terminal_mean"]


def simulate(dw, db):
    steps, h = len(db), 1.0 / len(db)
    c = np.zeros(len(LABELS))
    mean, energy, q, running = np.zeros((4, len(LABELS)))
    x = np.zeros((len(LABELS), N))
    cmds = []
    shadow = np.zeros(len(BITS))
    replay = np.zeros(len(BITS))
    max_gap = np.zeros(len(BITS))
    eligible = np.ones(len(BITS), dtype=bool)
    qsel = slice(0, len(BITS))
    for i, common in enumerate(db):
        if i % (steps//J) == 0:
            j = len(cmds)
            request = U if j >= 4 else 0.0
            limit = V - 0.4 * (mean - 0.002)
            u = np.minimum(request, np.clip(limit + c, 0, U))
            u[-1] = min(request, U if j < 2 else 0.30)
            cmds.append(u.copy())
            # For each quantized trajectory, replay the full rule on its own readings.
            nominal = limit[qsel]
            eligible &= (nominal >= 0) & (nominal <= BMAX)
            assert (c[qsel] <= shadow + 1e-12).all()
            u_replay = np.minimum(request, np.clip(nominal + replay, 0, U))
            gap = u_replay-u[qsel]
            bound = WIDTH*(1-RHO**j)/(1-RHO)
            assert (gap >= -1e-12).all() and (gap[eligible] <= bound[eligible]+1e-12).all()
            max_gap = np.maximum(gap, max_gap)
            shadow = RHO * np.maximum(0.0, shadow + nominal - u[qsel])
            replay = RHO * np.maximum(0.0, replay + nominal - u_replay)
            c = RHO * np.maximum(0.0, c + limit - u)
            c[qsel] = WIDTH * np.minimum(LEVELS-1, np.floor(c[qsel]/WIDTH))
            c[-1] = 0.0
            applied = u + 0.01
        delta = x - mean[:,None]
        t = np.tanh(x)
        drift = (applied + 0.05 + 0.15*q)[:,None] - 0.8*x - 0.4*delta - t*(0.5+0.2*t*t)
        x += h*drift + (0.513189*dw[i]+0.209030*common)
        mean = x.mean(axis=1)
        q = (np.tanh(x-mean[:,None])**2).mean(axis=1)
        running += h*q
        energy += h*applied**2
    terminal = (mean-0.75)**2
    loss = terminal + 0.08*energy + 0.05*running
    cmd = np.stack(cmds)
    return np.vstack([cmd.mean(axis=0), terminal, energy, loss, mean, cmd]), max_gap, eligible


def run(i):
    gen = np.random.Generator(np.random.PCG64([15122026,1,i]))
    dw = gen.standard_normal((1024,N))/32
    db = gen.standard_normal(1024)/32
    check = hashlib.sha256(dw.tobytes())
    check.update(db.tobytes())
    return check.hexdigest(), simulate(dw,db), simulate(dw[::2]+dw[1::2],db[::2]+db[1::2])


def report(trials):
    with (HERE/"finite_memory.csv").open("w", newline="", encoding="ascii") as file:
        wr = csv.writer(file,lineterminator="\n")
        wr.writerow(["steps","bits",*SCORES, *["u"+str(i) for i in range(J)],
                     "paired_loss_minus_full_sd","paired_loss_minus_full_mean",
                     "max_replay_gap","eligible_paths"])
        for col,steps in enumerate((1024,512),1):
            values=np.stack([row[col][0] for row in trials])
            deviations=np.stack([row[col][1] for row in trials])
            eligible=np.stack([row[col][2] for row in trials])
            means=values.mean(axis=0)
            for b,label in enumerate(LABELS):
                diff=values[:,3,b]-values[:,3,-2]
                extras=([deviations[:,b].max(),eligible[:,b].sum()] if b<len(BITS) else ["",""])
                wr.writerow([steps,label,*means[:,b],stdev(diff),diff.mean(),*extras])
    (HERE/"group_B_inputs.txt").write_bytes(("\n".join(x[0] for x in trials)+"\n").encode())
    print("Checked the replay estimate for all eligible prefixes on both meshes.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable validation by running without -O.")
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 2) as pool:
        report(list(pool.map(run,range(64))))
