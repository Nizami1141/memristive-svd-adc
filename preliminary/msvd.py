"""Python reconstruction of MSVD with SREA and a separate ADC policy experiment.

Run: python msvd.py --trials 100 --jobs 4
Requires Python >=3.10, NumPy and the accompanying matrices.npz.
Based on Ding et al., github.com/Dchenc12/memristive_svd (1594ed9).
New implementation and policy experiment, not the missing original Python run.
See README.md, NOTICE.txt and LICENSE for provenance, differences and definitions.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"  # one BLAS thread per worker
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WR, RD, REPS = .35, .30, 4        # microSiemens, microSiemens, VPR copies
DIV = np.array([2, 5])
GAIN = 30.0 / (2**DIV - 1)
WEIGHT = np.array([32., 1.])
CAPS = np.array([8, 9, 10, 11, 12, 9, 10, 11, 12])
POLICIES = ['8', '9', '10', '11', '12', '8to9', '8to10', '8to11', '8to12']
LIMIT, SWITCH, STEP, RQ, FAIL = 60, .06, .015, .001, .05
NAMES = ['Iris', 'Camera', 'Cancer', 'Digits', 'Synthetic', 'CancerZ']
REF_MATLAB = np.array([24.9202, 5.9107, 3.4038])  # one README run, SREA
RNG_SEED = 2

def load_data():
    with np.load(ROOT/'matrices.npz', allow_pickle=False) as f:
        x = {k:f[k].astype(float) for k in f.files}
    x['Digits'] -= x['Digits'].mean(axis=0)
    x['Camera'] /= 255.
    c = x['Cancer']
    x['CancerZ'] = (c-c.mean(0))/c.std(0)
    rng = np.random.default_rng(2026)
    u = np.linalg.qr(rng.normal(size=(128,32)))[0]
    v = np.linalg.qr(rng.normal(size=(32,32)))[0]
    x['Synthetic'] = (u * np.geomspace(1.,.01,32)) @ v.T
    return x

def unit(x):
    n = np.linalg.norm(x, axis=0, keepdims=True)
    if not np.all(n > 0):
        raise ArithmeticError('Zero or invalid iterate')
    return x/n

def program(a, scale, rng, reps=1, wr=WR):
    """Differential pair per cell per DPM slice. Last two axes are rows, columns."""
    mag = np.minimum(np.floor(abs(a)*scale+.5),127)
    p = np.stack([mag//32, mag%32])*np.sign(a)*GAIN[:,None,None]
    ideal = np.stack((np.maximum(p,0), np.maximum(-p,0)))
    return np.maximum(0,ideal[:,None]+rng.uniform(-wr,wr,(2,reps,*p.shape)))

def read(g, rng, rd=RD):
    """Return the read differential conductance in units of one slice LSB."""
    val = np.maximum(0, g+rng.normal(0,rd,g.shape))
    return (val[0]-val[1])/GAIN[None,:,None,None]

def planes(y, bits, fraction=0):
    """Sign-magnitude bit planes. On overflow retain the leading bits as in quantV_."""
    mag = abs(y)
    mx = mag.max(axis=0)
    width = np.maximum(bits,np.ceil(np.log2(np.maximum(1,mx))).astype(int))
    raw = np.minimum(np.floor(mag*2.**fraction+.5),2.**width-1).astype(np.int64)
    offset = width-bits
    pos = np.arange(bits)
    binary = ((raw[:,:,None] >> (pos+offset[:,None])) & 1)*np.sign(y)[:,:,None]
    return binary.reshape(len(y),-1), 2.**(pos+offset[:,None])

def adc_bits(n, caps):
    return np.minimum(DIV+int(np.ceil(np.log2(n))), np.asarray(caps)[:,None])

def product(g, y, caps, bits=8, fraction=0):
    """Columns = simultaneous policies. Pulse voltage cancels against ADC step.
    ADC.m clips magnitude to full scale and restores removed bits by a left shift.
    The cap replaces the default max_adc_bit, not the full-scale parameter.
    """
    n, k = y.shape
    raw, weights = planes(y,bits,fraction)
    full = DIV+int(np.ceil(np.log2(n)))
    used = adc_bits(n,caps)
    levels = 2.**full-1
    factor = ((2.**used-1)/levels).T[None,:,None,:,None]
    restore = 2.**(full-used)
    z = (g @ raw).reshape(g.shape[0],2,g.shape[2],k,bits)
    q = np.sign(z)*np.floor(np.minimum(abs(z),levels[None,:,None,None,None])*factor+.5)
    return np.einsum('rsokb,kb,ks,s->ok',q,weights,restore,WEIGHT,optimize=False)/len(g)

def gram(g,v,caps,scale,prev=None,d=None,rng=None):
    """MSVD action in physical units, including noisy deflation when requested."""
    shift = 2.**(6+int(np.ceil(np.log2(len(v)))))
    h = product(g,v,caps,8,8)/shift
    w = product(g.swapaxes(-1,-2),h,caps)
    if prev is not None:
        p = product(read(prev,rng),v,caps,8,8)/shift
        back = read(prev,rng).swapaxes(-1,-2)
        w += product(back,-d[:,None]*p,caps,14)*(scale/128.)**2
    return w * shift/(256*scale**2)

def iris_check(a,seed):
    """Three components, upstream 20-step cap and absolute 0.1 eigenvalue test."""
    rng = np.random.default_rng(seed)
    scale = 127./abs(a).max()
    cells = program(a,scale,rng)
    prev, d, lam = None, [], 0.
    truth = np.linalg.svd(a,compute_uv=False)
    rows = []
    for j in range(3):
        v = unit(rng.random((a.shape[1],1)))
        for t in range(1,21):
            g = read(cells,rng)
            def action(v):
                return gram(g,v,[12],scale,prev,np.array(d),rng)
            v = unit(action(v))
            old, lam = lam, (v.T @ action(v)).item()
            if abs(lam-old)<.1:
                break
        s = np.sqrt(max(0,lam))
        d.append(lam)
        rows.append(dict(seed=seed,component=j+1,steps=t,estimate=s,exact=truth[j],
                         matlab_example=REF_MATLAB[j],err_exact_pct=100*abs(s/truth[j]-1),
                         err_example_pct=100*abs(s/REF_MATLAB[j]-1)))
        if j<2:
            new = program(v.T,128,rng,REPS)
            prev = new if prev is None else np.concatenate((prev,new),axis=-2)
    return rows

def cost(m,n,b):
    """Two forward + two reverse passes per step, 8 planes each, 2 slices."""
    b = np.asarray(b).reshape(-1)
    def each(k):
        bits = adc_bits(k,b)
        return np.stack((bits.sum(1),(2.**bits-1).sum(1)),axis=1)
    return 16*(m*each(n)+n*each(m))

def consecutive(ok):
    return ok & np.vstack((np.zeros_like(ok[:1]),ok[:-1]))

def first(ok):
    return np.where(ok.any(0),ok.argmax(0)+1,len(ok))

def experiment(name,a,truth,seed):
    """Paired rank-one trajectories. Selection of stop times is causal."""
    rng = np.random.default_rng(seed)
    m,n = a.shape
    scale = 127./abs(a).max()
    cells = program(a,scale,rng)
    v = np.repeat(unit(rng.random((n,1))),len(CAPS),axis=1)
    late = np.arange(len(CAPS))<5
    rec = []
    for t in range(1,LIMIT+1):
        b = np.where(late,CAPS,8)
        g = read(cells,rng)
        v0 = v
        v = unit(gram(g,v,b,scale))
        lam = (v*gram(g,v,b,scale)).sum(axis=0)
        step = np.minimum(np.linalg.norm(v-v0,axis=0),np.linalg.norm(v+v0,axis=0))
        sin = np.sqrt(np.maximum(0.,1.-(truth[1] @ v)**2))
        rec.append((b,lam,step,sin))
        late |= (step<=SWITCH) | (t>=30)
    bits,rays,steps,angles = np.asarray(rec).transpose(1,0,2)
    high = bits==CAPS
    change = np.vstack((np.full(len(CAPS),np.inf),
                        abs(np.diff(rays,axis=0))/np.maximum(abs(rays[:-1]),1.e-15)))
    same = np.vstack((np.zeros_like(high[:1]),high[:-1])) & high
    stops = {'60':np.full(len(CAPS),LIMIT),
             'vector':first(consecutive(high & (steps<=STEP))),
             'rayleigh':first(consecutive(same & (change<=RQ)))}
    energy = cost(m,n,bits.ravel()).reshape(LIMIT,len(CAPS),2).cumsum(0)
    baseline = energy[-1,4]
    rows=[]
    for rule,ends in stops.items():
        for j,end in enumerate(ends):
            k = end-1
            e = energy[k,j]
            s = np.sqrt(max(0,rays[k,j]))
            err = angles[k,j]
            rows.append(dict(matrix=name,seed=seed,policy=POLICIES[j],rule=rule,
                steps=int(end),first_high=int(np.argmax(high[:,j]))+1,
                sin_angle=err,fail=int(err>FAIL),premature=int(end<LIMIT and err>FAIL),
                sigma=s,sigma_err_pct=abs(s/truth[0]-1)*100,
                sar=e[0],flash=e[1],sar_gain=baseline[0]/e[0],flash_gain=baseline[1]/e[1]))
    return rows

def save(folder,filename,rows):
    with (folder/filename).open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r['matrix'],r['policy'],r['rule']),[]).append(r)
    out=[]
    for (name,p,rule),group in groups.items():
        def values(k):
            return np.array([r[k] for r in group])
        out.append(dict(matrix=name,policy=p,rule=rule,trials=len(group),
            median_steps=np.median(values('steps')),median_sin=np.median(values('sin_angle')),
            median_sigma_err_pct=np.median(values('sigma_err_pct')),
            fail_pct=100*values('fail').mean(),early_fail_pct=100*values('premature').mean(),
            limit_pct=100*(values('steps')==LIMIT).mean(),
            median_sar_gain=np.median(values('sar_gain')),
            median_flash_gain=np.median(values('flash_gain'))))
    return out

def initialize():
    global DATA, TRUTH
    DATA=load_data()
    TRUTH={}
    for name,a in DATA.items():
        _,s,vt=np.linalg.svd(a,full_matrices=False)
        TRUTH[name]=(s[0],vt[0],s)

def run_one(arg):
    name,seed=arg
    if name=='IrisCheck':
        return iris_check(DATA['Iris'],seed)
    return experiment(name,DATA[name],TRUTH[name],seed)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials',type=int,default=100)
    ap.add_argument('--seed',type=int,default=RNG_SEED)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--matrices',nargs='+',choices=NAMES,default=NAMES)
    args=ap.parse_args()
    if min(args.jobs,args.trials)<1 or args.seed<0:
        ap.error('Need positive trials and jobs and nonnegative seed')
    initialize()
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    print(f'NumPy {np.__version__}, {args.trials} trials starting at {args.seed}',flush=True)
    spectra=[]
    for name in args.matrices:
        s=TRUTH[name][2]
        m,n=DATA[name].shape
        spectra.append(dict(matrix=name,rows=m,cols=n,s1=s[0],s2=s[1],s3=s[2],ratio=(s[1]/s[0])**2))
    save(folder,'spectra.csv',spectra)
    seeds=range(args.seed,args.seed+args.trials)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=initialize) as pool:
        for name in ['IrisCheck',*args.matrices]:
            group=[r for trial in pool.map(run_one,[(name,i) for i in seeds]) for r in trial]
            if name=='IrisCheck':
                save(folder,'iris_check.csv',group)
                print('Iris, median absolute errors (%) vs exact:',
                      np.median(np.array([r['err_exact_pct'] for r in group]).reshape(-1,3),axis=0),flush=True)
            else:
                rows.extend(group)
                item=next(r for r in summary(group) if r['rule']=='vector' and r['policy']=='8to12')
                print(name,'8to12 vector:',item,flush=True)
    save(folder,'trials.csv',rows)
    save(folder,'summary.csv',summary(rows))

if __name__=='__main__':
    main()

