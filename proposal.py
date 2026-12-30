"""Python reconstruction of the November MSVD proposal. Read README.md for scope.
Based on Ding et al., github.com/Dchenc12/memristive_svd (1594ed9).
Python 3.12 and NumPy, run python proposal.py --jobs 8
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

def save(folder,filename,rows):
    with (folder/filename).open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

B_STAR = dict(Iris=10, Camera=9, Cancer=12, Digits=10, Synthetic=9)
FIG3 = np.array([24.79161573922104,5.9426753000178181,3.4757062936146683])
EPS, TAU = .01, .001
SWEEP = [5,6,7,8,9,10,11,12]

def initialize():
    global DATA,TRUTH
    with np.load(ROOT/'proposal.npz',allow_pickle=False) as f:
        DATA={key:f[key].astype(float) for key in f.files}
    for name in ('Camera','Digits','Cancer'):
        DATA[name]-=DATA[name].mean(0)
    DATA['Camera']/=255
    DATA['Cancer']/=DATA['Cancer'].std(0)
    rng=np.random.default_rng(2026)
    u=np.linalg.qr(rng.normal(size=(128,32)))[0]
    v=np.linalg.qr(rng.normal(size=(32,32)))[0]
    DATA['Synthetic']=(u*.85**np.arange(32))@v.T
    TRUTH={k:np.linalg.svd(x,full_matrices=False)[1:] for k,x in DATA.items()}

def vpr_mv(g,y,caps,bits,fraction):
    # One independently deflated matrix per controller. Batch over controllers.
    n,k=y.shape
    raw,w=planes(y,bits,fraction)
    full=DIV+int(np.ceil(np.log2(n)))
    used=adc_bits(n,caps)
    bound=2.**full-1
    factor=((2.**used-1)/bound)[:,None,:,None,None]
    z=g @ raw.reshape(n,k,bits).transpose(1,0,2)[:,None,None,:,:]
    q=np.sign(z)*np.floor(np.minimum(abs(z),bound[None,None,:,None,None])*factor+.5)
    return np.einsum('krsob,kb,ks,s->ok',q,w,2.**(full-used),WEIGHT)/REPS

def vpr_read(g,rng):
    # g: differential pair x policy x replicas x slices x outputs x inputs
    z=np.maximum(0,g+rng.normal(0,RD,(2,1,*g.shape[2:])))
    return (z[0]-z[1])/GAIN[None,None,:,None,None]

def vpr_write(v,rng):
    ideal=np.stack([program(col[None,:],128,rng,REPS,wr=0) for col in v.T],axis=1)
    return np.maximum(0,ideal+rng.uniform(-WR,WR,(2,1,*ideal.shape[2:])))

def action(g,x,b,scale,shift,prev,lam,rng):
    h=product(g,x,b,8,8)/shift
    w=product(g.swapaxes(-1,-2),h,b)
    if prev is not None:
        p=vpr_mv(vpr_read(prev,rng),x,b,8,8)/shift
        back=vpr_read(prev,rng).swapaxes(-1,-2)
        w+=vpr_mv(back,-lam*p,b,14,0)*(scale/128.)**2
    return w*shift/(256*scale**2)

def cost(m,n,j,b):
    # One iteration including a second operator application for Rayleigh estimation.
    def term(ins,outs,planes,copies):
        bits=adc_bits(ins,b)
        return 2*copies*outs*planes*np.stack(((2.**bits-1).sum(1),bits.sum(1)),axis=1)
    e=term(n,m,8,1)+term(m,n,8,1)
    if j:
        e+=term(n,j,8,REPS)+term(j,n,14,REPS)
    return e

def run(arg):
    name,seed,include_sweep=arg
    a=DATA[name]
    m,n=a.shape
    hi=B_STAR[name]
    configs=[('REF',12,12),('FIX12',12,12),('SCH8_12',8,12),
             ('FIXstar',hi,hi),('SCHstar',hi-4,hi),('Rayleigh',12,12)]
    if name=='Iris':
        configs.append(('Fig3',12,12))
    if include_sweep:
        configs.extend((f'B{b}',b,b) for b in SWEEP if b!=12)
    keys=[c[0] for c in configs]
    low,high=np.array([c[1:] for c in configs]).T
    k=len(keys)
    rng=np.random.default_rng(seed)
    scale=127/abs(a).max()
    shift=2.**(6+int(np.ceil(np.log2(n))))
    cells=program(a,scale,rng)
    truth=TRUTH[name][1]
    prev=None
    eigen=np.zeros((3,k))
    errors=np.zeros_like(eigen)
    energy=np.zeros((k,2))
    lengths=np.zeros((3,k),int)
    coarse=np.zeros_like(lengths)
    trace=[]
    for j in range(3):
        x=np.repeat(unit(rng.random((n,1))),k,axis=1)
        phase=low!=high
        age=np.zeros(k,int)
        done=np.zeros(k,bool)
        last_floor=np.zeros(k,bool)
        last_lam=np.zeros(k)
        steps=np.zeros((60,k))
        for t in range(60):
            b=np.where(phase,low,high)
            on=~done
            age+=on
            lengths[j]+=on
            coarse[j]+=on & phase
            energy+=cost(m,n,j,b)*on[:,None]
            g=read(cells,rng)
            def apply(y):
                return action(g,y,b,scale,shift,prev,eigen[:j],rng)
            new=unit(apply(x))
            lam=np.sum(new*apply(new),axis=0)
            delta=abs(lam-last_lam)/np.maximum(abs(lam),1.e-25)
            steps[t]=np.linalg.norm(new-x,axis=0)
            x[:,on]=new[:,on]
            eigen[j,on]=lam[on]
            last_lam=lam
            if name=='Digits' and j==0:
                trace.append((delta[0],np.arccos(np.clip(abs(truth[0]@x[:,0]),0,1))))
            if t<2:
                continue
            r=np.sqrt(steps[t]/np.maximum(steps[t-2],1.e-25))
            est=steps[t]*r/np.maximum(1-r,1.e-25)
            valid=age>=3
            floor=(r>=1)&valid
            fire=(valid & (r<1) & (est<np.where(phase,10*EPS,EPS))) | (floor & last_floor)
            last_floor=floor
            fire[0]=False
            fire[5]=delta[5]<TAU
            fire[6:]=False
            if name=='Iris':
                fire[6]=t==11
            flip=phase & fire & on
            done|=fire & ~phase
            phase[flip]=False
            age[flip]=0
            last_floor[flip]=False
        errors[j]=np.maximum(0,1-abs(truth[j]@x))
        if j<2:
            block=vpr_write(x,rng)
            prev=block if prev is None else np.concatenate((prev,block),axis=-2)
    rows=[]
    for i,key in enumerate(keys):
        row=dict(matrix=name,seed=seed,policy=key,error=errors[:,i].mean(),
                 flash=energy[i,0],sar=energy[i,1])
        for j in range(3):
            row.update({f'err{j+1}':errors[j,i],f's{j+1}':np.sqrt(max(0,eigen[j,i])),
                        f'iter{j+1}':lengths[j,i],f'low{j+1}':coarse[j,i]})
        rows.append(row)
    return rows,trace

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=6)
    ap.add_argument('--trials',type=int,default=100)
    ap.add_argument('--seed',type=int,default=2)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    ap.add_argument('--matrices',nargs='+',choices=list(B_STAR),default=['Iris','Digits','Camera','Cancer','Synthetic'])
    args=ap.parse_args()
    if min(args.jobs,args.trials)<1 or args.seed<0:
        ap.error('Use positive jobs and trials, nonnegative seed')
    initialize()
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=initialize) as pool:
        for name in args.matrices:
            data=list(pool.map(run,[(name,args.seed+i,i<60) for i in range(args.trials)]))
            rows=[row for trial,_ in data for row in trial]
            save(folder,name+'.csv',rows)
            print(name,flush=True)
            if name=='Digits':
                curves=np.median([trace for _,trace in data[:30]],axis=0)
                save(folder,'fig2.csv',[dict(step=i+1,delta=q,angle=a) for i,(q,a) in enumerate(curves)])
            if name=='Iris':
                print('Fig3 medians:',np.median([[r['s1'],r['s2'],r['s3']] for r in rows if r['policy']=='Fig3'],0),flush=True)
            ref=np.median([r['error'] for r in rows if r['policy']=='REF'])
            for key in ['FIX12','SCH8_12','FIXstar','SCHstar','Rayleigh']:
                e=np.array([r['error'] for r in rows if r['policy']==key])
                print(key,np.median(e)/ref,(e>10*ref).mean(),flush=True)
if __name__=='__main__':
    main()

