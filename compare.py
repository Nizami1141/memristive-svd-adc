"""Aggregate the proposal experiment. Run python compare.py [folder]."""
import csv
from pathlib import Path
import sys
import proposal as p
import numpy as np

# Table II, listed in order FIX12, SCH8_12, FIXstar, SCHstar. Rayleigh in IV.C.
PAPER = {
'Iris':([1.25,.96,1.34,1.22],[4,0,6,3,1],[1,1.32,.74,.96],[10,10,9]),
'Camera':([1.84,1.28,1.84,1.31],[0,0,0,0,5],[1,.96,.24,.18],[9,9,9]),
'Cancer':([1.34,1.13,1.34,1.13],[10,8,10,8,18],[1,.84,1,.84],[12,12,12]),
'Digits':([7.77,5.48,5.98,6.32],[48,39,44,37,99],[1,.75,.53,.30],[10,9,10]),
'Synthetic':([2.43,1.10,24.04,1.19],[42,5,52,7,9],[1,.77,.40,.32],[9,8,8])}

def analyze(folder):
    p.initialize()
    out,sweep,iris,ratios=[],[],[],[]
    for name,(errs,fails,energies,stars) in PAPER.items():
        path=folder/(name+'.csv')
        if not path.exists():
            continue
        with path.open() as f:
            rows=list(csv.DictReader(f))
        def col(key,field):
            return np.array([float(r[field]) for r in rows if r['policy']==key])
        ref=np.median(col('REF','error'))
        s=p.TRUTH[name][0]
        rho=(s[1:4]/s[:3])**2
        ratios.append(dict(matrix=name,rho1=rho[0],rho2=rho[1],rho3=rho[2]))
        print(name, 'rho',np.round(rho,3),'reference',ref)
        for i,key in enumerate(('FIX12','SCH8_12','FIXstar','SCHstar','Rayleigh')):
            values=col(key,'error')
            assert len(values)==len(col('REF','error')) and np.all(np.isfinite(values))
            f=np.count_nonzero(values>10*ref)*100/len(values)
            e=np.median(values)/ref
            def ratio(k):
                return np.median(col(key,k))/np.median(col('FIX12',k))
            stop=np.median(col('REF','flash'))/np.median(col(key,'flash'))
            out.append(dict(matrix=name,policy=key,n=len(values),ref_median=ref,
                    median_error=np.median(values),relative_error=e,pdf_relative=errs[i] if i<4 else '',
                    fail_pct=f,pdf_fail_pct=fails[i],flash_vs_fix12=ratio('flash'),
                    pdf_flash=energies[i] if i<4 else '',sar_vs_fix12=ratio('sar'),
                    ref_over_policy_flash=stop))
            print(key,'err %.3f fail %.1f flash %.3f sar %.3f gain %.2f'%(e,f,ratio('flash'),ratio('sar'),stop))
        if name=='Iris':
            for i in range(3):
                x=col('Fig3','s'+str(i+1))
                a=p.FIG3[i]
                iris.append(dict(component=i+1,source_fig3a=a,pdf_python=[24.87,5.95,3.45][i],
                     rerun_mean=x.mean(),mean_diff_pct=100*abs(x.mean()/a-1),rerun_median=np.median(x),
                     median_diff_pct=100*abs(np.median(x)/a-1)))
            p.save(folder,'iris_validation.csv',iris)
        n=min(60,len(col('REF','error')))
        def med(key):
            return np.array([np.median(col(key,c)[:n]) for c in ('err1','err2','err3','error')])
        ratios_b=np.array([med('B'+str(b) if b<12 else 'REF')/med('REF') for b in p.SWEEP])
        for b,q in zip(p.SWEEP,ratios_b):
            sweep.append(dict(matrix=name,bits=b,trials=n,component1=q[0],component2=q[1],
                              component3=q[2],mean_error_ratio=q[3]))
        print('first b <= 1.5',np.array(p.SWEEP)[(ratios_b[:,:3]<=1.5).argmax(0)],'PDF',stars)
    p.save(folder,'comparison.csv',out)
    p.save(folder,'sweep.csv',sweep)
    p.save(folder,'ratios.csv',ratios)

if __name__=='__main__':
    analyze(Path(sys.argv[1]) if len(sys.argv)>1 else Path('rerun'))

