"""Reproduce the two JANET variants on AR(2) and pedestrian counts."""
from pathlib import Path
from fractions import Fraction
import argparse, csv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from janet import fit_scales, quantile, standardize, intervals

ROOT=Path(__file__).resolve().parent
SEED=20250623
HORIZONS=(6,12,18,24)
ALPHAS=(.1,.2,.3)
K=(1,2,3)


def simulate(rng, n, length):
    """Independent paths of a stationary AR(2) after dropping 80 burn-in steps."""
    v=rng.normal(size=(length+80,n))
    for t in range(2,len(v)):
        v[t]+=1.25*v[t-1]-.75*v[t-2]
    return v[80:].T


def predict(train, future_x, hmax):
    """Least squares AR(2) on all histories in train. Recursive forecasts."""
    abc=windows(train,3,axis=1).reshape(-1,3)
    b,a=np.linalg.lstsq(abc[:,:2],abc[:,2],rcond=None)[0]
    prev,cur=future_x[:,-2],future_x[:,-1]
    result=[]
    for _ in range(hmax):
        prev,cur=cur,a*cur+b*prev
        result.append(cur)
    return np.column_stack(result)


def ar_data(seed, single):
    rng=np.random.default_rng([SEED,int(single),seed])
    if single:
        # One history. Training, calibration and target occupy disjoint times.
        v=simulate(rng,1,600+479+24)[0]
        train=v[:600]
        cal=v[600:1079]
        tr=windows(train,30)
        # One 6+24 window per cyclic shift, block length 1; never wrap test data.
        ca=windows(np.r_[cal, cal[:29]],30)
        all_rows=np.vstack((tr,ca,v[-30:]))
        fit=train[None,:]
    else:
        all_rows=simulate(rng,500+479+100,30)
        tr=all_rows[:500]
        fit=tr
    x,y=all_rows[:,:6],all_rows[:,6:]
    f=predict(fit,x,24)
    n=len(tr)
    scales=fit_scales(x[:n],y[:n]-f[:n],x[n:])
    return y[n:],f[n:],scales,479


def days():
    values=[]
    for split in ('TRAIN','TEST'):
        data=(ROOT/'data'/f'Chinatown_{split}.ts').read_text(encoding='utf-8-sig').splitlines()
        for row in data[data.index('@data')+1:]:
            if row.strip():
                values.append([float(v) for v in row.split(':')[0].split(',')])
    x=np.array(values)
    assert x.shape==(363,24) and np.isfinite(x).all()
    return x


def real_data(data,seed):
    """Use whole days. 120 train, 119 calibration, 124 evaluation."""
    rng=np.random.default_rng([SEED,2,seed])
    order=rng.permutation(len(data))
    x,y=np.split(data[order],2,axis=1)
    xs=(x-x[:120].mean(0))/x[:120].std(0)
    avg=y[:120].mean(0)
    w=np.linalg.solve(xs[:120].T@xs[:120]+10*np.eye(12),xs[:120].T@(y[:120]-avg))
    f=avg+xs@w
    scales=fit_scales(x[:120],y[:120]-f[:120],x[120:])
    return (y[120:],f[120:],scales,119), order[239:]


def evaluate(data,horizons,levels):
    y,f,scales,n=data
    for h in horizons:
        for model,s in scales.items():
            z=standardize(y[:n,:h],f[:n,:h],s[:n,:h])
            # Three K-th largest values for every calibration trajectory.
            scores=np.sort(z,axis=1)[:,-1:-4:-1]
            for alpha in levels:
                thresholds=quantile(scores,alpha)
                for k,q in zip(K,thresholds):
                    yield measure(model,h,alpha,k,q,y[n:,:h],f[n:,:h],s[n:,:h])
        # Ordinary coordinatewise split CP and its Bonferroni version.
        err=abs(y[:n,:h]-f[:n,:h])
        for alpha in levels:
            for model,p in [('Point',alpha),('Bonferroni',Fraction(str(alpha))/h)]:
                q=quantile(err,p)
                yield measure(model,h,alpha,1,q,y[n:,:h],f[n:,:h],np.ones_like(y[n:,:h]))


def measure(model,h,alpha,k,q,y,f,s):
    lo,hi=intervals(f,s,q)
    misses=(y<lo)|(y>hi)
    count=misses.sum(1)
    width=np.exp(np.log(hi-lo).mean(1)).mean()
    return (model,h,alpha,k,(count<k).mean(),(count==0).mean(),
            1-misses.mean(),width)


def export(path,header,rows):
    with path.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def run(out,reps=1000,real_reps=50):
    out.mkdir(exist_ok=True,parents=True)
    table={}
    real=days()
    with (out/'runs.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        keycols=['dataset','method','H','alpha','K']
        metrics=['coverage','joint','point','width']
        writer.writerow(['repeat']+keycols+metrics)
        for setting in ['independent','single','Chinatown']:
            for r in range(real_reps if setting=='Chinatown' else reps):
                if setting=='Chinatown':
                    data,ids=real_data(real,r)
                    hs,levels=(12,),(.1,)
                    if r==0:
                        np.savez(out/'example.npz',y=data[0],pred=data[1],
                                 fixed=data[2]['JANET*'],adaptive=data[2]['JANET'],
                                 n=data[3],ids=ids)
                else:
                    data=ar_data(r,setting=='single')
                    hs,levels=HORIZONS,ALPHAS
                for m,h,a,k,*v in evaluate(data,hs,levels):
                    key=(setting,m,h,a,k)
                    writer.writerow([r,*key,*v])
                    table.setdefault(key,[]).append(v)
            print(setting,'done',flush=True)
    rows=[]
    for key,vals in table.items():
        a=np.array(vals)
        rows.append([*key,len(a),*a.mean(0),*a.std(0,ddof=1)])
    export(out/'summary.csv',keycols+['repeats']+metrics+[m+'_sd' for m in metrics],rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--reps',type=int,default=1000)
    args=p.parse_args()
    if args.reps<2: p.error('Choose at least two repetitions')
    run(args.out,args.reps)
