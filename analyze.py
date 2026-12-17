from pathlib import Path
import numpy as np
import pandas as pd
from experiment import ROOT, days, real_data
from janet import calibrate, intervals
from argparse import ArgumentParser

def verify(folder):
    df=pd.read_csv(folder/'runs.csv')
    keys=['dataset','method','H','alpha','K']
    metrics=['coverage','joint','point','width']
    assert not df.duplicated(keys+['repeat']).any()
    assert np.isfinite(df[metrics]).all().all() and (df.width>0).all()
    assert (df.joint<=df.point+1e-10).all() and (df.joint<=df.coverage+1e-10).all()
    g=df.groupby(keys)
    s=pd.read_csv(folder/'summary.csv').set_index(keys).sort_index()
    np.testing.assert_allclose(s[metrics],g[metrics].mean())
    np.testing.assert_allclose(s[[c+'_sd' for c in metrics]],g[metrics].std())
    np.testing.assert_equal(s.repeats.values,g.size().values)
    a=df[df.method.str.startswith('JANET')].pivot(index=['dataset','method','repeat','H','alpha'],columns='K',values='width')
    assert (a[1]>=a[2]).all() and (a[2]>=a[3]).all()
    ref=pd.read_csv(ROOT/'data/reference.csv')
    merged=ref.merge(s.reset_index().query("dataset=='single' and alpha==0.1"),on=['method','H','K'],suffixes=('_paper','_our'),validate='1:1')
    assert len(merged)==24
    merged['delta_pp']=100*merged.coverage-merged.coverage_pct
    merged['delta_width']=merged.width_our-merged.width_paper
    merged.to_csv(folder/'comparison.csv',index=False)
    print(len(df),'runs/parameter combinations;',len(s),'summary rows')
    print('mean absolute differences',merged[['delta_pp','delta_width']].abs().mean())
    print('mean signed differences',merged[['delta_pp','delta_width']].mean())
    data=days()
    floors=0
    for i in range(50):
        (y,f,sc,n),ids=real_data(data,i)
        floors+=int((sc['JANET']<=1e-6*sc['JANET*']).sum())
        if i: continue
        a=sc['JANET']
        day=pd.DataFrame(dict(hour=np.arange(12,24),truth=y[n],pred=f[n],scale=a[n],z=abs(y[n]-f[n])/a[n]))
        for k in (1,2,3):
            q=calibrate(y[:n],f[:n],a[:n],k)
            lo,hi=intervals(f[n],a[n],q)
            day[f'q{k}']=q
            day[f'lo{k}']=lo
            day[f'hi{k}']=hi
            day[f'miss{k}']=(y[n]<lo)|(y[n]>hi)
        day.to_csv(folder/'day.csv',index=False)
    print(floors,'floor applications on 50 splits')
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    verify(p.parse_args().out)
