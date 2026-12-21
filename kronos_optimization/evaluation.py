import numpy as np
import pandas as pd
from .engine import Engine, market, origins, write
from .stages import actual, forecasts, metrics, log


def disjoint(idx,h):
    last = -1
    mask = []
    for i in idx:
        mask.append(i>=last)
        if i>=last:
            last=i+h
    return np.array(mask)


def regimes(close,dev,idx):
    r = close.pct_change()
    vol = r.rolling(20).std()
    trend = close.diff(60).abs()/close.diff().abs().rolling(60).sum()
    high = vol.iloc[idx].values>vol.loc[slice(*dev)].median()
    bull = close.diff(60).iloc[idx].values>0
    moving = trend.iloc[idx].values>trend.loc[slice(*dev)].median()
    return dict(high_vol=high,low_vol=~high,bull=bull,bear=~bull,trending=moving,ranging=~moving)


def references(close,idx):
    trailing = np.stack([close.pct_change(h).values for h in range(1,16)],axis=1)
    return dict(zero=np.zeros((1,len(idx),15)),momentum=trailing[idx][None],
                historical_mean=pd.DataFrame(trailing).expanding().mean().values[idx][None])


def intervals(y,f,ref):
    d = ((y-f)**2).mean(0)-((y-ref)**2).mean(0)
    rng = np.random.default_rng(42)
    rows = []
    for j in range(15):
        b = max(5,j+1)
        n = len(y)
        starts = rng.integers(n,size=(2000,(n+b-1)//b))
        ix = (starts[:,:,None]+np.arange(b)).reshape(2000,-1)[:,:n]%n
        lo,hi = np.quantile(d[ix,j].mean(1),[.025,.975])
        rows.append(dict(h=j+1,block=b,delta_mse=d[:,j].mean(),low=lo,high=hi))
    return pd.DataFrame(rows)


def evaluate(e,c,out,winners,split):
    idx = origins('SPY',c['periods'][split],c['validation_origins'] if split=='validation' else None)
    y,price = actual('SPY',idx)
    x = market('SPY')[0]
    h = c['forecast']['evaluation_horizons']
    base = c['baseline']
    fs = references(x.close,idx)
    for name,p in dict(original=base,paper=dict(base,sample_count=10),**winners).items():
        fs[name] = forecasts(e,c,'SPY',idx,p)
        log(out,f'{split} {name} forecasts on {len(idx)} origins')
    cpu = Engine('cpu',1)
    cpu.deadline = e.deadline
    try:
        fs['pilot_cpu42'] = cpu.predict('SPY',idx,base,42)[None]
    finally:
        e.calls.extend(dict(row,device='cpu') for row in cpu.calls)
    masks = regimes(x.close,c['periods']['development'],idx)
    all_rows,by_regime,ci = [],[],[]
    np.savez_compressed(out/(split+'_predictions.npz'),dates=x.index[idx].values,actual=y,**fs)
    for name,f in fs.items():
        m = metrics(y,price,f,h).assign(method=name,sample='all')
        sizes = []
        separate = []
        for j in range(1,16):
            take = disjoint(idx,j)
            sizes.append(take.sum())
            row = metrics(y[take],price[take],f[:,take],h).iloc[[j-1]].copy()
            row['objective']=np.nan
            separate.append(row)
        non = pd.concat(separate).assign(method=name,sample='disjoint',nonoverlap=sizes)
        non['objective']=non[non.h.isin(h)].normalized_loss.mean()
        all_rows.extend([m.assign(nonoverlap=sizes),non])
        if split=='holdout':
            for label,mask in masks.items():
                if mask.sum()>=2:
                    by_regime.append(metrics(y[mask],price[mask],f[:,mask],h).assign(
                        method=name,regime=label,nonoverlap=[disjoint(idx[mask],j).sum() for j in range(1,16)]))
            for ref in ['zero','original']:
                ci.append(intervals(y,f,fs[ref]).assign(method=name,reference=ref))
    if by_regime:
        pd.concat(by_regime).to_csv(out/'regime_metrics.csv',index=False)
        pd.concat(ci).to_csv(out/'paired_intervals.csv',index=False)
    table = pd.concat(all_rows)
    print(table[table.h==1][['method','sample','n','objective']].to_string(index=False))
    table.to_csv(out/(split+'_metrics.csv'),index=False)


def predict(e,c,out,winners):
    x,quoted,calendar,_ = market('SPY')
    i = len(x)-1
    table = pd.DataFrame(dict(origin=x.index[i],session=calendar[i+1:i+16],current=quoted.iloc[i]))
    for name,p in dict(original=c['baseline'],**winners).items():
        r = e.predict('SPY',np.array([i]),p,c['generation_seed'])[0]
        table[name+'_return'] = r
        table[name+'_close'] = quoted.iloc[i]*(1+r)
    table.to_csv(out/'spy_forecast.csv',index=False)
    table.to_csv(out/f'spy_forecast_{x.index[i]:%Y-%m-%d}.csv',index=False)
    print(table.iloc[[0,-1]].to_string(index=False))
