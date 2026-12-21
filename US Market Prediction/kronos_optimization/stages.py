import itertools
import time
import json
import numpy as np
import pandas as pd
from .engine import HOME, market, origins, write

STAGES = dict(zip(['sampling','lookback','temperature','top-p','model-comparison','top-k'],
                  ['sample_count','lookback','temperature','top_p','model','top_k']))
FILES = dict(sample_count='sampling_convergence',model='model_comparison')


def log(folder, msg):
    with (HOME/'EXPERIMENT_LOG.md').open('a',encoding='utf8') as f:
        f.write(f"\n- {pd.Timestamp.now(tz='UTC').isoformat()} | {folder.name} | {msg}\n")
    print(msg,flush=True)


def actual(asset, idx):
    x,price,*_ = market(asset)
    c = x.close.to_numpy()
    return c[idx[:,None]+np.arange(1,16)]/c[idx,None]-1, price.values[idx]


def loss(y,f):
    denom = np.mean(y*y,0)
    if np.any(denom==0):
        raise ValueError('Undefined zero-return loss ratio')
    return np.mean((y-f)**2,(0,1))/denom


def corr(a,b):
    a = a-a.mean(0)
    b = b-b.mean(0)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))


def metrics(y,price,f,horizons):
    err = f-y
    sd = f.std(0,ddof=1) if len(f)>1 else np.zeros_like(y)
    signs = np.sign(f)
    ratio = loss(y,f)
    score = ratio[np.array(horizons)-1].mean()
    agree = [np.mean(a==b,0) for a,b in itertools.combinations(signs,2)]
    recall = []
    for s in [-1,1]:
        mask = np.sign(y)==s
        with np.errstate(invalid='ignore',divide='ignore'):
            recall.append(((signs==s)*mask).mean(0).sum(0)/mask.sum(0))
    rank = lambda a: pd.DataFrame(a).rank().values
    return pd.DataFrame(dict(h=np.arange(1,16),n=len(y),seeds=len(f),objective=score,
        normalized_loss=ratio,r2=1-ratio,rmse=np.sqrt((err**2).mean((0,1))),
        mae=np.abs(err).mean((0,1)),price_rmse=np.sqrt(((err*price[:,None])**2).mean((0,1))),
        direction=(signs==np.sign(y)).mean((0,1)),balanced=np.mean(recall,0),
        pearson=np.mean([corr(y,a) for a in f],0),spearman=np.mean([corr(rank(y),rank(a)) for a in f],0),
        bias=err.mean((0,1)),dispersion=f.std(1).mean(0),seed_sd=sd.mean(0),
        close_sd=(sd*price[:,None]).mean(0),mcse=sd.mean(0)/np.sqrt(len(f)),
        agreement=np.mean(agree,0) if agree else np.nan,relative_sd=sd.mean(0)/np.sqrt((y*y).mean(0))))


def forecasts(engine,cfg,asset,idx,p):
    return np.stack([engine.predict(asset,idx,p,s) for s in cfg['diagnostics']['random_seeds']])


def record(engine,out):
    if engine.calls:
        path = out/'runtime_metrics.csv'
        frame = pd.DataFrame(engine.calls)
        if path.exists():
            frame = pd.concat([pd.read_csv(path),frame])
        if 'device' not in frame:
            frame['device']=engine.device
        frame['device']=frame.device.fillna(engine.device)
        frame.drop_duplicates('key').to_csv(path,index=False)


def sensitivity(engine,cfg,out,mode):
    p = cfg['baseline'].copy()
    h = cfg['forecast']['evaluation_horizons']
    n = cfg['origins']
    idx = np.concatenate([origins('SPY',cfg['periods'][s],n) for s in ['development','calibration']])
    for stage,key in STAGES.items():
        path = out/(stage+'.json')
        if path.exists():
            p.update(json.loads(path.read_text())['selected'])
            if stage==mode:
                return
            continue
        if mode not in ('sensitivity',stage):
            raise ValueError(f'Run {stage} first to keep the controlled settings fixed')
        rows = []

        def run(params):
            f = forecasts(engine,cfg,'SPY',idx,params)
            calls = pd.DataFrame(engine.calls[-len(f):])
            parts = []
            for split,sl in [('development',slice(0,n)),('calibration',slice(n,None))]:
                m = metrics(*actual('SPY',idx[sl]),f[:,sl],h)
                parts.append(m.assign(split=split,seconds=calls.seconds.sum(),
                                      peak_mib=calls.peak_cuda_mib.max(),**params))
            return pd.concat(parts)

        def rank(frame,col,split):
            a = frame[(frame.split==split)&frame.h.isin(h)].groupby(col).mean(numeric_only=True)
            score = a.objective
            if col=='sample_count':
                score = (score+a.relative_sd)[a.index<=cfg['sample_budget']]
            return score.sort_values().index.tolist()

        for v in cfg['search_space']['models' if key=='model' else key]:
            rows.append(run({**p,key:v}))
            frame = pd.concat(rows)
            frame.to_csv(out/(FILES.get(key,key+'_sensitivity')+'.csv'),index=False)
            log(out,f'{stage} {v} calibration loss {rows[-1].objective.iloc[-1]:.6f}')
        order = rank(frame,key,'calibration')
        dev = rank(frame,key,'development')
        if key=='top_k':
            order = order[:order.index(0)+1]
        pick = {key:order[0]}
        if key=='top_p':
            temps = out/'temperature.json'
            ts = json.loads(temps.read_text())['development'][:2] if temps.exists() else [p['temperature']]
            joint = pd.concat([run(dict(p,temperature=t,top_p=q)) for t,q in itertools.product(ts,dev[:2])])
            joint.to_csv(out/'joint.csv',index=False)
            winner = joint[joint.split=='calibration'].sort_values('objective').iloc[0]
            pick = {k:float(winner[k]) for k in ['temperature','top_p']}
            log(out,f'Joint grid {pick}, all combinations in joint.csv')
        record(engine,out)
        write(path,dict(fixed=p,selected=pick,ranking=order,development=dev))
        p.update(pick)
        log(out,f'{stage} selected {pick}')
        if stage==mode:
            break
