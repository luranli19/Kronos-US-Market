"""Matched SPY searches. Independent selection, no reuse of the locked holdout."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from kronos_optimization.engine import HOME, Engine, VERSION, REVISIONS, market, origins, sha, write
from kronos_optimization.stages import actual, metrics, log, record

ROOT = HOME/'optimization_results'/'checkpoint_comparison'
MODELS = ['Kronos-mini','Kronos-small','Kronos-base']
H = [1,3,5,10,15]
SEEDS = [42,123,456,789,2026]
VALID = ['2022-01-03','2025-09-30']
REPLAY = ['2026-04-01','2026-12-11']


def design():
    rng = np.random.default_rng(20261213)
    grid = []
    for length in [16,32,64,128]:
        for t in [.2,.4,.6,.8,1.,1.2]:
            grid.append(dict(lookback=length,temperature=t,top_k=0,
                             top_p=float(rng.choice([.5,.7,.8,.9,.95,1.]))))
            grid.append(dict(lookback=length,temperature=t,top_k=int(rng.choice([5,10,20,50,100])),top_p=1.))
    for t in [1.2,1.]:
        control = dict(lookback=64,temperature=t,top_k=50,top_p=1.)
        if control in grid:
            grid[grid.index(control)] = dict(control,top_k=20)
        grid.append(control)
    assert len(set(map(sha,grid)))==50
    return grid


def read(p):
    return json.loads(p.read_text())


def once(path,doc):
    if path.exists():
        if read(path)!=doc:
            raise RuntimeError(f'Frozen file mismatch {path}')
    else:
        write(path,doc)


def score(engine,stage,model,trial,p,idx,seeds):
    target = ROOT/stage/f'{model}-{trial:02d}.json'
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        return read(target)['row']
    forecasts = np.stack([engine.predict('SPY',idx,p,s) for s in seeds])
    table = metrics(*actual('SPY',idx),forecasts,H)
    calls = engine.calls[-len(seeds):]
    row = dict(trial=trial,**p,objective=float(table.objective.iloc[0]),
               seconds=sum(c['seconds'] for c in calls),seeds=len(seeds),dates=len(idx))
    table.to_csv(target.with_suffix('.csv'),index=False)
    write(target,dict(row=row,calls=calls))
    log(ROOT,f"{stage} {model} #{trial} loss {row['objective']:.6f}, {row['seconds']:.1f}s")
    return row


def search(engine):
    x,_,calendar,digest = market('SPY')
    grid = design()
    short = origins('SPY',VALID,12)
    full = origins('SPY',VALID,24)
    replay = origins('SPY',REPLAY,24)
    plan = dict(models=MODELS,grid=grid,horizons=H,seeds=SEEDS,screen_seeds=SEEDS[:2],
                screen_paths=10,final_paths=20,top=3,version=VERSION,revisions=REVISIONS,
                inputs=digest,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                validation=VALID,exploratory=REPLAY,prospective_start='2026-12-14',
                prospective_origins=60,dates={k:list(map(str,x.index[i])) for k,i in
                [('screen',short),('confirmation',full),('exploratory',replay)]})
    once(ROOT/'protocol.json',plan)
    all_rows = []
    for model in MODELS:
        for i,settings in enumerate(grid):
            p = dict(settings,model=model,sample_count=10)
            all_rows.append(score(engine,'screen',model,i,p,short,SEEDS[:2]))
            pd.DataFrame(all_rows).to_csv(ROOT/'trials.csv',index=False)
        record(engine,ROOT)
    results = []
    winners = {}
    for model in MODELS:
        best = sorted([r for r in all_rows if r['model']==model],key=lambda r:r['objective'])[:3]
        for r in best:
            i = r['trial']
            p = dict(grid[i],model=model,sample_count=20)
            results.append(score(engine,'confirmation',model,i,p,full,SEEDS))
            pd.DataFrame(results).to_csv(ROOT/'confirmation.csv',index=False)
        winner = min(results[-3:],key=lambda r:r['objective'])
        winners[model] = dict(grid[winner['trial']],model=model,sample_count=20)
    frozen = ROOT/'frozen.json'
    if not frozen.exists():
        write(frozen,dict(utc=pd.Timestamp.now(tz='UTC').isoformat(),configs=winners,protocol=sha(plan)))
        log(ROOT,f'Frozen before exploratory replay {winners}')
    if read(frozen)['configs']!=winners or read(frozen)['protocol']!=sha(plan):
        raise ValueError('Freeze mismatch')
    from checkpoint_report import evaluate
    evaluate(engine,ROOT,winners,replay)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds',type=int,default=2400)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    e = Engine('cuda',args.seconds)
    try:
        search(e)
    except Exception as exc:
        log(ROOT,f'Interrupted {exc}')
        raise
    finally:
        record(e,ROOT)
