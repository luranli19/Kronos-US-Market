"""Archive fixed-seed forward forecasts before the first target session opens."""
import argparse
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yaml
from compare_checkpoints import ROOT, HOME, Engine, market, read, sha, write, record, log
from kronos_optimization.stages import actual, metrics


def score_matured():
    plan = read(ROOT/'protocol.json')
    frozen = read(ROOT/'frozen.json')
    x,_,cal,_ = market('SPY')
    names = [*plan['models'],'current_spy']
    frames,idx = [],[]
    for path in sorted((ROOT/'forward').glob('*/manifest.json')):
        meta = read(path)
        csv = path.with_name('returns.csv')
        if (meta['freeze']!=sha(frozen) or meta['csv_sha256']!=sha(csv.read_bytes())
                or pd.Timestamp(meta['utc'])>=pd.Timestamp(meta['target_open'])):
            raise ValueError(f'Invalid archive {path}')
        i = x.index.get_loc(pd.Timestamp(meta['origin']))
        f = pd.read_csv(csv)
        assert pd.DatetimeIndex(f.session).equals(cal[i+1:i+16])
        if i+15>=len(x):
            print(meta['origin'],'awaiting observations through',f.session.iloc[-1])
            continue
        idx.append(i)
        frames.append(f)
    if not idx:
        print('No mature prospective forecasts')
        return
    y,quotes = actual('SPY',np.array(idx))
    rows = []
    for name in names+['zero']:
        cols = ['zero'] if name=='zero' else [f'{name}_{s}' for s in plan['seeds']]
        predictions = np.stack([f[cols].values.T for f in frames],axis=1)
        rows.append(metrics(y,quotes,predictions,plan['horizons']).assign(model=name))
    pd.concat(rows).to_csv(ROOT/'forward'/f'scores_through_{x.index[idx[-1]]:%Y-%m-%d}.csv',index=False)


def archive():
    plan = read(ROOT/'protocol.json')
    frozen = read(ROOT/'frozen.json')
    if frozen['protocol']!=sha(plan):
        raise RuntimeError('Mismatched protocol')
    x,prices,_,digest = market('SPY')
    schedule = mcal.get_calendar('NYSE').schedule(plan['prospective_start'],'2027-06-30')
    dates = schedule.index
    i = len(x)-1
    now = pd.Timestamp.now(tz='UTC')
    if x.index[i]<dates[0]:
        if digest!=plan['inputs']:
            raise ValueError('Initial origin requires the study snapshot')
        offset = 0
    else:
        offset = dates.get_loc(x.index[i])+1
        if offset>plan['prospective_origins']:
            raise ValueError('Outside the reserved 60-origin period')
    target = dates[offset:offset+15]
    folder = ROOT/'forward'/str(x.index[i].date())
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'manifest.json').exists():
        print('Already archived',folder)
        return
    if now>=schedule.market_open.iloc[offset]:
        raise ValueError('Next target already opened. Do not backfill a prospective forecast.')
    engine = Engine('cuda',600)
    deployed = yaml.safe_load((HOME/'configs/kronos_spy_optimized.yaml').read_text())['parameters']
    settings = dict(frozen['configs'],current_spy=deployed)
    frame = pd.DataFrame(dict(session=target,zero=0.0))
    for name,p in settings.items():
        for s in plan['seeds']:
            frame[f'{name}_{s}'] = engine.predict('SPY',np.array([i]),p,s)[0]
    saved = pd.Timestamp.now(tz='UTC')
    if saved>=schedule.market_open.iloc[offset]:
        raise ValueError('Forecast missed the pre-open cutoff')
    frame.to_csv(folder/'returns.csv',index=False)
    record(engine,ROOT)
    write(folder/'manifest.json',dict(utc=saved.isoformat(),freeze=sha(frozen),inputs=digest,
          origin=str(x.index[i].date()),close=float(prices.iloc[i]),calls=engine.calls,
          target_open=schedule.market_open.iloc[offset].isoformat(),
          csv_sha256=sha((folder/'returns.csv').read_bytes())))
    log(ROOT,f'Forward returns saved for {x.index[i].date()}, targets {target[0].date()} to {target[-1].date()}')
    print(folder)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--score',action='store_true')
    if parser.parse_args().score:
        score_matured()
    else:
        archive()
