"""Per-ticker daily optimization with a strictly later evaluation interval."""
from datetime import datetime
from pathlib import Path
import itertools
import random
import re
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import yaml

from prediction_spy import COLUMNS, load_history, load_parameters, load_predictor, parse_date
from kronos_optimization.engine import HOME, contexts, write, sha
from kronos_optimization.stages import loss, metrics

SETTINGS = yaml.safe_load((HOME/'configs/kronos_optimization.yaml').read_text(encoding='utf8'))
MODELS = SETTINGS['search_space']['models']
H = [1, 3, 5, 10, 15]
SEEDS = [42, 123]


def plan(dates, start, end, test_start, test_end, months, stride, warmup):
    """Select forecast origins whose entire 15-session target fits inside each interval."""
    start, end, test_start, test_end = map(pd.Timestamp, (start, end, test_start, test_end))
    if not start < end < test_start < test_end:
        raise ValueError('优化结束日必须早于独立回测开始日，且每段起始日须早于结束日。')
    if stride < 1 or months not in (0, 3, 6, 12, 36):
        raise ValueError('请检查窗口长度和采样间隔。')

    def indices(a,b):
        pos = np.flatnonzero((dates >= a) & (dates <= b))
        eligible = pos[:-15]
        chosen = eligible[eligible >= warmup-1][::stride]
        if len(chosen)<2:
            raise ValueError(f'{a.date()} 至 {b.date()} 可用预测点不足。请扩大日期范围或减小间隔。')
        return chosen

    windows = []
    if months:
        # Anchor each trailing month window at the selected optimization end.
        for offset in itertools.count():
            right = end + pd.Timedelta(days=1) - pd.DateOffset(months=offset) - pd.Timedelta(days=1)
            left = right + pd.Timedelta(days=1) - pd.DateOffset(months=months)
            if left < start:
                if not windows and (start-left).days > 3:
                    raise ValueError('优化区间短于滚动窗口，请选择更短的窗口。')
                if windows:
                    break
                left = start
            windows.append((left,right,indices(left,right)))
        windows.reverse()
    else:
        windows.append((start,end,indices(start,end)))
    return windows, indices(test_start,test_end)


def candidates(model, trials):
    space = SETTINGS['search_space']
    names = MODELS if model=='Auto' else [model]
    if not 1<=trials<=100 or any(m not in MODELS for m in names):
        raise ValueError('请选择有效模型，优化次数为 1–100。')
    if trials<len(names):
        raise ValueError('Auto 模式至少需要 3 次试验，以覆盖三个模型。')
    filters = [(0,q) for q in space['top_p']] + [(k,1.) for k in space['top_k'] if k]
    pool = list(itertools.product([16,32,64,128],space['temperature'],filters))
    random.Random(42).shuffle(pool)
    for j in range(trials):
        length,temp,(k,q) = pool[j//len(names)]
        yield dict(model=names[j%len(names)],lookback=length,temperature=temp,
                   top_k=k,top_p=q,sample_count=20)


@torch.inference_mode()
def forecast(data, idx, p, device, offline):
    predictor = load_predictor(p,device,offline)
    frames, targets = contexts(data[COLUMNS],data.index,idx,p['lookback'])
    size = max(1,24576//((p['lookback']+15)*p['sample_count']))
    forecasts = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rows = []
        for first in range(0,len(idx),size):
            batch = frames[first:first+size]
            values = predictor.predict_batch(batch,[f.index.to_series() for f in batch],
                       targets[first:first+size],pred_len=15,T=p['temperature'],top_k=p['top_k'],
                       top_p=p['top_p'],sample_count=p['sample_count'],verbose=False)
            rows.extend(v.close.to_numpy(dtype=float)/f.close.iloc[-1]-1 for f,v in zip(batch,values))
        forecasts.append(np.stack(rows))
    result = np.stack(forecasts)
    if result.shape!=(len(SEEDS),len(idx),15) or not np.isfinite(result).all():
        raise ValueError('Invalid model output')
    return result


def save_profile(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf8') as f:
        yaml.safe_dump(doc,f,sort_keys=False,allow_unicode=True)
    Path(f.name).replace(path)


def optimize(ticker,model,start,end,test_start,test_end,trials=30,months=0,stride=5,
             device='auto',offline=False,apply=True,notify=print,root=HOME):
    ticker = ticker.strip().upper()
    if not re.fullmatch(r'[A-Z0-9]+(?:[-.][A-Z0-9]+)*',ticker) or re.match(r'^(CON|NUL|PRN|AUX|COM[1-9]|LPT[1-9])(\.|$)',ticker):
        raise ValueError('请输入有效的股票代码。')
    dates = [parse_date(s) for s in (start,end,test_start,test_end)]
    if not dates[0]<dates[1]<dates[2]<dates[3]:
        raise ValueError('日期必须依次递增，优化期和回测期不可重叠。')
    if stride < 1:
        raise ValueError("取样间隔必须大于零。")
    pool = list(candidates(model,trials))
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cuda','cpu') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('设备不可用，请检查 CUDA 或选择 CPU。')
    notify(f'{ticker} · {device} · 加载日线')
    data,schedule=load_history(ticker,offline=offline,lookback=64,as_of=dates[-1])
    expected=schedule.index[schedule.index<=pd.Timestamp(dates[-1])]
    if data.index[-1]!=expected[-1]:
        raise ValueError(f'回测截止日行情未齐，最近有效收盘日为 {data.index[-1].date()}，请调整结束日。')
    if data.index[0]>pd.Timestamp(dates[0])+pd.Timedelta(days=6):
        raise ValueError(f'历史数据从 {data.index[0].date()} 开始，请调整优化开始日。')
    windows,test=plan(data.index,*dates,months,stride,128)
    idx=np.unique(np.concatenate([v for _,_,v in windows]))
    out=root/'optimization_results'/'tickers'/ticker/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    notify(f'{len(windows)} 个窗口，{len(idx)} 个优化点，{len(test)} 个独立回测点。结果目录 {out}')
    close=data.close.to_numpy()
    def actual(i):
        return close[i[:,None]+np.arange(1,16)]/close[i,None]-1
    y=actual(idx)
    protocol=dict(ticker=ticker,model=model,dates=list(map(str,dates)),months=months,stride=stride,
                  trials=trials,device=device,seeds=SEEDS,horizons=H,offline=offline,
                  data_hash=sha(pd.util.hash_pandas_object(data,index=True).values.tobytes()),
                  optimization_dates=list(map(str,data.index[idx])),test_dates=list(map(str,data.index[test])))
    write(out/'protocol.json',protocol)
    results,detail=[],[]
    for j,p in enumerate(pool,1):
        t=time.monotonic()
        f=forecast(data,idx,p,device,offline)
        scores=[]
        for a,b,v in windows:
            loc=np.searchsorted(idx,v)
            score=float(loss(y[loc],f[:,loc])[np.array(H)-1].mean())
            scores.append(score)
            detail.append(dict(trial=j,start=str(a.date()),end=str(b.date()),n=len(v),loss=score))
        score=float(np.mean(scores))
        results.append(dict(trial=j,**p,loss=score,seconds=time.monotonic()-t))
        pd.DataFrame(results).to_csv(out/'trials.csv',index=False)
        pd.DataFrame(detail).to_csv(out/'windows.csv',index=False)
        notify(f'{j}/{trials}  {p["model"]}  loss={score:.4f}')
    best=min(results,key=lambda r:r['loss'])
    p=pool[best['trial']-1]
    detail=pd.DataFrame(detail)
    detail.loc[detail.groupby('end').loss.idxmin()].to_csv(out/'window_winners.csv',index=False)
    doc=dict(ticker=ticker,optimized_through=str(dates[1]),run=out.name,parameters=p,
             optimization_loss=best['loss'],trial=best['trial'])
    save_profile(out/'best.yaml',doc)
    notify('参数已冻结，正在进行独立回测…')
    default=load_parameters('spy_optimized' if ticker=='SPY' else 'us_general')
    truth=actual(test)
    forecasts={'optimized':forecast(data,test,p,device,offline),
               'default':forecast(data,test,default,device,offline),
               'zero':np.zeros_like(truth)[None]}
    tables=[]
    for label,values in forecasts.items():
        tables.append(metrics(truth,data.quote.to_numpy()[test],values,H).assign(method=label))
    table=pd.concat(tables)
    table.to_csv(out/'backtest.csv',index=False)
    np.savez_compressed(out/'predictions.npz',dates=data.index[test].values,actual=truth,**forecasts)
    summary=table.groupby('method').objective.first().to_dict()
    write(out/'scores.json',summary)
    if apply:
        save_profile(root/'configs'/'optimized'/f'{ticker}.yaml',doc)
    message=(f"{ticker} · {p['model']} · 回看 {p['lookback']} · T {p['temperature']} · k {p['top_k']} · p {p['top_p']}\n"
             f"回测损失（越低越好）  优化 {summary['optimized']:.4f}  默认 {summary['default']:.4f}  零收益 1.0000\n"
             + ('已启用股票专属参数' if apply else '仅保存本次实验，未修改预测参数')+f'\n{out}')
    notify(message)
    return out,message
