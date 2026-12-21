"""Recompute all 150 screening, nine confirmation and exploratory scores from disk."""
import json
import numpy as np
import pandas as pd
from compare_checkpoints import ROOT, MODELS, HOME, market, sha, read, origins, VALID, REPLAY, design


def verify():
    plan = read(ROOT/'protocol.json')
    x,_,cal,digest = market('SPY')
    assert digest==plan['inputs'] and plan['grid']==design()
    assert len(plan['grid'])==len(set(map(sha,plan['grid'])))==50
    windows = {'screen':origins('SPY',VALID,12),'confirmation':origins('SPY',VALID,24),
               'exploratory':origins('SPY',REPLAY,24)}
    keys = ['lookback','temperature','top_k','top_p']
    prices = x.close.to_numpy()
    for stage,idx in windows.items():
        assert list(map(str,x.index[idx]))==plan['dates'][stage]
        assert x.index[idx[-1]+15]<=pd.Timestamp((REPLAY if stage=='exploratory' else VALID)[1])
        assert x.index[idx[0]]>=pd.Timestamp((REPLAY if stage=='exploratory' else VALID)[0])

    def ratios(stage,f):
        idx = windows[stage]
        y = prices[idx[:,None]+np.arange(1,16)]/prices[idx,None]-1
        assert f.shape[1:]==y.shape and np.isfinite(f).all()
        return ((f-y)**2).sum(axis=1).mean(axis=0)/(y*y).sum(axis=0)

    freeze = read(ROOT/'frozen.json')
    assert sha(plan)==freeze['protocol']
    primary = np.array(plan['horizons'])-1
    screen = pd.read_csv(ROOT/'trials.csv')
    confirm = pd.read_csv(ROOT/'confirmation.csv')
    assert len(screen)==150 and len(confirm)==9
    for model in MODELS:
        first = screen[screen.model==model]
        second = confirm[confirm.model==model]
        assert sorted(first.trial)==list(range(50))
        assert list(first.nsmallest(3,'objective').trial)==list(second.trial)
        winner = second.nsmallest(1,'objective').iloc[0]
        assert freeze['configs'][model]==dict(plan['grid'][int(winner.trial)],model=model,sample_count=20)
        for stage,table,n in [('screen',first,10),('confirmation',second,20)]:
            for r in table.itertuples():
                p = dict(plan['grid'][r.trial],model=model,sample_count=n)
                assert all(getattr(r,k)==p[k] for k in p)
                calls = read(ROOT/stage/f'{model}-{r.trial:02d}.json')['calls']
                assert [c['seed'] for c in calls]==plan['screen_seeds' if stage=='screen' else 'seeds']
                points = []
                for c in calls:
                    path = HOME/'optimization_cache'/c['key']
                    spec = read(path.with_suffix('.json'))['spec']
                    assert sha(spec)==c['key'] and spec['params']==p and spec['data']==digest
                    assert spec['origins']==plan['dates'][stage]
                    assert spec['targets']==[list(map(str,cal[i+1:i+16])) for i in windows[stage]]
                    points.append(np.load(path.with_suffix('.npy')))
                np.testing.assert_allclose(ratios(stage,np.stack(points))[primary].mean(),r.objective)
        print(model,'50 trials and 3 finalists verified')
    scores = pd.read_csv(ROOT/'exploratory.csv')
    with np.load(ROOT/'replay.npz') as f:
        np.testing.assert_array_equal(f['dates'],x.index[windows['exploratory']].values)
        for name in MODELS+['zero','current_spy']:
            np.testing.assert_allclose(ratios('exploratory',f[name]),scores[scores.model==name].normalized_loss)
    print('Replay scores, freeze, data hash and timestamps verified')


if __name__=='__main__':
    verify()
